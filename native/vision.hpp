#pragma once
#include "device.hpp"
#include <bit>
#include <span>

namespace native {
// HY4 Flash mmproj: raster ViT, then a 2x2 stride-2 convolution and a 1x1
// projection. The largest image and the smallest share one bounded workspace.
class Vision {
    static constexpr int D = 1152, F = 4304, P = 768, O = 3072, Max = 16384;
    struct Linear { Ptr w, b; };
    struct Block { Linear ln1, qkv, out, ln2, up, down; };
    Device& gpu;
    Linear patch, merge, project;
    Block layers[27];
    Ptr norm, newline, shape, h, temp, bf, positions;
    std::vector<float> grid;
    static void upload(Ptr dst, const void* src, size_t bytes) {
        check(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "upload vision");
    }
    void run(const string& name, unsigned n, std::array<Ptr,10> args, unsigned y=1, unsigned threads=256) {
        Dispatch{gpu.resolve(name),n,y,threads,Size::Fixed,args,name}.launch(gpu.stream,0);
    }
    void mm(Ptr weight, Ptr x, Ptr dst, unsigned m, unsigned k, unsigned n) {
        const string name = "vision_mm_" + to_string(k) + "_" + to_string(n);
        if (k == P) run(name, (n+63)/64, {weight,x,dst}, (m+15)/16, 128);
        else run(name, (n+63)/64, {weight,x,dst}, (m+127)/128*4, 32); // clusters of 4 x 32 rows
    }
    static uint16_t roundBF(float f) {
        auto u = std::bit_cast<uint32_t>(f);
        return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    }
    // Convert each matrix once at load, not once per image, into the packed
    // tiles of vision_mm.py. Q8 blocks have a binary16 scale and 32 signed
    // codes. Projector kernels use OIHW order.
    void load(const fs::path& pack) {
        std::ifstream cfg(pack/"hy4.txt"), manifest(pack/"tensors.txt");
        std::map<string,string> meta;
        for (string line; std::getline(cfg,line);) {
            auto at = line.find(' ');
            if (at != string::npos) meta[line.substr(0,at)] = line.substr(at+1);
        }
        auto field = [&](const string& key) { return std::stoi(meta.at("vision."+key)); };
        require(field("dim")==D && field("heads")==16 && field("ff")==F && field("layers")==27 && field("patch")==16 &&
                field("merge")==2 && field("grid")==128 && field("out_dim")==O && field("max_pixels")==Max*256 &&
                std::stof(meta.at("vision.eps"))==1e-5f && meta["vision.mean"]=="0.5,0.5,0.5" && meta["vision.std"]=="0.5,0.5,0.5",
                "expected HY4 Flash vision geometry");
        pad = field("image_token"); start = field("image_start"); end = field("image_end"); minimum = field("min_pixels");
        require(pad >= 0 && pad < 120832 && start >= 0 && start < 120832 && end >= 0 && end < 120832 &&
                pad != start && pad != end && start != end, "invalid vision special tokens");
        std::map<int,fs::path> shards;
        struct Entry { string format; int shard; size_t offset, bytes; };
        std::map<string,Entry> tensors;
        for (string line; std::getline(manifest,line);) {
            std::istringstream row(line);
            string tag, name;
            int shard;
            row >> tag;
            if (tag == "file" && row >> shard >> name) shards[shard] = fs::path(meta.at("model_dir"))/name;
            if (tag != "t" || !(row >> name) || !(name.starts_with("v.") || name.starts_with("mm."))) continue;
            Entry e;
            require(bool(row >> e.format >> e.shard >> e.offset >> e.bytes) && tensors.emplace(name,e).second, "bad mmproj manifest");
        }
        const int shard = tensors.at("v.patch_embd.weight").shard;
        std::ifstream file(shards.at(shard), std::ios::binary);
        auto read = [&](const string& name, void* dst, size_t bytes) {
            const auto& t = tensors.at(name);
            require(t.shard == shard && t.bytes == bytes && file.seekg(t.offset).read(static_cast<char*>(dst),bytes), "invalid mmproj tensor: "+name);
        };
        std::vector<float> raw;
        std::vector<uint16_t> converted, tiles;
        auto tensor = [&](const string& name, size_t count, size_t k = 0, char* dst = nullptr) -> Ptr {
            const bool compact = k; // a matrix with rows of k
            const auto& fmt = tensors.at(name).format;
            const bool q8 = fmt == "Q8_0", half = fmt == "F16";
            require(fmt == "F32" || (compact && (half || (q8 && !(count%32)))), "bad vision format: "+name);
            size_t bytes = q8 ? count/32*34 : count*(half ? 2 : 4);
            raw.resize((bytes+3)/4);
            read(name,raw.data(),bytes);
            if (!dst) dst = static_cast<char*>(gpu.alloc(count*(compact ? 2 : 4)));
            if (!compact) upload(dst,raw.data(),bytes);
            else {
                converted.resize(count);
                auto* src = reinterpret_cast<const char*>(raw.data());
                auto fp16 = [](const char* p) { _Float16 f; std::memcpy(&f,p,2); return float(f); };
                if (q8) {
                    for (size_t i = 0; i < count; i += 32, src += 34) {
                        float scale = fp16(src);
                        for (int j = 0; j < 32; ++j) converted[i+j] = roundBF(scale*int8_t(src[2+j]));
                    }
                } else for (size_t i = 0; i < count; ++i) converted[i] = roundBF(half ? fp16(src+2*i) : raw[i]);
                tiles.resize(count);
                for (size_t row = 0; row < count/k; ++row) for (size_t j = 0; j < k; j += 16)
                    std::copy_n(&converted[row*k+j],16,&tiles[(row/16*k+j)*16+row%16*16]);
                upload(dst,tiles.data(),count*2);
            }
            return dst;
        };
        auto linear = [&](const string& name, int k, int n, bool compact=true) {
            return Linear{tensor(name+".weight", k*n, compact ? k : 0), tensor(name+".bias", n)};
        };
        grid.resize(128*128*D);
        require(tensors.at("v.position_embd.weight").format == "F32", "invalid position grid");
        read("v.position_embd.weight",grid.data(),grid.size()*4);
        patch = linear("v.patch_embd",P,D,false);
        for (int i = 0; i < 27; ++i) {
            string p = "v.blk."+to_string(i)+".";
            auto& layer = layers[i];
            layer.ln1 = linear(p+"ln1",1,D,false);
            layer.ln2 = linear(p+"ln2",1,D,false);
            layer.qkv = {gpu.alloc(3*D*D*2),gpu.alloc(3*D*4)};
            for (int j = 0; j < 3; ++j) {
                string key = p+"attn_"+"qkv"[j];
                tensor(key+".weight",D*D,D,static_cast<char*>(layer.qkv.w)+j*D*D*2);
                tensor(key+".bias",D,0,static_cast<char*>(layer.qkv.b)+j*D*4);
            }
            layer.out = linear(p+"attn_out",D,D);
            layer.up = linear(p+"ffn_up",D,F);
            layer.down = linear(p+"ffn_down",F,D);
        }
        norm = tensor("mm.pre_norm.weight",D);
        merge = linear("mm.0",4*D,4*D);
        project = linear("mm.2",4*D,O);
        newline = tensor("v.image_newline",O);
    }
    void prepare(const uint8_t* rgb, int gw, int gh) {
        // Sample pixel centers with the training-time +0.1 scale adjustment.
        // Edge weights clamp independently on non-square grids.
        auto axis = [](int p, int dim) {
            float v = (p+0.5f)/((dim+0.1f)/128.f)-0.5f;
            int base = std::clamp(int(std::floor(v)),0,127);
            return std::pair{base, std::clamp(v-base,0.f,1.f)};
        };
        const int n = gw*gh;
        std::vector<float> rows(n*D);
        for (int i = 0; i < n; ++i) {
            int y = i/gw, x = i%gw;
            for (int c = 0; c < 3; ++c) for (int r = 0; r < 16; ++r) for (int t = 0; t < 16; ++t) {
                int p = (y*16+r)*gw*16 + x*16+t;
                rows[i*P+c*256+r*16+t] = (rgb[p*3+c]*(1.f/255.f)-0.5f)*2.f;
            }
        }
        upload(bf,rows.data(),n*P*4);
        for (int i = 0; i < n; ++i) {
            auto [x, sx] = axis(i%gw,gw);
            auto [y, sy] = axis(i/gw,gh);
            int a = (y*128+x)*D, b = a + (x < 127 ? D : 0), step = y < 127 ? 128*D : 0;
            for (int j = 0; j < D; ++j)
                rows[i*D+j] = (1-sy)*(1-sx)*grid[a+j] + (1-sy)*sx*grid[b+j] + sy*(1-sx)*grid[a+step+j] + sy*sx*grid[b+step+j];
        }
        upload(positions,rows.data(),n*D*4);
        int dims[] = {n,gw/2};
        upload(shape,dims,sizeof dims);
    }
public:
    int pad, start, end, minimum;
    Vision(Device& device, const fs::path& pack) : gpu(device) {
        load(pack);
        shape = gpu.alloc(2*sizeof(int));
        h = gpu.alloc(Max*D*4);
        temp = gpu.alloc(Max*F*4); // QKV, FFN, projector output do not overlap
        bf = gpu.alloc(Max*F*2);   // also holds the initial F32 patch input
        positions = gpu.alloc(Max/2*O*4); // reused for projected rows with newlines
    }
    void info(std::ostream& out) const {
        out << "INFO vision=hy4 image_token=" << pad << " image_start=" << start << " image_end=" << end
            << " vision_patch=16 vision_merge=2 vision_max_pixels=" << Max*256 << " vision_min_pixels=" << minimum << '\n';
    }
    static int tokens(int w, int h) {
        if (w <= 0 || h <= 0 || w%32 || h%32 || int64_t(w)*h > Max*256) return 0;
        return (w/32+1)*(h/32);
    }
    void encode(std::istream& input, int w, int height, const uint8_t* pixels = nullptr) {
        const int count = tokens(w,height);
        require(count > 0, "invalid image size");
        std::vector<uint8_t> rgb;
        if (!pixels) {
            rgb.resize(w*height*3);
            require(bool(input.read(reinterpret_cast<char*>(rgb.data()),rgb.size())), "short image");
            pixels = rgb.data();
        }
        // Finish queued row copies from the preceding picture before the
        // synchronous host uploads reuse their source buffer.
        gpu.finish();
        prepare(pixels,w/16,height/16);
        const int n = w*height/256;
        mm(patch.w,bf,h,n,P,D);
        run("vision_patch",n,{h,patch.b,positions});
        for (const auto& l : layers) {
            run("vision_layernorm",n,{h,l.ln1.w,l.ln1.b,bf});
            mm(l.qkv.w,bf,temp,n,D,3*D);
            // The packed keys and values follow the attention output in bf.
            for (auto name : {"vision_pack", "vision_attn"})
                run(name,(n+15)/16,{temp,l.qkv.b,shape,bf},16,32);
            mm(l.out.w,bf,temp,n,D,D);
            run("vision_residual",n,{h,temp,l.out.b});
            run("vision_layernorm",n,{h,l.ln2.w,l.ln2.b,bf});
            mm(l.up.w,bf,temp,n,D,F);
            run("vision_gelu_tanh",n,{temp,l.up.b,bf});
            mm(l.down.w,bf,temp,n,F,D);
            run("vision_residual",n,{h,temp,l.down.b});
        }
        run("vision_rmsnorm",n,{h,norm});
        run("vision_merge",n/4,{h,shape,bf});
        mm(merge.w,bf,temp,n/4,4*D,4*D);
        run("vision_gelu_erf",n/4,{temp,merge.b,bf});
        mm(project.w,bf,temp,n/4,4*D,O);
        run("vision_place",count,{temp,project.b,newline,shape,positions});
    }
    void embed(Ptr dst, int index) {
        for (int j = 0; j < 4; ++j)
            check(hipMemcpyAsync(static_cast<float*>(dst)+j*O,static_cast<float*>(positions)+index*O,
                                 O*sizeof(float),hipMemcpyDeviceToDevice,gpu.stream), "image HC stream");
    }
    void dump(const string& file, const string& size, const string& output) {
        int w, height;
        char sep, extra;
        std::istringstream dims(size);
        require((dims >> w >> sep >> height) && sep == 'x' && !(dims >> extra) && tokens(w,height) && !output.empty(),
                "expected --size WxH and --dump-image FILE");
        std::ifstream in(file,std::ios::binary);
        encode(in,w,height);
        gpu.finish();
        std::vector<float> rows(tokens(w,height)*O);
        check(hipMemcpy(rows.data(),positions,rows.size()*4,hipMemcpyDeviceToHost), "vision output");
        std::ofstream out(output,std::ios::binary);
        require(bool(out.write(reinterpret_cast<const char*>(rows.data()),rows.size()*4)), "write vision dump");
    }
};

// Match the exact MMI1 bytes, not just identical pad tokens or filenames.
// Stream oversized files instead of allowing an unbounded host-side cache.
class Pictures {
    struct Picture { int64_t first; int32_t w, h; std::streamoff offset; };
    std::ifstream file;
    std::vector<Picture> pics;
    size_t next = 0;
    const uint8_t* snapshot = nullptr;
public:
    std::vector<uint8_t> key;
    size_t first() const { return pics.front().first; }
    size_t checkpoint(size_t prefix) const {
        for (auto it = pics.rbegin(); it != pics.rend(); ++it) {
            if (size_t(it->first) + Vision::tokens(it->w,it->h) <= prefix) break;
            if (size_t(it->first) < prefix) return size_t(it->first);
        }
        return prefix;
    }
    void resume(size_t prefix) {
        while (next < pics.size() && size_t(pics[next].first) < prefix) ++next;
    }
    bool open(const string& name, std::span<const int> ids, const Vision& v) {
        file.open(name, std::ios::binary | std::ios::ate);
        auto length = file.tellg();
        file.seekg(0);
        auto read = [&](auto& value) { return bool(file.read(reinterpret_cast<char*>(&value),sizeof value)); };
        char magic[4]; int32_t count;
        if (!read(magic) || std::memcmp(magic,"MMI1",4) || !read(count) || count < 1 || count > 4096) return false;
        size_t pos = 0;
        for (int i = 0; i < count; ++i) {
            Picture p;
            if (!read(p.first) || !read(p.w) || !read(p.h) || p.first <= 0 || size_t(p.first) >= ids.size()) return false;
            int n = v.tokens(p.w,p.h);
            size_t first = p.first;
            if (!n || first <= pos || first+n >= ids.size() || ids[first-1] != v.start || ids[first+n] != v.end) return false;
            for (; pos < first; ++pos) if (ids[pos] == v.pad) return false;
            for (; pos < first+n; ++pos) if (ids[pos] != v.pad) return false;
            p.offset = file.tellg();
            if (!file.seekg(p.w*p.h*3, std::ios::cur) || file.tellg() > length) return false;
            pics.push_back(p);
        }
        if (file.tellg() != length || std::find(ids.begin()+pos,ids.end(),v.pad) != ids.end()) return false;
        if (length <= std::streamoff(32 << 20)) {
            key.resize(size_t(length));
            if (!file.seekg(0).read(reinterpret_cast<char*>(key.data()),key.size())) return false;
            snapshot = key.data(); // ownership moves into Decoder during prefill
        }
        return true;
    }
    void embed(Vision& v, size_t pos, Ptr dst) {
        if (next < pics.size() && size_t(pics[next].first) == pos) {
            const auto& p = pics[next++];
            v.encode(file.seekg(p.offset),p.w,p.h,snapshot ? snapshot+p.offset : nullptr);
        }
        v.embed(dst, int(pos-pics[next-1].first));
    }
};
} // namespace native
