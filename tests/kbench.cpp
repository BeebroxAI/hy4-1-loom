// Usage: kbench PLANAR_BASE_DIR CANDIDATE_DIR. Baseline uses row-major Q8 planes.
//        kbench --wide CANDIDATE_DIR compares wide prefill against repeated b16.
#include "../native/device.hpp"
#include <bit>
#include <cstdint>
#include <numeric>
#include <random>

using namespace native;
int main(int argc, char** argv) try {
    const bool wide = argc >= 2 && string(argv[1]) == "--wide";
    require(argc == 3 || (wide && argc == 4), "kbench BASE_DIR|--wide CANDIDATE_DIR [WIDE_CONTROL_DIR]");
    Device d(argv[2]);
    std::mt19937 rng(394);
    auto buffer = [&](size_t bytes, size_t scaleStride = 0) {
        std::vector<uint8_t> v(bytes);
        for (auto& i : v) i = rng();
        if (scaleStride) for (size_t j=1; j<bytes; j+=scaleStride) v[j] = 0x0c + rng()%8;
        Ptr p = d.alloc(bytes);
        check(hipMemcpy(p, v.data(), bytes, hipMemcpyHostToDevice), "weight transfer");
        return p;
    };
    constexpr unsigned stride = 32768;
    const unsigned slots = wide ? 1024 : 8;
    Ptr q = buffer(slots*stride), scales = d.alloc(slots*1024*4), y = d.alloc(slots*stride*4);
    std::vector<float> dx(slots*1024);
    for (auto& x : dx) x = 0.00001f*(1+rng()%21);
    check(hipMemcpy(scales, dx.data(), dx.size()*4, hipMemcpyHostToDevice), "activation scales");
    if (wide) {
        hipModule_t control{};
        if (argc == 4)
            check(hipModuleLoad(&control,(fs::path(argv[3])/"batch.hsaco").c_str()),"wide control");
        // All halfwords are finite scales, including any palette table. Codes
        // and packed palette keys can use the same bytes across all layouts.
        Ptr weights = buffer(3072*17984/32*34, 2);
        Ptr packedW = d.alloc(17984*97*34), packedX = d.alloc(slots*stride), packedD = d.alloc(slots*1024*4);
        std::vector<uint32_t> truth(slots*stride), rows(slots*stride);
        // Distinct finite activations, including opposite signs and a
        // nonzero row offset. Verify all routing scores, not just top-16.
        {
            constexpr unsigned count=512;
            Ptr act=d.alloc(count*stride*4);
            for (auto& f:dx) f=(int(rng()%2049)-1024)/337.f;
            for (unsigned i=0;i<count;++i)
                check(hipMemcpy(static_cast<float*>(act)+stride*i,dx.data()+i*1024,3072*4,hipMemcpyHostToDevice),"router input");
            Dispatch ref{d.resolve("bfmv_3072_512"),128,1,128,Size::Fixed,{weights,act,y},"bfmv_3072_512",0,count};
            Dispatch tile{d.resolve("bfmv_router"),32,1,128,Size::Fixed,{weights,act,y},"bfmv_router",0,count/4};
            auto capture=[&](Dispatch& cmd, auto& dst) {
                check(hipMemsetAsync(y,0xff,count*stride*4,d.stream),"poison scores");
                cmd.launch(d.stream,0);d.finish();
                check(hipMemcpy(dst.data(),y,count*stride*4,hipMemcpyDeviceToHost),"router scores");
            };
            capture(ref,truth); capture(tile,rows);
            require(std::equal(rows.begin(),rows.begin()+count*stride,truth.begin()),"BF16 router mismatch");
            double us[2]{};
            for (int i:{0,1,1,0,1,0,0,1}) {
                auto start=Clock::now();
                (i ? tile : ref).launch(d.stream,0); d.finish();
                us[i]+=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/4;
            }
            std::cout << "Router 512 baseline/tile us " << us[0] << ' ' << us[1] << std::endl;
        }
        auto compare = [&](unsigned k, unsigned n, unsigned heads=1, bool palette=false) {
            string name = (heads==1 ? "qmv_" : "heads_")+to_string(k)+"_"+to_string(n);
            if (heads!=1) name += "_"+to_string(heads);
            if (palette) name = "pal_"+name;
            const unsigned lanes = std::min(32u, std::bit_ceil(k/32));
            const unsigned nx = n*heads*lanes/128;
            Dispatch ref{d.resolve("b16_"+name),nx,1,128,Size::Fixed,{weights},"b16_"+name};
            check(hipMemsetAsync(y,0xff,truth.size()*4,d.stream),"poison b16");
            for (unsigned j=0; j<slots; j+=16) {
                ref.args[1] = static_cast<char*>(q)+j*stride;
                ref.args[2] = static_cast<float*>(scales)+j*1024;
                ref.args[3] = static_cast<float*>(y)+j*stride;
                ref.launch(d.stream,0);
            }
            d.finish();
            check(hipMemcpy(truth.data(),y,truth.size()*4,hipMemcpyDeviceToHost),"read b16");
            for (unsigned j=0; j<slots; ++j) {
                auto first = truth.begin()+j*stride;
                require(std::find(first,first+n*heads,UINT32_MAX)==first+n*heads,
                        ref.name+" missing output at token "+to_string(j));
            }
            for (unsigned width : {64u,128u,256u,512u,1024u}) {
                const unsigned tiles = width/16;
                Ptr shift = reinterpret_cast<Ptr>(uintptr_t(std::countr_zero(tiles)));
                Dispatch op{d.resolve("wide_"+name),nx,tiles,128,Size::Fixed,
                            {weights,q,scales,y,shift},"wide_"+name};
                check(hipMemsetAsync(y,0xff,rows.size()*4,d.stream),"poison wide");
                op.launch(d.stream,0);
                d.finish();
                check(hipMemcpy(rows.data(),y,rows.size()*4,hipMemcpyDeviceToHost),"read wide");
                // Include padding, signed zeros, and writes past the requested width.
                const auto end = rows.begin()+width*stride;
                auto bad = std::mismatch(rows.begin(),end,truth.begin()).first;
                if (bad==end) bad = std::find_if(end,rows.end(),[](uint32_t x){return x!=UINT32_MAX;});
                if (bad!=rows.end()) {
                    size_t j = bad-rows.begin();
                    throw std::runtime_error(op.name+" width "+to_string(width)+" token "+
                                             to_string(j/stride)+" row "+to_string(j%stride)+" mismatch");
                }
                if (width>=128) {
                    unsigned blocks=k/32, span=k==192 ? 2 : 8;
                    const bool direct = (k==3072 && (n==9792 || n==17984)) || k==8192 || k==16384;
                    Dispatch layout{direct ? nullptr : d.resolve("wmma_weights_"+name),blocks/span,n*heads/(256/span),256,Size::Fixed,
                                    {weights,packedW},"layout"};
                    Dispatch pack{d.resolve("wmma_pack_"+to_string(k*heads)),blocks*heads/8,width/32,256,Size::Fixed,
                                  {q,scales,packedX,packedD},"pack"};
                    string kernel = heads>1 ? name : "qmv_"+to_string(k)+"_"+to_string(n);
                    Dispatch mm{d.resolve("wmma_"+kernel),n*heads/(k==192 ? 128 : 32),width/32,256,Size::Fixed,
                                {direct ? weights : packedW,packedX,packedD,y},"wmma"};
                    check(hipMemsetAsync(y,0xff,rows.size()*4,d.stream),"poison matrix");
                    if (!direct) layout.launch(d.stream,0);
                    pack.launch(d.stream,0); mm.launch(d.stream,0); d.finish();
                    check(hipMemcpy(rows.data(),y,rows.size()*4,hipMemcpyDeviceToHost),"read matrix");
                    auto diff=std::mismatch(rows.begin(),end,truth.begin()).first;
                    require(diff==end && std::all_of(end,rows.end(),[](auto v){return v==UINT32_MAX;}),
                            "WMMA mismatch "+name+" at "+to_string(diff-rows.begin()));
                    double us[3]{};
                    for (int v : {0,1,2,2,1,0,1,0,2,2,0,1}) {
                        auto start=Clock::now();
                        for(int i=0;i<3;++i) {
                            if(v==1) {
                                if (!direct) layout.launch(d.stream,0);
                                pack.launch(d.stream,0);
                            }
                            (v ? mm : op).launch(d.stream,0);
                        }
                        d.finish(); us[v]+=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/12;
                    }
                    std::cout << "Q8 " << width << " " << name << " base/packed+mul/mul us " << us[0] << ' ' << us[1] << ' ' << us[2] << std::endl;
                }
                if (control && width == slots) {
                    // Same tile geometry and inputs. Alternate order to avoid
                    // rewarding the variant that happened to run second.
                    Dispatch base = op;
                    check(hipModuleGetFunction(&base.fn,control,op.name.c_str()),"wide control function");
                    double us[2]{};
                    for (int test : {0,1,1,0,1,0,0,1}) {
                        auto& kernel = test ? op : base;
                        kernel.launch(d.stream,0);
                        d.finish();
                        auto start = Clock::now();
                        for (int i=0;i<3;++i) kernel.launch(d.stream,0);
                        d.finish();
                        us[test] += std::chrono::duration<double,std::micro>(Clock::now()-start).count()/12;
                    }
                    std::cout << "Projection " << name << " us " << us[0] << ' ' << us[1] << std::endl;
                }
            }
            std::cout << "wide_" << name << " exact vs b16 at 64/128/256/512/1024\n";
        };
        compare(1024,8192);
        compare(1024,16384);
        compare(1536,15360);
        for (unsigned n : {4608,9792,13824,17984}) {
            compare(3072,n);
            if (n==4608) compare(3072,n,1,true);
        }
        for (unsigned k : {8192,13824,16384}) compare(k,3072);
        compare(1536,3072,2);
        for (unsigned heads : {32,64}) {
            compare(192,512,heads);
            compare(512,256,heads);
        }
        if (control) check(hipModuleUnload(control),"unload wide control");
        return 0;
    }
    auto run = [&](string name, string unit, unsigned nx, unsigned ny, unsigned threads, size_t size,
                   std::array<Ptr,10> args, size_t step, int banks=4, Ptr packed=nullptr, Ptr packedUp=nullptr) {
        hipModule_t old;
        check(hipModuleLoad(&old,(fs::path(argv[1])/(unit+".hsaco")).c_str()), "control");
        Dispatch a{nullptr,nx,ny,threads,Size::Fixed,args,name};
        check(hipModuleGetFunction(&a.fn,old,name.c_str()), "control function");
        Dispatch b = a;
        b.fn = d.resolve(name);
        if (packed) b.args[0] = packed;
        if (packedUp) b.args[1] = packedUp;
        auto evaluate = [&](Dispatch& op) {
            check(hipMemsetAsync(y,0xff,size*4,d.stream),"poison");
            op.launch(d.stream,0);
            d.finish();
            std::vector<float> out(size);
            check(hipMemcpy(out.data(),y,size*4,hipMemcpyDeviceToHost),"output");
            require(std::any_of(out.begin(),out.end(),[](float v){return v!=0;}),"empty output");
            return out;
        };
        auto ref = evaluate(a);
        auto candidate = evaluate(b);
        if (ref != candidate) {
            double worst = 0;
            int errors = 0;
            for (size_t j=0;j<size;++j) if (ref[j] != candidate[j]) {
                if (++errors <= 4) std::cerr << name << " row " << j << ' ' << std::hexfloat
                                             << ref[j] << " vs " << candidate[j] << std::defaultfloat << '\n';
                worst = std::max(worst, std::abs(double(ref[j])-candidate[j]));
            }
            std::cerr << errors << " errors, max " << worst << ", repeat control=" << (ref==evaluate(a))
                      << " repeat candidate=" << (candidate==evaluate(b)) << '\n';
            throw std::runtime_error(name+" mismatch");
        }
        if (name.starts_with("qmv_") && size <= 32768) for (int tile : {4,8}) {
            auto tiled = b;
            tiled.fn = d.resolve("b"+to_string(tile)+"_"+name);
            tiled.launch(d.stream,0);
            d.finish();
            std::vector<float> rows(tile*32768);
            check(hipMemcpy(rows.data(),y,rows.size()*4,hipMemcpyDeviceToHost),"read batch");
            for (int j=0; j<tile; ++j) {
                auto scalar = a;
                scalar.args[1] = static_cast<char*>(q)+j*32768;
                scalar.args[2] = static_cast<float*>(scales)+j*1024;
                auto truth = evaluate(scalar);
                require(std::equal(truth.begin(),truth.end(),rows.begin()+32768*j),"batch mismatch: "+name);
            }
        }
        // Rotate a weight working set larger than MALL. Preserve the same
        // inputs and expert ordering across each pair of measurements.
        auto launch = [&](Dispatch& op, int i) {
            auto offset = (i % banks) * step;
            op.args[0] = static_cast<char*>((&op == &b && packed) ? packed : args[0])+offset;
            if (packedUp) op.args[1] = static_cast<char*>(&op == &b ? packedUp : args[1])+offset;
            op.launch(d.stream,0);
        };
        double us[2]{};
        const int iters = std::clamp(int(768e6/step), 4, 192);
        for (int k : {0,1,1,0,1,0,0,1}) {
            auto& op = k ? b : a;
            for (int i=0;i<5;++i) launch(op,i);
            d.finish();
            auto start = Clock::now();
            for (int i=0;i<iters;++i) launch(op,i);
            d.finish();
            us[k] += std::chrono::duration<double,std::micro>(Clock::now()-start).count()/(4*iters);
        }
        std::cout << name << " exact; us control/test " << us[0] << ' ' << us[1] << std::endl;
        check(hipModuleUnload(old), "unload");
    };
    for (int k : {16384,8192}) {
        constexpr int n = 3072;
        const size_t codes = n*k, bytes = codes/32*34;
        int banks = std::max(1, int((64*1024*1024+bytes-1)/bytes));
        Ptr weights = buffer(bytes*banks);
        std::vector<unsigned short> fp(codes/32);
        for (auto& x : fp) x = 0x1c00 + rng()%2048;
        for (int i=0;i<banks;++i)
            check(hipMemcpy(static_cast<char*>(weights)+bytes*i+codes,fp.data(),fp.size()*2,hipMemcpyHostToDevice), "scales");
        auto name = "qmv_"+to_string(k)+"_"+to_string(n);
        std::vector<char> src(bytes), dst(bytes);
        check(hipMemcpy(src.data(),weights,bytes,hipMemcpyDeviceToHost),"planar");
        for (int row=0; row<n; ++row) for (int g=0; g<k/32; ++g) {
            const size_t from = row*(k/32)+g, to = (row/32*(k/32)+g)*32+row%32;
            require(attentionBlock(to,k/32)==from, "attention panel mapping");
            std::memcpy(dst.data()+to*32,src.data()+from*32,32);
            std::memcpy(dst.data()+codes+to*2,src.data()+codes+from*2,2);
        }
        Ptr panel = d.alloc(bytes*banks);
        for (int i=0;i<banks;++i)
            check(hipMemcpy(static_cast<char*>(panel)+bytes*i,dst.data(),bytes,hipMemcpyHostToDevice),"panel");
        run(name, "dense",n/4,1,128,n,{weights,q,scales,y},bytes,banks,panel);
    }
    for (auto [k,n] : {std::pair{3072,512},{12288,8}}) {
        size_t bytes = k*n*4;
        const int banks = (64*1024*1024+bytes-1)/bytes;
        auto fp = [&](size_t len) {
            std::vector<float> v(len);
            for (auto& x : v) x = (int(rng()%1000)-500)*0.0001f;
            Ptr p = d.alloc(v.size()*4);
            check(hipMemcpy(p,v.data(),4*v.size(),hipMemcpyHostToDevice),"F32");
            return p;
        };
        auto name = "fmv_"+to_string(k)+"_"+to_string(n);
        unsigned groups = n<128 ? n : n/4;
        run(name, "dense",groups,1,n<128?256:128,n,{fp(k*n*banks),fp(k),y},bytes,banks);
    }
    Ptr ids = d.alloc(64);
    int order[16];
    std::iota(order, order+16,0);
    std::shuffle(order, order+16,rng);
    check(hipMemcpy(ids,order,64,hipMemcpyHostToDevice),"expert order");
    constexpr int bytes = 16*1536*1536/256*136;
    auto g = buffer(bytes*4,136), u = buffer(bytes*4,136);
    auto aligned = [&](Ptr raw) {
        std::vector<char> src(bytes*4), dst(bytes*4);
        check(hipMemcpy(src.data(),raw,src.size(),hipMemcpyDeviceToHost),"raw IQ4");
        Weights::alignIQ4(dst.data(),src.data(),src.size());
        Ptr result = d.alloc(dst.size());
        check(hipMemcpy(result,dst.data(),dst.size(),hipMemcpyHostToDevice),"aligned IQ4");
        return result;
    };
    auto ag = aligned(g), au = aligned(u);
    run("expert_gate_iq4","experts",384,16,64,24576,{g,u,ids,q,scales,y},bytes,4,ag,au);
    run("expert_down_iq4","experts",384,16,64,24576,{u,ids,q,scales,y},bytes,4,au);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
