// Run with the native module directory as argv[1], on an idle gfx1151.
#include "../native/device.hpp"
#include <numeric>

using namespace native;
int main(int argc, char** argv) try {
    require(argc == 2 || argc == 3, "usage: native_edges MODULE_DIR [CONTROL]");
    Device d(argv[1]);
    hipModule_t control{}, controlIndex{};
    if (argc==3) {
        check(hipModuleLoad(&control,(fs::path(argv[2])/"experts.hsaco").c_str()),"expert control");
        check(hipModuleLoad(&controlIndex,(fs::path(argv[2])/"indexer.hsaco").c_str()),"index control");
    }
    size_t free, total;
    check(hipMemGetInfo(&free, &total), "GPU memory");
    std::cout << "GPU free/total GiB " << free / 1073741824. << '/' << total / 1073741824. << std::endl;
    auto launch = [&](string name, unsigned x, unsigned threads, std::initializer_list<Ptr> args,
                      unsigned y=1, unsigned rows=1) {
        Dispatch cmd{d.resolve(name), x, y, threads, Size::Fixed, {}, name};
        cmd.rows = rows;
        std::copy(args.begin(), args.end(), cmd.args.begin());
        cmd.launch(d.stream, 0);
    };
    auto upload = [&](Ptr p, auto& data) {
        check(hipMemcpy(p, data.data(), data.size() * sizeof(data[0]), hipMemcpyHostToDevice), "upload");
    };
    auto download = [&](Ptr p, auto& data) {
        d.finish();
        check(hipMemcpy(data.data(), p, data.size() * sizeof(data[0]), hipMemcpyDeviceToHost), "download");
    };
    Ptr state = d.alloc(8), keys = d.alloc(2049 * 4), scores = d.alloc(262144 * 4);
    for (int p : {0, 31, 32, 2047, 2048, 2051, 8194, 524287, 1048575}) {
        std::array<int, 2> pos{p, 0};
        upload(state, pos);
        std::vector<int> expected;
        if (p < 2048) {
            launch("hy4_ix_dense", 8, 256, {state, keys});
            expected.resize(p+1);
            std::iota(expected.begin(), expected.end(), 0);
        } else {
            std::vector<unsigned> score(p / 4);
            std::vector<int> order(p / 4);
            std::iota(order.begin(), order.end(), 0);
            for (unsigned j = 0; j < score.size(); ++j) score[j] = p == 2048 ? 0 : (j * 2654435761u) & 0xff030707;
            upload(scores, score);
            launch("hy4_ix_select", 1, 512, {state, scores, keys});
            std::partial_sort(order.begin(), order.begin()+511, order.end(), [&](int a, int b) {
                return score[a] == score[b] ? a < b : score[a] > score[b];
            });
            order.resize(511);
            std::sort(order.begin(), order.end());
            for (int i : order) for (int j = 0; j < 4; ++j) expected.push_back(i * 4 + j);
            for (int j = (p/4)*4; j <= p; ++j) expected.push_back(j);
        }
        std::vector<int> output(2049);
        download(keys, output);
        require(output[0] == int(expected.size()) && std::equal(expected.begin(), expected.end(), output.begin()+1),
                "index mismatch at " + to_string(p));
    }
    Ptr scratch = d.alloc(32*64*514*4), query = d.alloc(64*512*4), rope = d.alloc(64*64*4);
    Ptr cache = d.alloc(4608*576*2), sinks = d.alloc(64*4), result = d.alloc(64*512*4);
    std::vector<float> zero(64*512);
    upload(query, zero);
    zero.resize(64*64); upload(rope, zero);
    zero.resize(64); upload(sinks, zero);
    std::vector<_Float16> kv(4608*576);
    for (int i=0; i<4608; ++i) std::fill_n(kv.begin()+576*i, 512, _Float16(i%17));
    upload(cache, kv);
    Ptr scales = d.alloc(64*16*4);
    for (int h : {32, 64}) for (int p : {0, 31, 32, 63, 64, 95, 96, 127, 128, 512, 2047, 4608, 9218}) {
        if (h == 32 && p >= 2048) continue;
        std::array<int, 2> pos{p, 0};
        upload(state, pos);
        int n = std::min(p+1, h == 32 ? 2048 : 512);
        if (h == 32) launch("hy4_ix_dense", 8, 256, {state, keys});
        launch("attend_"+to_string(h), (n+31)/32, 32, {query, rope, cache, state, keys, sinks, scratch}, h);
        launch("combine_"+to_string(h), h, 128, {scratch, state, keys, sinks, result, scales});
        std::vector<int8_t> output(h*512);
        std::vector<float> factors(h*16);
        download(scales, factors);
        download(result, output);
        if (p < 128) {
            launch("short_"+to_string(h), h, 128, {query, rope, cache, state, keys, sinks, result, scales});
            std::vector<float> packedScales(h*16);
            std::vector<int8_t> packed(h*512);
            download(scales, packedScales);
            download(result, packed);
            require(factors == packedScales && output == packed, "fused attention mismatch at " + to_string(p));
        }
        float expected = 0;
        for (int j=0; j<n; ++j) expected += (h == 32 ? j : (p+1-n+j)%4608)%17;
        expected /= n+1; // one sink with logit zero
        for (size_t j=0; j<output.size(); ++j) {
            require(output[j] == (expected == 0 ? 0 : 127), "quantized attention code mismatch");
            require(std::abs(output[j]*factors[j/32]-expected)<1e-4, "attention mismatch at " + to_string(p));
        }
    }
    constexpr int limit = 4096;
    Ptr anchor = d.alloc(8), taps = d.alloc(limit*2049*4), extended = d.alloc(2055*4);
    {
        constexpr int packet = 6464 / 4, stride = 32768;
        auto* states = static_cast<int*>(d.alloc(limit*packet*4));
        auto* val = static_cast<float*>(d.alloc(limit*stride*4));
        auto* gate = val+128;
        std::vector<float> rows(limit*256);
        for (size_t j=0; j<rows.size(); ++j) rows[j] = (int(j*43%521)-260)/91.f;
        check(hipMemcpy2D(val, stride*4, rows.data(), 256*4, 256*4, limit, hipMemcpyHostToDevice), "pool rows");
        Ptr ape = d.alloc(512*4), norm = d.alloc(128*4), freq = d.alloc(32*4);
        std::vector<float> weights(512);
        for (int j=0; j<512; ++j) weights[j] = (1+j*17%97)/113.f;
        upload(ape,weights);
        weights.resize(128); upload(norm,weights);
        weights.resize(32); upload(freq,weights);

        constexpr int ringSize = 1152*3*2*128, poolSize = (4608+limit)/4*128;
        // The ring, then the pool, its contiguous FP32 copy and its FP16 copy.
        constexpr int allPools = poolSize*2+poolSize/2;
        auto* ring = static_cast<float*>(d.alloc((ringSize+allPools)*4));
        Ptr pooled = ring+ringSize, flat = ring+ringSize+poolSize, half = ring+ringSize+poolSize*2;
        std::vector<float> seed(ringSize+allPools);
        for (size_t j=0; j<seed.size(); ++j) seed[j] = (int(j*31%199)-99)/73.f;
        std::vector<int> positions(limit*packet), ref(limit*2049), got(ref.size());
        std::vector<unsigned> refPool(seed.size()), gotPool(seed.size());
        for (int n : {32,64,96,128,192,224,256,320,352,384,448,480,512,640,768,896,1024,2048,limit}) {
            if (n<=2048) {
                for (int i=0; i<n; ++i) positions[i*packet] = 2048-n+i;
                upload(states,positions);
                for (bool wide : {false,true}) {
                    check(hipMemsetAsync(taps,0xff,ref.size()*4,d.stream), "poison dense keys");
                    if (wide) launch("hy4_ix_dense_wide",8,256,{states,taps},1,n);
                    else for (int i=0; i<n; ++i)
                        launch("hy4_ix_dense",8,256,{states+i*packet,static_cast<int*>(taps)+i*2049});
                    download(taps,wide ? got : ref);
                }
                require(got==ref, "wide dense index mismatch: "+to_string(n));
            }
            // Cross the ring wrap with each possible number of saved prefix
            // rows. Compare even the untouched slots and incomplete tail.
            for (int start : {4604,4605,4606,4607}) {
                for (int i=0; i<n; ++i) positions[i*packet] = start+i;
                upload(states,positions);
                for (bool wide : {false,true}) {
                    upload(ring,seed);
                    if (wide) launch("hy4_ix_pool_"+to_string(n),n/4+1,128,
                                     {states,val,gate,ape,norm,freq,ring,pooled,half,flat});
                    else for (int i=0; i<n; ++i)
                        launch("hy4_ix_pool",1,128,{states+i*packet,val+i*stride,gate+i*stride,
                                                    ape,norm,freq,ring,pooled,half,flat});
                    download(ring,wide ? gotPool : refPool);
                }
                require(gotPool==refPool, "wide pool mismatch: "+to_string(n)+" at "+to_string(start));
                const auto* v = reinterpret_cast<const float*>(gotPool.data())+ringSize;
                const auto* h = reinterpret_cast<const _Float16*>(v+poolSize*2);
                for (int g=start/4; g<(start+n)/4; ++g) for (int c=0; c<128; ++c) {
                    const float x = v[g/32*4096+c/4*128+g%32*4+c%4];
                    require(v[poolSize+g*128+c]==x && h[g*128+c]==_Float16(x), "pool copy mismatch: "+to_string(g));
                }
            }
        }
        // Multi-row scores share one pass over the pool. Cover verification
        // windows and the 16-row prefill pass, including a row that needs an
        // extra score tile (position 2180). Poison keys beyond the window.
        constexpr int tile = 16;
        auto* scoreTile = static_cast<int*>(d.alloc(tile*262144*4));
        std::vector<float> qrows(tile*stride);
        for (size_t j=0; j<qrows.size(); ++j) qrows[j]=(int(j*73%521)-260)/111.f;
        for (int start : {2170,2177,2301}) for (int count : {2,3,5,6,8,tile}) {
            for (int i=0; i<count; ++i) positions[i*packet]=start+i;
            upload(states,positions);
            for (bool wide : {false,true}) {
                upload(val,qrows);
                check(hipMemsetAsync(taps,0xff,ref.size()*4,d.stream), "poison sparse keys");
                int step = wide ? count : 1;
                string suffix = wide ? "_wide" : "";
                for (int i=0; i<count; i+=step) {
                    auto* packetRow = states+i*packet;
                    auto* qrow = val+i*stride;
                    launch("hy4_ix_rope"+suffix,4,128,{packetRow,qrow,freq},1,step);
                    Dispatch score{d.resolve("hy4_ix_score"+suffix),1,1,32,Size::Pools,
                                   {packetRow,qrow,qrow+2048,pooled,scoreTile},"score",0,unsigned(step)};
                    score.launch(d.stream,positions[i*packet]);
                    launch("hy4_ix_select"+suffix,1,512,{packetRow,scoreTile,static_cast<int*>(taps)+i*2049},1,step);
                }
                download(taps,wide ? got : ref);
            }
            require(got==ref, "multi-row sparse index mismatch: "+to_string(count)+" at "+to_string(start));
        }
        // A 500K-token pool is twice the 32 MiB last-level cache. Compare raw
        // score keys of one pass with one launch per row, and time both.
        {
            constexpr int first = 499984, pools = 3907;
            auto* deep = static_cast<float*>(d.alloc(size_t(pools)*4096*4));
            std::vector<float> deepKeys(size_t(pools)*4096);
            for (size_t j=0; j<deepKeys.size(); ++j) deepKeys[j] = (int(j*31%199)-99)/73.f;
            upload(deep,deepKeys);
            auto* serialScores = static_cast<int*>(d.alloc(tile*262144*4));
            for (int i=0; i<tile; ++i) positions[i*packet]=first+i;
            upload(states,positions);
            upload(val,qrows);
            launch("hy4_ix_rope_wide",4,128,{states,val,freq},1,tile);
            auto serial = [&](int count) {
                for (int i=0; i<count; ++i) {
                    Dispatch score{d.resolve("hy4_ix_score"),1,1,32,Size::Pools,
                                   {states+i*packet,val+i*stride,val+i*stride+2048,deep,serialScores+i*262144},"score"};
                    score.launch(d.stream,first+i);
                }
            };
            auto pass = [&](int count) {
                Dispatch score{d.resolve("hy4_ix_score_wide"),1,1,32,Size::Pools,
                               {states,val,val+2048,deep,scoreTile},"score",0,unsigned(count)};
                score.launch(d.stream,first);
            };
            // The control launched every pool tile of a row before the next row.
            hipFunction_t rowByRow{};
            if (controlIndex) check(hipModuleGetFunction(&rowByRow,controlIndex,"hy4_ix_score_wide"),"index control");
            auto previous = [&] {
                Ptr args[5] = {states,val,val+2048,deep,scoreTile}, params[5];
                for (int i=0; i<5; ++i) params[i] = &args[i];
                check(hipModuleLaunchKernel(rowByRow,pools,1,tile,32,1,1,0,d.stream,params,nullptr),"index control");
            };
            std::vector<int> expected(tile*262144), actual(expected.size());
            check(hipMemsetAsync(serialScores,0xff,expected.size()*4,d.stream),"poison serial scores");
            serial(tile);
            download(serialScores,expected);
            auto same = [&](const string& what) {
                download(scoreTile,actual);
                for (int i=0; i<tile; ++i)
                    require(std::equal(expected.begin()+i*262144,expected.begin()+i*262144+(first+i)/4,
                                       actual.begin()+i*262144), what+" deep score mismatch in row "+to_string(i));
            };
            check(hipMemsetAsync(scoreTile,0xff,expected.size()*4,d.stream),"poison scores");
            pass(tile);
            same("one-pass");
            check(hipMemsetAsync(scoreTile,0xff,expected.size()*4,d.stream),"poison scores");
            Dispatch four{d.resolve("hy4_ix_score_t4"),1,1,32,Size::Pools128,
                          {states,val,val+2048,deep,scoreTile},"score",0,unsigned(tile)};
            four.launch(d.stream,first);
            same("four-tile");
            {
                // Screening must pick the same keys as scoring every group.
                // These groups are not normalised, so norm bounds their length.
                auto* fullKeys = static_cast<int*>(d.alloc(tile*2049*4));
                auto* shortKeys = static_cast<int*>(d.alloc(tile*2049*4));
                Ptr deepFlat = d.alloc(deepKeys.size()*4), deepHalf = d.alloc(deepKeys.size()*2), bound = d.alloc(128*4);
                std::vector<float> f(deepKeys.size()), top(128,100/73.f);
                std::vector<_Float16> h(deepKeys.size());
                for (int g=0; g<pools*32; ++g) for (int c=0; c<128; ++c)
                    h[size_t(g)*128+c] = _Float16(f[size_t(g)*128+c] = deepKeys[size_t(g/32)*4096+c/4*128+g%32*4+c%4]);
                upload(deepFlat,f); upload(deepHalf,h); upload(bound,top);
                std::vector<int> want(tile*2049), have(want.size());
                for (Ptr p : {fullKeys,shortKeys}) check(hipMemsetAsync(p,0xff,want.size()*4,d.stream),"poison picks");
                launch("hy4_ix_select_wide",1,512,{states,scoreTile,fullKeys},1,tile);
                Dispatch screen{d.resolve("hy4_ix_screen"),2,1,256,Size::Pools2048,
                                {states,val,val+2048,deepHalf,scoreTile,bound},"screen",0,unsigned(tile)};
                screen.launch(d.stream,first);
                launch("hy4_ix_refine",1,512,{states,val,val+2048,deepFlat,scoreTile},1,tile);
                launch("hy4_ix_select_c",1,512,{states,scoreTile,shortKeys},1,tile);
                download(fullKeys,want); download(shortKeys,have);
                require(want==have,"screened picks differ");
                // Decode and draft checks launch fewer rows than the screen's groups of eight.
                for (int few : {1,2,6,8}) {
                    check(hipMemsetAsync(shortKeys,0xff,have.size()*4,d.stream),"poison picks");
                    screen.rows = unsigned(few);
                    screen.launch(d.stream,first);
                    launch("hy4_ix_refine",1,512,{states,val,val+2048,deepFlat,scoreTile},1,few);
                    launch("hy4_ix_select_c",1,512,{states,scoreTile,shortKeys},1,few);
                    download(shortKeys,have);
                    require(std::equal(have.begin(),have.begin()+few*2049,want.begin()),"screened picks differ on few rows");
                }
                std::cout << "Screened index picks ok" << std::endl;
                four.launch(d.stream,first);
            }
            if (rowByRow) { previous(); same("control"); }
            auto time = [&](auto&& run) {
                d.finish();
                auto start = Clock::now();
                for (int j=0; j<3; ++j) run();
                d.finish();
                return std::chrono::duration<double,std::micro>(Clock::now()-start).count()/3;
            };
            double us[5]{};
            for (int repeat=0; repeat<2; ++repeat) {
                us[0] += time([&]{ serial(tile); })/2;
                if (rowByRow) us[1] += time(previous)/2;
                us[2] += time([&]{ pass(tile); })/2;
                us[3] += time([&]{ serial(6); })/2;
                us[4] += time([&]{ pass(6); })/2;
            }
            std::cout << "Index score 16 rows x 124996 groups: serial/control/one-pass us " << us[0] << ' ' << us[1] << ' '
                      << us[2] << "; 6 rows serial/one-pass us " << us[3] << ' ' << us[4] << std::endl;
        }
    }
    std::vector<int> picks(limit*2049,-1), observed(2055);
    for (int slot : {15,63,127,255,511,1023,2047,4095}) {
        picks[slot*2049] = 2048;
        // Even the last slot must reference committed rows below 2100.
        std::iota(picks.begin()+slot*2049+1, picks.begin()+(slot+1)*2049, slot/128);
    }
    upload(taps, picks);
    for (int slot : {15,63,127,255,511,1023,2047,4095}) for (int base : {127,2048,2100}) for (int j=-1; j<6; ++j) {
        std::array<int,2> src{base,slot}, here{base+j,0};
        upload(state, here); upload(anchor, src);
        launch("hy4_ix_extend", 9, 256, {state,anchor,taps,extended});
        download(extended, observed);
        int past = std::min(base,2048);
        require(observed[0] == past+j+1, "wrong draft key count");
        for (int i=0; i<=past+j; ++i)
            require(observed[i+1] == (i<past ? i+(base>2048?slot/128:0) : base+i-past), "wrong draft key");
    }
    // At 2048 previous picks, all six local KV rows land in chunk 65.
    kv.assign(2106*576,0);
    for (int i=2100; i<2106; ++i) std::fill_n(kv.begin()+576*i, 512, _Float16(10));
    Ptr full = d.alloc(kv.size()*2), work = d.alloc(32*65*514*4);
    upload(full, kv);
    launch("df_attend_32",65,32,{query,rope,full,state,extended,sinks,work},32);
    launch("df_combine_32",32,128,{work,state,extended,sinks,result,scales});
    std::vector<float> factors(512);
    download(scales, factors);
    for (float f : factors) require(std::abs(127*f-60.f/2055)<1e-6f, "draft attention tail lost");

    // A nonzero gated prefix, distinct relative biases and a zero-valued
    // sink make off-by-one errors in any correction slot observable.
    Ptr rel = d.alloc(512*4), bias = d.alloc(512*4), ctx = d.alloc(32*512*4);
    std::vector<float> relative(512), gateBias(512), context(32*512,0.25f);
    for (int i=0; i<512; ++i) {
        relative[i] = -0.5f*(i%16);
        gateBias[i] = 0.125f*(i%16);
    }
    upload(rel,relative); upload(bias,gateBias); upload(ctx,context);
    kv.assign(6*576,0);
    for (int j=0; j<6; ++j) std::fill_n(kv.begin()+576*j,512,_Float16(j+1));
    upload(cache,kv);
    for (int s=1; s<=5; ++s) {
        launch("b6_prefix_"+to_string(s),32,128,{query,rope,cache,rel,sinks,sinks,bias,ctx,result,scales});
        download(scales,factors);
        float den=1, sum=0;
        for (int j=0; j<=s; ++j) {
            float w=std::exp(relative[s-j]);
            sum+=w*(j+1); den+=w;
        }
        float expected=0.25f+std::tanh(gateBias[s])*sum/den;
        for (float f : factors) require(std::abs(127*f-expected)<1e-5f, "incorrect gated prefix");
    }
    // Ties across waves favor lower IDs. Bias changes rank, not mixing weight.
    std::vector<float> route(128), offset(128);
    route[127]=std::log(3.f); offset[127]=1;
    offset[31]=offset[32]=offset[64]=0.5f;
    upload(ctx,route); upload(bias,offset);
    launch("b6_route",1,128,{ctx,bias,keys,scales});
    std::array<int,3> chosen{};
    std::array<float,3> mix{};
    download(keys,chosen); download(scales,mix);
    require(chosen==std::array{127,31,32}, "incorrect selected B6 experts");
    for (int j=0;j<3;++j) require(std::abs(mix[j]-3.998f*(j?2:3)/7)<1e-5f,"biased B6 expert weight");
    // Packed matrices have one scale plane after the entire 128-expert bank.
    constexpr size_t plane=1536*1536;
    auto* bank=static_cast<char*>(d.alloc(128*2*plane/32*34));
    auto fill = [&](int parts, int part, int expert, int value) {
        size_t start=(expert*parts+part)*plane;
        check(hipMemsetAsync(bank+start,value,plane,d.stream),"expert codes");
        static const std::vector<_Float16> ones(plane/32,1);
        check(hipMemcpyAsync(bank+128*parts*plane+start/16,ones.data(),plane/16,hipMemcpyHostToDevice,d.stream),"expert scales");
    };
    std::vector<int8_t> codes(4608,1);
    std::vector<float> inputs(144,1.f/1536), activations(4608);
    upload(result,codes); upload(query,inputs);
    for (int j=0;j<3;++j) { fill(2,0,chosen[j],j==0?15:j); fill(2,1,chosen[j],j==0?-12:j+1); }
    launch("b6_gate",384,128,{bank,keys,result,query,ctx},3);
    download(ctx,activations);
    for (int j=0;j<3;++j) {
        float g=j==0?10:j, u=j==0?-10:j+1;
        for (int k=0;k<1536;++k) require(std::abs(activations[j*1536+k]-g*u/(1+std::exp(-g)))<1e-4f,"B6 gate projection");
        fill(1,0,chosen[j],j+1);
    }
    launch("b6_down",384,128,{bank,keys,result,query,ctx},3);
    launch("b6_reduce",6,256,{ctx,scales,result,query});
    inputs.resize(48); download(query,inputs);
    for (float f:inputs) require(std::abs(127*f-(mix[0]+2*mix[1]+3*mix[2]))<1e-5f,"B6 down/reduce projection");
    std::vector<float> logits(120832, -500.f);

    // Both quantized expert banks fit the B6 scratch above. Exercise disjoint,
    // staggered and all-shared assignments with different ranks in each row.
    constexpr int width = limit, stride = 32768, routes = 16;
    std::vector<int8_t> in(width*stride);
    std::vector<float> ds(in.size()/32), expected(width*stride), actual(width*stride);
    for (size_t j=0; j<in.size(); ++j) in[j] = int(j*73%251)-125;
    for (size_t j=0; j<ds.size(); ++j) ds[j] = (1 + j%17)*0.0001f;
    Ptr iq=d.alloc(in.size()), idscale=d.alloc(ds.size()*4), routeIds=d.alloc(width*routes*4);
    Ptr destinations=d.alloc((512*(width+1)+1025)*4), out=d.alloc(actual.size()*4);
    Ptr packedTiles=d.alloc(2048+4608*48*16*36);
    Ptr gateInputs=d.alloc(2048+4608*48*16*36);
    Ptr refQ=d.alloc(in.size()), refD=d.alloc(ds.size()*4);
    upload(iq,in); upload(idscale,ds);
    constexpr int expertBytes = plane / 256 * 176;
    // Vary packed signs, scale fields and columns. Keep every possible
    // halfword finite, as IQ4 and Q5 place their metadata differently.
    std::vector<uint8_t> packed(expertBytes);
    for (size_t j=0; j<packed.size(); ++j) packed[j] = j%2 ? 1+(j*17+j/67)%43 : (j*83+j/7)%256;
    for (int j=0; j<256; ++j)
        check(hipMemcpyAsync(bank+j*expertBytes,packed.data(),expertBytes,hipMemcpyHostToDevice,d.stream), "packed experts");
    // R17 control consumes aligned headers then row-major IQ4 payloads.
    // Transpose the same superblocks the way the model loader does.
    auto* tiledBank=static_cast<char*>(d.alloc(plane/256*136*256));
    std::vector<char> raw(plane/256*136), transposed(raw.size());
    for (size_t j=0; j<256; ++j) {
        for (size_t b=0;b<plane/256;++b) {
            auto src=packed.data();
            size_t pos=(j*plane/256+b), tile=pos/256*34816;
            for (size_t i=0;i<8;++i) raw[b*136+i]=src[(tile+pos%256*8+i)%packed.size()];
            for (size_t i=0;i<128;++i) raw[b*136+8+i]=src[(tile+2048+pos%256*128+i)%packed.size()];
        }
        Weights::alignIQ4(transposed.data(),raw.data(),raw.size());
        check(hipMemcpy(tiledBank+j*raw.size(),transposed.data(),raw.size(),hipMemcpyHostToDevice),"WMMA bank");
    }
    d.finish();
    auto projections = [&](int n, int offset) {
        bool wide = n > 16;
        std::vector<int> table(n*routes);
        for (int t=0; t<n; ++t) for (int j=0; j<routes; ++j)
            // Expert zero always occurs. Vary other populations and slot
            // order across wave boundaries, including tails of 1, 2 and 3.
            if (wide) {
                int rank = (j+3*t)%routes;
                // Include one-touch and just-over-split buckets alongside
                // the fully shared expert and the ordinary mixed tail.
                table[t*routes+j] = !rank ? 0 : rank==1 && t<65 ? 254 :
                                      rank==2 && !t ? 255 : 1 + (t*37+rank*13)%253;
            } else table[t*routes+j] = offset*t+(j+3*t)%routes;
        upload(routeIds,table);
        if (wide) {
            launch("b"+to_string(n)+"_expert_bucket",512,std::min(1024,n),{routeIds,destinations});
            std::vector<int> plan(512*(width+1));
            download(destinations,plan);
            std::array<int,512> counts{};
            for (int j=0; j<n*routes; ++j) {
                int e = table[j];
                require(plan[e*(width+1)+counts[e]++] == j, "incorrect grouped route");
            }
            for (int e=0; e<512; ++e)
                require(plan[e*(width+1)+width] == counts[e], "incorrect expert population");
        } else launch("b"+to_string(n)+"_expert_pair",16*n,32,{routeIds,destinations});
        for (string quant : {"iq4", "q5"}) for (bool gate : {true,false}) {
            Ptr weights=quant=="iq4" ? tiledBank : bank;
            // Compare down against the native pack of this quant's gate.
            Ptr inQ = n>=384 && !gate ? refQ : iq;
            Ptr inD = n>=384 && !gate ? refD : idscale;
            auto execute = [&](bool reuse) {
                const bool grouped = wide && reuse;
                const string suffix = quant + (grouped ? "_group" : reuse ? "_pair" : "");
                for (int t=0; t<n; t+=grouped ? n : 16) {
                    Ptr map = reuse ? destinations : static_cast<int*>(routeIds)+t*routes;
                    auto qrow = static_cast<int8_t*>(inQ)+t*stride;
                    auto drow = static_cast<float*>(inD)+t*stride/32;
                    auto output = static_cast<float*>(out)+t*stride;
                    int y = grouped ? 512 : 16, z = grouped ? 1 : std::min(n,16);
                    if (gate) launch("expert_gate_"+suffix,384,64,{weights,weights,map,qrow,drow,output},y,z);
                    else launch("expert_down_"+suffix,384,64,{weights,map,qrow,drow,output},y,z);
                }
            };
            execute(false);
            d.finish();
            check(hipMemcpy(expected.data(),out,n*stride*4,hipMemcpyDeviceToHost),"read expert reference");
            check(hipMemsetAsync(out,0xff,n*stride*4,d.stream),"poison expert output");
            execute(true);
            d.finish();
            check(hipMemcpy(actual.data(),out,n*stride*4,hipMemcpyDeviceToHost),"read grouped output");
            for (int t=0; t<n; ++t) for (int j=t*stride; j<t*stride+routes*1536; ++j)
                if (!std::isfinite(expected[j]) || expected[j]!=actual[j])
                    throw std::runtime_error("expert mismatch: "+quant+" width "+to_string(n)+" at "+to_string(j));
            if (n>=384) {
                const int groups=512+n/8;
                auto matrix = [&] {
                    if (gate) {
                        launch("expert_offsets",512,32,{destinations,packedTiles});
                        launch("expert_gather",3,256,{destinations,packedTiles,iq,idscale,gateInputs},512);
                        launch("expert_gate_"+quant+"_wmma",48,quant=="q5" ? 1024 : 512,
                               {weights,weights,destinations,gateInputs,packedTiles},groups);
                    } else launch("expert_down_"+quant+"_wmma",96,quant=="iq4" ? 128 : 256,
                                  {weights,destinations,packedTiles,out},groups);
                };
                if (gate) {
                    launch("pack_24576",192,128,{out,refQ,refD},1,n);
                    check(hipMemsetAsync(packedTiles,0xff,2048+4608*48*16*36,d.stream),"poison route tiles");
                    check(hipMemsetAsync(gateInputs,0xff,2048+4608*48*16*36,d.stream),"poison gate inputs");
                }
                check(hipMemsetAsync(out,0xff,n*stride*4,d.stream),"poison matrix output");
                matrix(); d.finish();
                if (!gate) {
                    check(hipMemcpy(actual.data(),out,n*stride*4,hipMemcpyDeviceToHost),"read matrix output");
                    for (int t=0;t<n;++t)
                        if (std::memcmp(expected.data()+t*stride,actual.data()+t*stride,1536*routes*4))
                            throw std::runtime_error("direct gate/down mismatch "+quant+" row "+to_string(t));
                }
                string symbol = string(gate ? "expert_gate_" : "expert_down_")+quant+"_wmma";
                Dispatch prior{nullptr,48,unsigned(groups),quant=="iq4" ? 512u : 1024u,Size::Fixed,
                               {weights,weights,destinations,gateInputs,packedTiles},symbol};
                if (!gate) {
                    prior.x=96; prior.threads=quant=="iq4" ? 128 : 256;
                    prior.args={weights,destinations,packedTiles,out};
                }
                if (control) check(hipModuleGetFunction(&prior.fn,control,symbol.c_str()),"expert baseline");
                double us[2]{};
                for (int m : {0,1,1,0,1,0,0,1}) {
                    auto start=Clock::now();
                    if (m) matrix();
                    else if (control) {
                        if (gate) {
                            launch("expert_offsets",512,32,{destinations,packedTiles});
                            launch("expert_gather",3,256,{destinations,packedTiles,iq,idscale,gateInputs},512);
                        }
                        prior.launch(d.stream,0);
                    } else {
                        execute(true);
                        if (gate) launch("pack_24576",192,128,{out,refQ,refD},1,n);
                    }
                    d.finish(); us[m]+=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/4;
                }
                std::cout << "Matrix " << n << " " << quant << (gate ? " gate " : " down ") << us[0] << " vs " << us[1] << " us" << std::endl;
            }
        }
    };
    for (int n : {2,3,4,5,6,8,16}) for (int offset : {16, 11, 0}) projections(n,offset);
    for (int n : {32,64,96,128,192,224,256,320,352,384,448,480,512,640,768,896,1024,2048,limit}) projections(n,0);
    if (control) check(hipModuleUnload(control),"unload expert control");
    if (controlIndex) check(hipModuleUnload(controlIndex),"unload index control");
    Ptr lp = d.alloc(logits.size()*4), best = d.alloc(236*4), indices = d.alloc(236*4);
    int ties = 0;
    for (int id : {120831, 512, 511, 0}) {
        logits[id] = -1.f;
        upload(lp, logits);
        launch("head_tiles", 236, 512, {lp,best,indices});
        launch("head_pick", 1, 256, {best,indices,result});
        std::array<int,1> got{};
        download(result, got);
        require(got[0] == id, "argmax tie mismatch");
        launch("df_conf", 1, 512, {lp,result,scales});
        std::array<float,1> probability{};
        download(scales, probability);
        require(std::abs(probability[0] - 1.f/++ties) < 1e-6f, "draft confidence mismatch");
    }
    std::cout << "GPU: dense/sparse index, wide pooling, sink, SWA, ties, taps, chunk 65, confidence, B6 prefix, routing, Q8 and grouped IQ4/Q5 experts passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
