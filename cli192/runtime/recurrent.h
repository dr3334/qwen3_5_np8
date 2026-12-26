#pragma once
#include "pool.h"
#include "prefill.h"

// 仅用于 0.8B 的 1t 递归图。128t 仍由 DeltaPool 按有效行更新 FP32。
// 从 CPU NEON [head,4,key,32] 或标量 [head,key,value] 转为 MDLA FP16 [head,key,value]。
template<bool Tiled>
inline void q35_export_state(const float* src, _Float16* dst) {
    for (size_t h=0; h<16; ++h)
        for (size_t r=0; r<128; ++r)
            for (size_t c=0; c<128; c+=32) {
                size_t offset = Tiled ? c*128+r*32 : r*128+c;
                for (size_t j=0; j<32; ++j)
                    dst[h*16384+r*128+c+j] = src[h*16384+offset+j];
            }
}

struct RecurrentDecode {
    struct Group {
        string name;
        int first,count;
        int full() const { return (first+count)/3-first/3; }
        int state_in() const { return 3+full()*2+(full()?3:0); }
        int state_out() const { return 1+full()*2; }
        bool last() const { return first+count==18; }
    };
    static constexpr size_t bytes = 16*128*128*2;
    vector<Group> groups;
    int layers=0,steps=0,readers=1;
    bool swap_io=false,link_io=false,history_graph=false,block_prefill=false;
    double import_ms=0,feedback_ms=0,append_ms=0,read_head_ms=0;
    long rebound=0,copy_bytes=0;

    void reset() {
        if (steps && layers)
            fprintf(stderr,"Q35_RECURRENT layers=%d cpu_layers=%d groups=%zu steps=%d state_io=%s import_ms=%.6f feedback_ms=%.6f rebind_pairs=%ld copied_bytes=%ld history_graph=%d history_bytes=%ld copy_threads=%d append_ms=%.6f read_head_ms=%.6f\n",
                    layers,18-layers,groups.size(),steps,link_io?"link":swap_io?"swap":"copy",import_ms,feedback_ms,rebound,copy_bytes,int(history_graph),history_graph?36864L*layers*steps:0L,readers,append_ms,read_head_ms);
        steps=0;
        import_ms=feedback_ms=append_ms=read_head_ms=0;
        rebound=copy_bytes=0;
    }
    // 只接受连续的递归前缀，尾部仍可交给 CPU 和旧的 x 段。
    void add(const string& key) {
        int first=-1,count=-1;
        require(sscanf(key.c_str(),"l%dr%d_1",&first,&count)==2 &&
                key=="l"+to_string(first)+"r"+to_string(count)+"_1" &&
                first==layers && count>0 && count<=18-first &&
                ((first==0 && count==1) || (first%3==0 && count%3==0)), "recurrent layer order");
        groups.push_back({key,first,count});
        layers+=count;
    }
    void validate(size_t decode) {
        string mode=getenv("Q35_STATE_IO")?getenv("Q35_STATE_IO"):"copy";
        require(mode=="swap" || mode=="copy" || mode=="link","Q35_STATE_IO copy|swap|link");
        swap_io=mode=="swap";
        link_io=mode=="link";
        require(decode==(layers ? groups.size()+18-layers : 19),"recurrent DLA count");
        for (const auto& b:groups) {
            Graph& g=graphs.at(b.name);
            vector<size_t> ins{b.first?16448u:2048u,2048,b.first?12288u:36864u},outs{2048};
            for (int j=0;j<b.full();++j) {
                ins.insert(ins.end(),{1047552,1047552});
                if (!j) ins.insert(ins.end(),{8192,64,64});
                outs.insert(outs.end(),{1024,1024});
            }
            ins.insert(ins.end(),b.count,bytes);
            outs.insert(outs.end(),b.count,bytes);
            ins.insert(ins.end(),b.count-int(b.last()),36864);
            // 全部 18 层在一张图时，可输出已移位的 3 帧 INT16 历史。
            if(b.count==18 && count(g.outs.begin(),g.outs.end(),36864u)==18)history_graph=true;
            outs.insert(outs.end(),b.count-int(b.first!=0),history_graph?36864:16448);
            if (b.last()) outs.insert(outs.end(),{131072,131072,131072,103424});
            else outs.insert(outs.end(),{16448,12288});
            require(g.t==1 && g.ins==ins && g.outs==outs && g.si>0 && g.so>0,"recurrent ports "+b.name);
            if(history_graph)for(int j=0;j<18;++j){
                int h=j?b.state_in()+b.count+j-1:2;
                require(g.in<void>(h)!=g.out<void>(b.state_out()+b.count+j),
                        "history feedback mapping");
            }
            for(int j=0;j<b.count;++j)
                require((g.in<void>(b.state_in()+j)==g.out<void>(b.state_out()+j))==link_io,
                        "state feedback mapping");
        }
    }
    bool has_head(const string& key) const {
        return layers==18 && key==groups.back().name;
    }
    void prepare_state(Graph& g, const Group& b, RuntimeCache& cache) {
        if (steps && link_io) return;
        const double tick=now();
        for (int j=0;j<b.count;++j) {
            int a=b.state_in()+j,z=b.state_out()+j;
            if (!steps && block_prefill) {
                // 不经过 CPU FP32 重排。首个 Decode 直接取末块的 MDLA FP16 状态。
                memcpy(g.in<void>(a),graphs.at(BlockPrefill::name).out<void>(13+b.first+j),bytes);
            } else if (!steps) {
                auto& src=cache.delta.at(b.first+j).state;
                require(src.size()==bytes/2,"state length");
#if defined(__aarch64__) && defined(Q35_TILE)
                q35_export_state<true>(src.data(),g.in<_Float16>(a));
#else
                q35_export_state<false>(src.data(),g.in<_Float16>(a));
#endif
            } else if (swap_io) {
                // 同步 compute 结束后互换独立输入输出，禁止运行中或原地别名。
#ifdef __ANDROID__
                auto& in=g.ex->getInput(a);
                auto& out=g.ex->getOutput(z);
                require(in.usedSizeBytes==bytes && out.usedSizeBytes==bytes && in.sizeBytes==out.sizeBytes &&
                        in.neuronMemory && out.neuronMemory && in.neuronMemory!=out.neuronMemory,"state IOBuffer");
                swap(in,out);
#else
                swap(g.ex->in.at(a),g.ex->out.at(z));
#endif
                ++rebound;
            } else {
                memcpy(g.in<void>(a),g.out<void>(z),bytes);
                copy_bytes+=bytes;
            }
        }
        if (steps && swap_io) g.ex->registerRuntimeIO();
        if (!steps) import_ms+=now()-tick;
        else feedback_ms+=now()-tick;
    }
    void read_head(Graph& g,vector<int16_t>& logits,DeltaPool& pool) {
        double tick=now();
        const size_t first=g.outs.size()-4;
        require(logits.size()==248320,"recurrent logits");
        // 四片独立 INT16 输出，保持原版 main 的完整 logits 和 argmax。
        pool.read_parallel(4,[&](int j) {
            const size_t count=g.outs.at(first+j)/2;
            require(count==size_t(j<3?65536:51712),"head shard");
            copy_n(g.out<int16_t>(first+j),count,logits.data()+j*65536);
        });
        read_head_ms+=now()-tick;
    }
    Graph* run(Vec& x,vector<Block>& blocks,RuntimeCache& cache,const AttentionInputs& in,DeltaPool& pool) {
        readers=pool.readers;
        Graph* prev=nullptr;
        for (const auto& b:groups) {
            auto& g=graphs.at(b.name);
            if (!b.first) {
                g.quant(norm(x,blocks[0].pre,blocks[0].c.eps),1);
                g.put_half(1,x);
                cache.delta[0].bind(g.in<int16_t>(2));
            } else {
                require(prev && prev->so==g.si,"recurrent activation scale");
                int raw=int(prev->outs.size())-2;
#if defined(Q35_SHARED) && defined(__ANDROID__)
                require(g.in<void>(1)==prev->out<void>(0) && g.in<void>(0)==prev->out<void>(raw)
                        && g.in<void>(2)==prev->out<void>(raw+1),"recurrent IO alias");
#else
                memcpy(g.in<void>(1),prev->out<void>(0),2048);
                memcpy(g.in<void>(0),prev->out<void>(raw),16448);
                memcpy(g.in<void>(2),prev->out<void>(raw+1),12288);
#endif
            }
            for (int j=0;j<b.full();++j) {
                int k=j ? 6+2*j : 3;
                cache.full.at(b.first/3+j).bind(1,g.in<uint16_t>(k),g.in<uint16_t>(k+1));
            }
#if defined(Q35_SHARED) && defined(__ANDROID__)
            if (!b.first)
#endif
            if (b.full()) {
                memcpy(g.in<void>(5),in.mask.data(),8192);
                memcpy(g.in<void>(6),in.co.data(),64);
                memcpy(g.in<void>(7),in.si.data(),64);
            }
            // 当前组的 C 同时生产下一个组的首层激活，因此需要预先绑定下一层历史。
            for (int j=0;j<b.count-int(b.last());++j)
                cache.delta.at(b.first+1+j).bind(g.in<int16_t>(b.state_in()+b.count+j));
            prepare_state(g,b,cache);
            // link 模式输出会覆盖旧状态，首步诊断必须先写出输入。
            const char* trace=steps?nullptr:getenv("Q35_DUMP_RECURRENT");
            if(trace){
                ofstream f(string(trace)+"."+b.name,ios::binary);
                for(size_t i=0;i<g.ins.size();++i)f.write(g.in<char>(i),g.ins[i]);
                g.execute();
                for(size_t i=0;i<g.outs.size();++i)f.write(g.out<char>(i),g.outs[i]);
                require(f.good(),"recurrent stage dump");
            }else g.execute();
            double append_start=now();
            for (int j=0;j<b.full();++j)
                cache.full.at(b.first/3+j).append(1,1,g.out<uint16_t>(1+j*2),g.out<uint16_t>(2+j*2));
            // 各层独立读取各自的 DMA 段，入下一步前等待全部写回结束。
            pool.read_parallel(b.count,[&](int j){
                auto& lc=cache.delta.at(b.first+j);
                int r=b.state_out()+b.count+j-int(b.first!=0);
                if(history_graph){
                    // 先完成整图，再回写历史。这里的字节数与 9 MiB 递归矩阵分开记录。
                    memcpy(lc.history,g.out<void>(r),36864);
                }else lc.append(1,b.first && !j ? g.in<int16_t>(0) : g.out<int16_t>(r));
                ++lc.length;
            });
            append_ms+=now()-append_start;
            prev=&g;
        }
        ++steps;
        return prev;
    }
};
