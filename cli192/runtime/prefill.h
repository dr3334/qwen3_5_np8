#pragma once
#include "hybrid.h"

// MT8792，SDK 3.4.2。128t 分块递归一次提交，和 1t 图的 18 份 FP16 状态逐端口对应。
// 仅在 CLI 同时加载 l0p18_128 和 l0r18_1 时启用。18 份矩阵总计 9 MiB。
struct BlockPrefill {
    static constexpr const char* name="l0p18_128";
    static constexpr size_t bytes=524288;
    static void validate(Graph& g) {
        vector<size_t> ins{262144,262144,36864,917504,917504,1048576,8192,8192};
        ins.insert(ins.end(),10,917504);
        ins.insert(ins.end(),18,bytes);
        ins.insert(ins.end(),17,36864);
        ins.insert(ins.end(),{1024,256});
        vector<size_t> outs{262144};
        outs.insert(outs.end(),12,131072);
        outs.insert(outs.end(),18,bytes);
        outs.insert(outs.end(),18,2105344);
        outs.insert(outs.end(),{131072,131072,131072,103424});
        require(g.t==128&&g.d==1024&&g.k==1024&&g.ins==ins&&g.outs==outs,"128t block ports");
    }
    static void run(Vec& x,int n,vector<Block>& blocks,RuntimeCache& cache,const AttentionInputs& in){
        auto& g=graphs.at(name);
        require(n>0&&n<=128,"128t valid rows");
        g.quant(norm(x,blocks[0].pre,blocks[0].c.eps),n);
        g.put_half(1,x);
        for(int j=0;j<6;++j){
            int k=j?6+2*j:3;
            cache.full.at(j).bind(128,g.in<uint16_t>(k),g.in<uint16_t>(k+1));
        }
        memcpy(g.in<void>(5),in.mask.data(),1048576);
        memcpy(g.in<void>(6),in.co.data(),8192);
        memcpy(g.in<void>(7),in.si.data(),8192);
        for(int j=0;j<18;++j){
            auto& lc=cache.delta.at(j);
            lc.bind(g.in<int16_t>(j?35+j:2));
            if(lc.length)memcpy(g.in<void>(18+j),g.out<void>(13+j),bytes);
            else memset(g.in<void>(18+j),0,bytes);
        }
        // 有效行掩码保护短块的递归，另一个 one-hot 选择词表计算的最后一行。
        auto valid=g.in<_Float16>(53),last=g.in<_Float16>(54);
        // NP8 suppress-input 将末维为 1 的有效行端口对齐到 4 个 FP16 通道。
        fill_n(valid,512,_Float16(0));
        for(int i=0;i<128;++i){valid[4*i]=i<n;last[i]=i==n-1;}
        g.execute();
        for(int j=0;j<6;++j)
            cache.full.at(j).append(128,n,g.out<uint16_t>(1+2*j),g.out<uint16_t>(2+2*j));
        for(int j=0;j<18;++j){
            auto& lc=cache.delta.at(j);
            lc.append(n,g.out<int16_t>(31+j));
            lc.length+=n;
        }
    }
};
