#pragma once
#include "hybrid.h"
#ifdef Q35_POOL
#include "pool.h"
#endif
#ifdef Q35_RECURRENT
#include "recurrent.h"
#include "prefill.h"
#endif
// 基线只在 CPU 递归处切图。段首为 P，随后可有完整 F，段尾为下一 Linear 的 C。
// 第一次的 C0 独立。DeltaNet 由运行时持有，FP16 残差逐段直接拷贝。
struct Chain {
#ifdef Q35_POOL
    DeltaPool pool;
#endif
#ifdef Q35_RECURRENT
    RecurrentDecode recurrent;
#endif
    void run(Vec& x,int n,int t,vector<Block>& blocks,RuntimeCache& cache,const AttentionInputs& inputs){
        auto suffix="_"+to_string(t);
        size_t first=0;
        Graph* prev=nullptr;
#ifdef Q35_RECURRENT
        if(t==128 && recurrent.block_prefill){
            BlockPrefill::run(x,n,blocks,cache,inputs);
            return;
        }
        if(t==1 && recurrent.layers){
            require(n==1,"DeltaNet decode width");
            prev=recurrent.run(x,blocks,cache,inputs,pool);
            first=recurrent.layers+recurrent.layers/3;
            if(first==blocks.size())return;
        }else
#endif
        {
        auto& start=graphs.at("l0c"+suffix);
        require(start.ins.size()==2&&start.outs.size()==2&&start.k==8224,"first segment");
        cache.delta[0].bind(start.in<int16_t>(1));
        start.quant(norm(x,blocks[0].pre,blocks[0].c.eps),n);
        start.execute();
        prev=&start;
        }
        Vec y(n*2048);
#ifdef Q35_GATE
        const int off=1;
#else
        const int off=0;
#endif
        for(size_t i=first;i<blocks.size();i++){
            Block& b=blocks[i];
            if(!b.linear)continue;
            bool hasFull=i+1<blocks.size()&&!blocks[i+1].linear;
            int next=int(i)+(hasFull?2:1);
            bool hasConv=next<int(blocks.size());
            auto& g=graphs.at(b.id+"x"+suffix);
            int selector=0,tail=0;
#ifdef Q35_FINAL
            if(!hasConv){
                tail=4;
                if(t==128){
                    selector=1;
                    auto v=g.in<_Float16>(8);
                    fill_n(v,128,_Float16(0));v[n-1]=1;
                }
            }
#endif
            require(g.ins.size()==size_t(2+off+5*hasFull+hasConv+selector)&&g.outs.size()==size_t(1+2*hasFull+2*hasConv+tail),"segment layout");
            auto& lc=cache.delta[cache.slot[i]];
            int raw=prev->outs.size()-2;
            require(prev->outs[raw]==size_t(t*8224*2)&&prev->outs[raw+1]==size_t(t*6144*2),"conv stride");
            auto q=prev->out<int16_t>(raw);
            auto act=prev->out<_Float16>(raw+1);
            lc.append(n,q);
            double begin=now();
#ifdef Q35_POOL
            pool.run(b,lc,n,y,act,q,prev->so,g.in<int16_t>(2));
#else
            b.buf.resize(6144);
            Vec z(2080);
            for(int j=0;j<n;j++){
                for(int k=0;k<6144;k++)b.buf[k]=act[j*6144+k];
#ifdef Q35_GATE
                copy_n(q+j*8224+6144,2048,g.in<int16_t>(2)+j*2048);
                for(int k=2048;k<2080;k++)z[k]=q[j*8224+6144+k]*prev->so;
#else
                for(int k=0;k<2080;k++)z[k]=q[j*8224+6144+k]*prev->so;
#endif
                b.delta(z.data(),y.data()+j*2048,lc);
            }
#endif
            lc.length+=n;
            delta_ms+=now()-begin;
#ifdef Q35_GATE
            auto dst=g.in<_Float16>(0);
            for(size_t j=0;j<y.size();j++)dst[j]=y[j]*16.f;
            if(n<t){
                memset(dst+n*2048,0,(t-n)*2048*2);
                memset(g.in<int16_t>(2)+n*2048,0,(t-n)*2048*2);
            }
#else
            g.quant(y,n);
#endif
            if(i==0)g.put_half(1,x);
#if defined(Q35_SHARED) && defined(__ANDROID__)
            else require(g.in<void>(1)==prev->out<void>(0),"residual alias");
#else
            else {
                memcpy(g.in<void>(1),prev->out<void>(0),n*1024*2);
                if(n<t)memset(g.in<uint16_t>(1)+n*1024,0,(t-n)*1024*2);
            }
#endif
            FullCache *kv=nullptr;
            if(hasFull){
                kv=&cache.full[cache.slot[i+1]];
                kv->bind(t,g.in<uint16_t>(2+off),g.in<uint16_t>(3+off));
#if defined(Q35_SHARED) && defined(__ANDROID__)
                if(cache.slot[i+1]==0)
#endif
                {
                memcpy(g.in<void>(4+off),inputs.mask.data(),inputs.mask.size()*2);
                memcpy(g.in<void>(5+off),inputs.co.data(),inputs.co.size()*2);
                memcpy(g.in<void>(6+off),inputs.si.data(),inputs.si.size()*2);
                }
            }
            if(hasConv)cache.delta[cache.slot[next]].bind(g.in<int16_t>(g.ins.size()-1));
            g.execute();
            if(hasFull)kv->append(t,n,g.out<uint16_t>(1),g.out<uint16_t>(2));
            prev=&g;
        }
#ifndef Q35_FINAL
        prev->finish(x);
#endif
    }
    static void head(Vec& last,vector<int16_t>& logits){
        auto& g=graphs.at("h_all_1");
        require(g.outs==vector<size_t>{131072,131072,131072,103424},"head outputs");
        g.quant(last,1);
        g.execute();
        read_head(g,0,logits);
    }
    static void read_head(Graph& g,size_t first,vector<int16_t>& logits){
        require(g.outs.size()==first+4,"head shards");
        size_t dst=0;
        for(size_t j=first;j<g.outs.size();j++){
            require(g.outs[j]==size_t(j==first+3?103424:131072),"head shape");
            copy_n(g.out<int16_t>(j),g.outs[j]/2,logits.data()+dst);
            dst+=g.outs[j]/2;
        }
        require(dst==logits.size(),"head length");
    }
};
