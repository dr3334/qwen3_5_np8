#pragma once
#include "hybrid.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#ifdef Q35_RECURRENT
#include <functional>
#endif

// MT8792，16 个独立 head，各持有 64 KiB 的 FP32 递归矩阵。
// 每个任务按时间正序跑完单个 head，保持递归顺序。线程常驻，空闲时阻塞。
struct DeltaPool {
    int prompt=4,decode=1;
#ifdef Q35_RECURRENT
    // 仅在 1t 的同步 compute 返回后使用。复用 Prefill 线程，不开常驻忙等线程。
    int readers=1, items=0;
    std::function<void(int)> read_job;
#endif
    vector<thread> workers;
    mutex mu;
    condition_variable start,done;
    size_t generation=0;
    bool stop=false;
    int active=0,waiting=0;
    atomic<int> index{0};
    Block* block=nullptr;
    float *state=nullptr,*out=nullptr;
    int n=0;
    vector<_Float16> act;
    Vec ab;
    static int count(const char* name,int def){
        const char* v=getenv(name);
        int i=v?atoi(v):def;
        require(i>0&&i<=8,name);
        return i;
    }
    DeltaPool(){
#ifdef Q35_EIGHT
        prompt=count("Q35_PREFILL_THREADS",8);
#else
        prompt=count("Q35_PREFILL_THREADS",4);
#endif
        decode=count("Q35_DECODE_THREADS",1);
        act.resize(128*6144);
        ab.resize(128*32);
        int threads=max(prompt,decode);
#ifdef Q35_RECURRENT
        readers=count("Q35_COPY_THREADS",1);
        threads=max(threads,readers);
#endif
        for(int j=1;j<threads;j++)workers.emplace_back([this,j]{worker(j);});
        fprintf(stderr,"Q35_POOL prompt=%d decode=%d\n",prompt,decode);
    }
    ~DeltaPool(){
        {lock_guard<mutex> guard(mu);stop=true;}
        start.notify_all();
        for(auto& t:workers)t.join();
    }
    void worker(int id){
        unique_lock<mutex> lock(mu);
        size_t prev=0;
        for(;;){
            start.wait(lock,[&]{return stop||generation!=prev;});
            if(stop)return;
            prev=generation;
            if(id>=active)continue;
            lock.unlock();
            work();
            lock.lock();
            if(--waiting==0)done.notify_one();
        }
    }
    void dispatch(int nt){
        index.store(0,memory_order_relaxed);
        if(nt==1){work();return;}
        {
            lock_guard<mutex> guard(mu);
            active=nt;waiting=nt-1;++generation;
        }
        start.notify_all();
        work();
        unique_lock<mutex> lock(mu);
        done.wait(lock,[this]{return waiting==0;});
    }
#ifdef Q35_RECURRENT
    template<class Job> void read_parallel(int size, Job job){
        if(readers==1){
            for(int i=0;i<size;i++)job(i);
            return;
        }
        items=size;
        read_job=job;
        dispatch(min(size,readers));
        read_job=nullptr;
    }
#endif
    void work(){
#ifdef Q35_RECURRENT
        if(read_job){
            for(int j=index.fetch_add(1,memory_order_relaxed);j<items;j=index.fetch_add(1,memory_order_relaxed))
                read_job(j);
            return;
        }
#endif
        for(int h=index.fetch_add(1,memory_order_relaxed);h<16;h=index.fetch_add(1,memory_order_relaxed)){
            float *mem=state+h*128*128;
            float multiplier=-expf(block->alog[h]);
            for(int j=0;j<n;j++){
                alignas(64) float q[128],k[128],v[128];
                auto src=act.data()+j*6144+h*128;
                for(int d=0;d<128;d++){
                    q[d]=src[d];
                    k[d]=src[d+2048];
                    v[d]=src[d+4096];
                }
                float qs=1e-6f,ks=1e-6f;
                for(int d=0;d<128;d++){qs+=q[d]*q[d];ks+=k[d]*k[d];}
                qs=1.f/sqrtf(qs*128);ks=1.f/sqrtf(ks);
                float u=ab[j*32+16+h]+block->dt[h];
                float decay=expf(multiplier*(max(0.f,u)+log1pf(expf(-fabsf(u)))));
                float beta=sigmoid(ab[j*32+h]);
                auto y=out+j*2048+h*128;
#ifdef __aarch64__
                neon_update(mem,q,k,v,y,128,128,qs,ks,decay,beta);
#else
                float corr[128];
                scalar_update(mem,q,k,v,y,128,128,qs,ks,decay,beta,corr);
#endif
            }
        }
    }
    void run(Block& b,LinearCache& lc,int valid,Vec& y,const _Float16* data,
             const int16_t* raw,float scale,int16_t* z){
        require(b.c.V==16&&b.c.K==16&&b.c.R==128&&b.c.S==128,"Delta dimensions");
        state=lc.state.data();block=&b;n=valid;out=y.data();
        // 先将 FP16 激活顺序搬出 uSDK 缓冲区，避免线程跨步读设备内存。
        memcpy(act.data(),data,n*6144*2);
        for(int j=0;j<n;j++){
            auto src=raw+j*8224+6144;
            memcpy(z+j*2048,src,2048*2);
            for(int k=0;k<32;k++)ab[j*32+k]=src[k+2048]*scale;
        }
        double begin=now();
        dispatch(n==1?decode:prompt);
        state_ms+=now()-begin;
    }
};
