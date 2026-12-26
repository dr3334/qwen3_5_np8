#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <sys/resource.h>
#ifdef __ANDROID__
#include "executor/neuron_usdk_executor.h"
#include "backend/api/neuron/NeuronAdapterLib.h"
#else
#include "host_io.h"
#endif
using namespace std;
using Vec=vector<float>;
using Ids=vector<int>;
void require(bool b,const string &why){ if(!b){cerr<<"ERROR "<<why<<endl;exit(2);} }
double now(){return chrono::duration<double,milli>(chrono::steady_clock::now().time_since_epoch()).count();}
template<class T>vector<T> readbin(istream& f,size_t n){
    vector<T> x(n); f.read(reinterpret_cast<char*>(x.data()),n*sizeof(T));
    require(bool(f),"short read"); return x;
}
void save(const string &file,const Vec &x){
    ofstream f(file,ios::binary);
    f.write((const char*)x.data(),sizeof(float)*x.size());require(bool(f),file);
}
double compute_ms=0;
long calls=0, clipped=0, elements=0;
#ifdef Q35_RECURRENT
// CLI 1.9.2 Executor::linkModelIO 在分配时把反馈输入指向本图输出。
// 仅对 1t 递归图启用。每层 state 的旧值只在衰减时读取，输出在外积相加后产生。
struct Q35StateExecutor final : mtk::NeuronUsdkExecutor {
    using mtk::NeuronUsdkExecutor::NeuronUsdkExecutor;
    void connect(const vector<size_t>& inputs,const vector<size_t>& outputs) {
        auto pair_ports=[&](size_t bytes){
            size_t z=0;
            for(size_t i=0;i<inputs.size();++i){
                if(inputs[i]!=bytes)continue;
                while(z<outputs.size()&&outputs[z]!=bytes)++z;
                require(z<outputs.size(),"state feedback port");
                linkModelIO(i,z++);
            }
            require(z && find(outputs.begin()+z,outputs.end(),bytes)==outputs.end(),"unpaired state");
        };
        pair_ports(16*128*128*2);
        // 三帧历史的切片与拼接会重叠读写。MT8792 实测从第 2 步开始偏离，严禁回连。
    }
};
#endif
// 3.4.2 PTQ 导出的量化参数与 suppress-io 后实际尺寸，启动时逐个核验。
struct Graph {
    int t,d,k;
    float si,so,branch;
    vector<size_t> ins,outs;
    unique_ptr<mtk::NeuronUsdkExecutor> ex;
    void init(const FileSource& file,const string& key,Graph* residual=nullptr,Graph* attention=nullptr,Graph* vision_prev=nullptr){
#ifdef Q35_RECURRENT
        auto instance=make_unique<Q35StateExecutor>(file);
        instance->setNumInputs(ins.size());
        instance->setNumOutputs(outs.size());
        if(key[0]=='l' && key.find('r')!=string::npos && getenv("Q35_STATE_IO") &&
           string(getenv("Q35_STATE_IO"))=="link")instance->connect(ins,outs);
        ex=std::move(instance);
#else
        ex=make_unique<mtk::NeuronUsdkExecutor>(file);
        ex->setNumInputs(ins.size());
        ex->setNumOutputs(outs.size());
#endif
#if defined(Q35_SHARED) && defined(__ANDROID__)
        // 使用 1.9.2 自带的保留输入和 IOBuffer 接口。初次注册后不再改变指针。
#ifdef Q35_RECURRENT
        const bool fed = residual && key.find('r')!=string::npos;
        if(fed){ex->reserveInputBuffer(0); ex->reserveInputBuffer(2);}
#endif
        if(vision_prev)ex->reserveInputBuffer(0);
        if(residual)ex->reserveInputBuffer(1);
        if(attention)for(int i=5;i<=7;i++)ex->reserveInputBuffer(i);
#endif
        ex->initialize();
        for(size_t i=0;i<ins.size();i++)
            require(ex->getModelInputSizeBytes(i)==ins[i],key+" input"+to_string(i)+" actual="+to_string(ex->getModelInputSizeBytes(i))+" expected="+to_string(ins[i]));
        for(size_t i=0;i<outs.size();i++)
            require(ex->getModelOutputSizeBytes(i)==outs[i],key+" output"+to_string(i)+" actual="+to_string(ex->getModelOutputSizeBytes(i))+" expected="+to_string(outs[i]));
#if defined(Q35_SHARED) && defined(__ANDROID__)
        auto share=[&](const mtk::IOBuffer& buf,int i){
            require(buf.isAllocated()&&buf.neuronMemory&&buf.usedSizeBytes==ins.at(i),"shared shape");
            ex->setModelInput(buf,i);
            require(ex->getInputBuffer(i)==buf.buffer,"shared pointer");
        };
#ifdef Q35_RECURRENT
        if(fed){
            int p=int(residual->outs.size())-2;
            share(residual->ex->getOutput(p),0);
            share(residual->ex->getOutput(p+1),2);
        }
#endif
        if(vision_prev)share(vision_prev->ex->getOutput(0),0);
        if(residual)share(residual->ex->getOutput(0),1);
        if(attention)for(int i=5;i<=7;i++)share(attention->ex->getInput(i),i);
#endif
        ex->registerRuntimeIO();
    }
    template<class T> T* in(int i=0){return (T*)ex->getInputBuffer(i);}
    template<class T> const T* out(int i=0){return (const T*)ex->getOutputBuffer(i);}
    void put_half(int port,const Vec& x){
        size_t len=ins[port]/2;
        require(x.size()<=len,"FP16 shape");
        auto dst=in<_Float16>(port);
        for(size_t i=0;i<x.size();i++)dst[i]=x[i];
        fill(dst+x.size(),dst+len,_Float16(0));
    }
    void quant(const Vec& x,int n){
        require(x.size()==size_t(n*d) && n<=t&&ins[0]==size_t(2*t*d)&&si>0,"projection shape");
        auto a=in<int16_t>();
        float inv=1.f/si;
        elements+=x.size();
        for(size_t i=0;i<x.size();i++){
            float v=x[i]*inv;
            clipped+=fabsf(v)>32767;
            a[i]=int16_t(nearbyintf(clamp(v,-32768.f,32767.f)));
        }
        fill(a+x.size(),a+t*d,0);
    }
    void execute(){
        calls++;
        double start=now();
        ex->runInference();
        compute_ms+=now()-start;
    }
    Vec run(const Vec& x,int n,int16_t* raw=nullptr){
        quant(x,n);
        execute();
        auto z=out<int16_t>();
        Vec y(raw?0:n*k);
        if(raw)copy_n(z,n*k,raw);
        else for(size_t i=0;i<y.size();i++)y[i]=float(z[i])*so;
        return y;
    }
    void finish(Vec& hidden){
        require(hidden.size()*2<=outs[0],"residual shape");
        if(branch>0){
            auto a=out<int16_t>(),b=out<int16_t>(outs.size()-1);
            for(size_t i=0;i<hidden.size();i++)hidden[i]=(hidden[i]+a[i]*so)+b[i]*branch;
        }else{
            auto y=out<_Float16>();
            for(size_t i=0;i<hidden.size();i++)hidden[i]=y[i];
        }
    }
};
map<string,Graph> graphs;
Vec proj(const string& key,int t,const Vec& x,int n){
    return graphs.at(key+"_"+to_string(t)).run(x,n);
}
