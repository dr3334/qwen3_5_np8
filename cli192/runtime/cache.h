#pragma once
#include "backend.h"
// 线性层不存逐 token KV。递归状态和历史帧由 runtime 持有，跨 128t/1t 复用。
struct LinearCache {
    Vec state,hist;
    // 3 帧原始 INT16 QKV，直接使用已注册的图输入。两种形状的输出量化尺度必须相同。
    int16_t* history=nullptr;
    void bind(int16_t* dst,int width=6144){
        if(history==dst)return;
        if(history)copy_n(history,3*width,dst);
        else fill_n(dst,3*width,int16_t(0));
        history=dst;
    }
    void append(int n,const int16_t* raw,int stride=8224,int width=6144){
        require(n>0&&history&&stride>=width,"conv append");
        int m=min(n,3);
        if(m<3)memmove(history,history+m*width,(3-m)*width*sizeof(int16_t));
        for(int i=0;i<m;i++)copy_n(raw+(n-m+i)*stride,width,history+(3-m+i)*width);
    }
    int length=0;
    void reset(){
        fill(state.begin(),state.end(),0);
        fill(hist.begin(),hist.end(),0);
        history=nullptr;
        length=0;
    }
};
// MT8792 / NP8 suppress-io。K/V 为 head-major [2,1024-t,256]，每元素 2 字节。
// 已注册的 uSDK 输入就是缓存，常规 decode 只追加 2 KiB/层，不复制全部历史。
struct FullCache {
    int length=0,capacity=0;
    uint16_t* bank[2]{};
    void reset(){length=capacity=0;bank[0]=bank[1]=nullptr;}
    void bind(int t,uint16_t* k,uint16_t* v){
        int cap=1024-t;
        require((t==1||t==128)&&length<=cap,"KV capacity");
        uint16_t* next[]={k,v};
        if(capacity==cap){
            require(k==bank[0]&&v==bank[1],"unstable KV buffer");
            return;
        }
        require(!capacity||t==1,"decode to prompt without reset");
        for(int j=0;j<2;j++){
            fill_n(next[j],2*cap*256,uint16_t(0));
            if(length)for(int h=0;h<2;h++){
                auto dst=next[j]+h*cap*256;
                copy_n(bank[j]+h*capacity*256,min(length,capacity)*256,dst);
                if(length>capacity)copy_n(tail[j][h].data(),(length-capacity)*256,dst+capacity*256);
            }
            bank[j]=next[j];
        }
        capacity=cap;
    }
    void append(int t,int n,const uint16_t* k,const uint16_t* v){
        require(capacity==1024-t&&n>0&&n<=t&&length+n<=1024,"KV append");
        const uint16_t* src[]={k,v};
        // 最后一块可直接在图内参与注意力。保留超出 prefill bank 的尾部供切换。
        int saved=min(n,capacity-length);
        if(saved<n && length+n<1024)require(t==128,"KV spill");
        for(int j=0;j<2;j++)for(int h=0;h<2;h++){
            auto p=src[j]+h*t*256;
            copy_n(p,saved*256,bank[j]+(h*capacity+length)*256);
            if(saved<n)copy_n(p+saved*256,(n-saved)*256,tail[j][h].data());
        }
        length+=n;
    }
    array<uint16_t,128*256> tail[2][2];
};
struct RuntimeCache {
    vector<LinearCache> delta;
    vector<FullCache> full;
    vector<int> slot;
    template<class C> explicit RuntimeCache(const C& c) {
        for(int linear:c.linear){
            if(linear){
                slot.push_back(delta.size());
                delta.emplace_back();
                delta.back().state.resize(c.V*c.R*c.S);
                delta.back().hist.resize((c.C-1)*(2*c.K*c.R+c.V*c.S));
            }else{
                slot.push_back(full.size());
                full.emplace_back();
            }
        }
        require(full.size()==6 && delta.size()==18,"layer layout");
    }
    void reset(){
        for(auto& a:delta)a.reset();
        for(auto& a:full)a.reset();
    }
    void check(int n)const{
        for(auto& a:delta)require(a.length==n,"DeltaNet position");
        for(auto& a:full)require(a.length==n,"GQA position");
    }
};
