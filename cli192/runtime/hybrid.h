#pragma once
#include "state.h"
#include "cache.h"
struct Config {
    int D,F,H,B,A,K,V,R,S,C,N,L,rot,m[3],image,eos,depth,heads,vd,vf;
    float eps,theta;
    Ids linear;
    Config(){
        ifstream f("params");
        f>>D>>F>>H>>B>>A>>K>>V>>R>>S>>C>>N>>L>>eps>>theta>>rot>>m[0]>>m[1]>>m[2]>>image>>eos
         >>depth>>heads>>vd>>vf;
        for(int i=0,x;i<L;i++){f>>x;linear.push_back(x);}
        require(bool(f)&&rot%2==0&&rot<=A&&K>0&&V%K==0&&H%B==0,"configuration");
    }
};
float sigmoid(float x){return 1.f/(1+expf(-x));}
float silu(float x){return x*sigmoid(x);}
void rms(float *x,int d,const Vec& w,float eps,float offset=1){
    float sum=0;
    for(int i=0;i<d;i++)sum+=x[i]*x[i];
    float a=1.f/sqrtf(sum/d+eps);
    for(int i=0;i<d;i++)x[i]=x[i]*a*(offset+w[i]);
}
Vec norm(Vec x,const Vec& w,float eps){
    for(size_t i=0;i<x.size();i+=w.size())rms(x.data()+i,w.size(),w,eps);
    return x;
}
void add(Vec& x,const Vec& y){
    require(x.size()==y.size(),"residual");
    for(size_t i=0;i<x.size();i++)x[i]+=y[i];
}
using Position=array<int,3>;
// 单个 batch 内 6 层共享因果掩码和 RoPE 表。遮挡历史空槽，当前块放在右端。
struct AttentionInputs {
    vector<_Float16> mask,co,si;
    void prepare(const Config& c,const vector<Position>& pos,int t,int past){
        // MRoPE 时间坐标不等于物理 KV 历史长度。
        int n=pos.size(),cap=1024-t;
        require(n>0&&n<=t&&past>=0&&past<=cap&&c.rot==64,"attention positions");
        mask.resize(4*t*1024);
        for(int i=0;i<t;i++){
            auto row=mask.data()+i*1024;
            fill_n(row,past,_Float16(0));
            fill(row+past,row+cap,_Float16(-10000));
            int valid=min(i+1,n);
            fill_n(row+cap,valid,_Float16(0));
            fill(row+cap+valid,row+1024,_Float16(-10000));
        }
        for(int i=1;i<4;i++)copy_n(mask.data(),t*1024,mask.data()+i*t*1024);
        co.assign(t*32,1);si.assign(t*32,0);
        for(int i=0;i<n;i++)for(int j=0;j<32;j++){
            int axis=j%3;
            if(j>=3*c.m[axis])axis=0;
            float angle=pos[i][axis]*powf(c.theta,-2.f*j/c.rot);
            co[i*32+j]=cosf(angle);si[i*32+j]=sinf(angle);
        }
    }
};
struct Block{
    const Config& c;
    bool linear;
    string id;
    Vec pre,post,conv,alog,dt,gain,qn,kn;
    Vec buf,corr;
    int layer;
    Block(const Config& cfg,int i,istream &f):c(cfg),linear(c.linear[i]),id("l"+to_string(i)),layer(i){
        pre=readbin<float>(f,c.D);post=readbin<float>(f,c.D);
        if(linear){
            conv=readbin<float>(f,(2*c.K*c.R+c.V*c.S)*c.C);
            alog=readbin<float>(f,c.V);dt=readbin<float>(f,c.V);gain=readbin<float>(f,c.S);
        }else{qn=readbin<float>(f,c.A);kn=readbin<float>(f,c.A);}
    }
    bool full(Vec& x,const Vec& u,int t,int n,FullCache& kv,const AttentionInputs& inputs){
        auto suffix="_"+to_string(t);
        bool fused=graphs.count(id+"f"+suffix);
        auto& g=graphs.at(id+(fused?"f":"a")+suffix);
        kv.bind(t,g.in<uint16_t>(1),g.in<uint16_t>(2));
        memcpy(g.in<void>(3),inputs.mask.data(),inputs.mask.size()*2);
        memcpy(g.in<void>(4),inputs.co.data(),inputs.co.size()*2);
        memcpy(g.in<void>(5),inputs.si.data(),inputs.si.size()*2);
        if(fused){
            g.put_half(6,x);g.quant(u,n);g.execute();g.finish(x);
        }else add(x,g.run(u,n));
        kv.append(t,n,g.out<uint16_t>(1),g.out<uint16_t>(2));
        return fused;
    }
    void cpu_conv(const float *x,float *y,LinearCache& cache){
        auto& hist=cache.hist;
        int r=c.R,s=c.S,kd=c.K*r,vd=c.V*s,width=2*kd+vd;
        buf.resize(width);
        for(int i=0;i<width;i++){
            const float *w=conv.data()+i*c.C;
            float a=x[i]*w[c.C-1];
            for(int j=0;j<c.C-1;j++)a+=hist[j*width+i]*w[j];
            buf[i]=silu(a);
        }
        if(c.C>1){
            memmove(hist.data(),hist.data()+width,(c.C-2)*width*sizeof(float));
            copy_n(x,width,hist.data()+(c.C-2)*width);
        }
        delta(x+width,y,cache);
    }
    void delta(const float *z,float *y,LinearCache& cache){
        auto& state=cache.state;
        int r=c.R,s=c.S,kd=c.K*r,vd=c.V*s;
        const float *b=z+vd,*a=b+c.V;
        corr.resize(s);
        double tick=now();
        for(int h=0;h<c.V;h++){
            const float *q=buf.data()+(h/(c.V/c.K))*r,*k=q+kd,*v=buf.data()+2*kd+h*s;
            float *out=y+h*s,*mem=state.data()+h*r*s;
            float qs=1e-6f,ks=1e-6f;
            for(int j=0;j<r;j++){qs+=q[j]*q[j];ks+=k[j]*k[j];}
            qs=1.f/sqrtf(qs*r);ks=1.f/sqrtf(ks);
            float u=a[h]+dt[h],decay=expf(-expf(alog[h])*(max(0.f,u)+log1pf(expf(-fabsf(u)))));
            float beta=sigmoid(b[h]);
#ifdef __aarch64__
            if(optimized && s%32==0)
                neon_update(mem,q,k,v,out,r,s,qs,ks,decay,beta);
            else
#endif
                scalar_update(mem,q,k,v,out,r,s,qs,ks,decay,beta,corr.data());
        }
        state_ms+=now()-tick;
#ifndef Q35_GATE
        for(int h=0;h<c.V;h++){
            float *out=y+h*s;
            rms(out,s,gain,c.eps,0);
            for(int j=0;j<s;j++)out[j]*=silu(z[h*s+j]);
        }
#endif
    }
    void from_conv(Graph& g,int n,LinearCache& lc,Vec& y){
        // 图输出 0 的前 6144 项只用于历史，CPU 只反量化 z/b/a。
        require(g.k==8224&&g.outs.size()==2&&g.outs[1]==size_t(g.t*6144*2),"conv shape");
        auto raw=g.out<int16_t>();
        auto act=g.out<_Float16>(1);
        lc.append(n,raw);
        buf.resize(6144);
        Vec z(2080);
        for(int i=0;i<n;i++){
            for(int j=0;j<6144;j++)buf[j]=act[i*6144+j];
            for(int j=0;j<2080;j++)z[j]=raw[i*8224+6144+j]*g.so;
            delta(z.data(),y.data()+i*2048,lc);
        }
    }
    void forward(Vec& x,int n,int t,RuntimeCache& cache,const AttentionInputs& inputs){
        auto u=norm(x,pre,c.eps);
        auto suffix="_"+to_string(t);
        int slot=cache.slot[layer];
        if(linear){
            auto& lc=cache.delta[slot];
            int width=c.V*c.S;
            Vec y(n*width);
            if(graphs.count(id+"c"+suffix)){
                auto& g=graphs.at(id+"c"+suffix);
                lc.bind(g.in<int16_t>(1));
                g.quant(u,n);g.execute();
                double tick=now();
                from_conv(g,n,lc,y);
                delta_ms+=now()-tick;
            }else{
                auto q=proj(id+"q",t,u,n);
                double tick=now();
                for(int i=0;i<n;i++)cpu_conv(q.data()+i*(q.size()/n),y.data()+i*width,lc);
                delta_ms+=now()-tick;
            }
            lc.length+=n;
            if(graphs.count(id+"p"+suffix)){
                auto& g=graphs.at(id+"p"+suffix);
                g.put_half(1,x);g.quant(y,n);g.execute();g.finish(x);
                return;
            }
            add(x,proj(id+"o",t,y,n));
        }else if(full(x,u,t,n,cache.full[slot],inputs))return;
        add(x,proj(id+"g",t,norm(x,post,c.eps),n));
    }
};
