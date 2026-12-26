#include "hybrid.h"
#include <cassert>
// 使用真实 CLI 的余数优先切块，校验写入边界、头顺序、掩码及状态隔离。
int main(){
    Config c;
    RuntimeCache runtime(c);
    AttentionInputs a;
    vector<uint16_t> k(2*896*256),v(k),dk(2*1023*256),dv(dk),ko(2*128*256),vo(ko);
    auto& cache=runtime.full[0];
    auto& la=runtime.delta[0];
    vector<int16_t> cp(3*6144,-1),cd(3*6144,-1),raw(128*8224,-1);
    auto qkv=[](int p,int j){return p<0?int16_t(0):int16_t(1+((p*31+j*17)%30000));};
    auto value=[](int pos,int h,int d,int kind){return uint16_t(1+pos*29+h*17+d+kind*31000);};
    auto test=[&](int n,int t){
        int p=cache.length;
        auto frame=t==128?cp.data():cd.data();
        la.bind(frame);
        for(int j=0;j<3;j++)for(int d=0;d<6144;d++)
            assert(frame[j*6144+d]==qkv(p-3+j,d));
        fill(raw.begin(),raw.end(),-1);
        for(int i=0;i<n;i++)for(int d=0;d<6144;d++)raw[i*8224+d]=qkv(p+i,d);
        la.append(n,raw.data());
        for(int j=0;j<3;j++)for(int d=0;d<6144;d++)
            assert(frame[j*6144+d]==qkv(p+n-3+j,d));
        assert(runtime.delta[1].history==nullptr);
        vector<Position> pos;
        for(int i=0;i<n;i++)pos.push_back({p+i,p+i,p+i});
        a.prepare(c,pos,t,p);
        int cap=1024-t;
        cache.bind(t,t==128?k.data():dk.data(),t==128?v.data():dv.data());
        for(int j=0;j<2;j++)for(int h=0;h<2;h++){
            for(int i=0;i<cap;i++){
                for(int d:{0,15,127,255}){
                    auto actual=cache.bank[j][(h*cap+i)*256+d];
                    assert(actual==(i<p?value(i,h,d,j):0));
                }
            }
            auto& next=j?vo:ko;
            for(int i=0;i<t;i++)for(int d=0;d<256;d++)
                next[(h*t+i)*256+d]=i<n?value(p+i,h,d,j):0xffff;
        }
        for(int h=0;h<4;h++)for(int i=0;i<n;i++)for(int j=0;j<1024;j++){
            bool valid=j<p||(j>=cap && j<=cap+i);
            assert(a.mask[(h*t+i)*1024+j]==(valid?0:-10000));
        }
        cache.append(t,n,ko.data(),vo.data());
        assert(cache.length==p+n);
        assert(runtime.full[1].length==0&&runtime.delta[0].length==0);
    };
    for(int prompt:{1,2,3,4,126,127,128,129,130,131,255,256,895,896,897,898,1016,1023,1024}){
        runtime.reset();runtime.check(0);
        for(int left=prompt;left;){
            int n=left%128?left%128:128;
            test(n,128);left-=n;
        }
        for(int i=0;i<min(1024-prompt,16);i++)test(1,1);
        runtime.delta[0].state[0]=77;
        runtime.delta[0].hist.back()=44;
        runtime.reset();
        assert(!runtime.delta[0].history);
        assert(!runtime.delta[0].state[0]&&!runtime.delta[0].hist.back());
        cout<<"PASS prompt="<<prompt<<" decode="<<min(1024-prompt,16)<<" reset=ok\n";
    }
}
