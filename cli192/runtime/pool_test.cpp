#include "pool.h"
#include <cassert>
#include <random>
// 以旧版单线程的逐 token FP32 标量状态为基准，涵盖重置、两类分块和多线程。
int main(){
    Config c;
    ifstream w("text.f32",ios::binary);
    readbin<float>(w,c.D);
    Block b(c,0,w);
    mt19937 rng(31);
    vector<pair<int,int>> settings={{1,1},{3,2},{4,1},{8,1},{8,4}};
    for(auto [p,d]:settings){
        setenv("Q35_PREFILL_THREADS",to_string(p).c_str(),1);
        setenv("Q35_DECODE_THREADS",to_string(d).c_str(),1);
#ifdef Q35_RECURRENT
        setenv("Q35_COPY_THREADS",to_string(p).c_str(),1);
#endif
        DeltaPool pool;
        LinearCache ref,run;
        ref.state.resize(16*128*128);run.state.resize(16*128*128);
        b.buf.resize(6144);
        for(int n:{1,3,128,1,1,1,7,1,2,17,1}){
            constexpr float scale=.001f;
            vector<_Float16> act(n*6144);
            vector<int16_t> raw(n*8224),z(n*2048);
            for(auto& x:act)x=(_Float16)((int(rng()%2000)-1000)*.00075f);
            for(auto& x:raw)x=int(rng()%6000)-3000;
            Vec a(n*2048),y(n*2048),h(2080);
            for(int i=0;i<n;i++){
                for(int j=0;j<6144;j++)b.buf[j]=act[i*6144+j];
                for(int j=0;j<2080;j++)h[j]=scale*raw[i*8224+6144+j];
                b.delta(h.data(),a.data()+i*2048,ref);
            }
            pool.run(b,run,n,y,act.data(),raw.data(),scale,z.data());
            for(int i=0;i<n;i++)for(int k=0;k<2048;k++)assert(z[i*2048+k]==raw[i*8224+6144+k]);
            assert(a==y&&ref.state==run.state);
#ifdef Q35_RECURRENT
            // 在 FP32 更新和同步收尾之间来回切换，检查每个独立分片仅处理一次。
            for(int jobs:{18,4,1,6}){
                vector<int> visits(jobs);
                pool.read_parallel(jobs,[&](int j){++visits.at(j);});
                assert(all_of(visits.begin(),visits.end(),[](int v){return v==1;}));
            }
#endif
            if(n==7){ref.reset();run.reset();}
        }
        cout<<"PASS "<<p<<"/"<<d<<" scalar FP32 states and outputs bit-exact\n";
    }
}
