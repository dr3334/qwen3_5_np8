// 测试 0.8B 的 16 个头、两种 CPU 布局、混合分段以及运行时边界。
#include "recurrent.h"
#include <cassert>
int main(){
    constexpr int count=16*128*128;
    Vec scalar(count),tile(count);
    vector<_Float16> a(count),b(count);
    for(int h=0;h<16;h++)for(int r=0;r<128;r++)for(int c=0;c<128;c++){
        int p=h*16384+r*128+c;
        int k=h*16384+(c/32)*4096+r*32+c%32;
        tile[k]=scalar[p]=float((p*31)%65537-32768)/2048;
    }
    q35_export_state<false>(scalar.data(),a.data());
    q35_export_state<true>(tile.data(),b.data());
    assert(a==b);
    for(int i=0;i<count;++i)assert(a[i]==(_Float16)scalar[i]);
    for(int groups:{1,2,3,6}){
        RecurrentDecode dec;
        for(int i=0;i<groups;i++){
            int n=18/groups;
            dec.add("l"+to_string(i*n)+"r"+to_string(n)+"_1");
            auto g=dec.groups.back();
            assert(g.full()==n/3 && g.state_in()==6+2*n/3 && g.state_out()==1+2*n/3);
            assert(g.last()==(i+1==groups));
        }
        assert(dec.layers==18);
    }
    RecurrentDecode first;
    first.add("l0r1_1");
    assert(first.layers==1 && first.groups[0].state_in()==3 && first.groups[0].state_out()==1);
    cout<<"PASS FP32 tile -> FP16, 18/6/3/2/1 decode port offsets\n";
}
