#include "vision.h"
#include <cassert>
#include <sys/wait.h>
#include <unistd.h>

// 不依赖设备，只检查与实际 C++ 入口共用的输入、位置、缓存边界。
template<class F> static void reject(const char* name,F fn){
    cout.flush();
    pid_t p=fork();
    assert(p>=0);
    if(p==0){fn();_exit(0);}
    int status=0;
    assert(waitpid(p,&status,0)==p && WIFEXITED(status) && WEXITSTATUS(status)==2);
    cout<<"PASS rejected "<<name<<"\n";
}
int main(int argc,char** argv){
    assert(argc==2);
    Config c;
    assert(c.image==248056);
    VisionInput off;
    setenv("Q35_VISION","off",1);
    unsetenv("Q35_IMAGE");unsetenv("Q35_IMAGE_LIST");
    setenv("Q35_VISION_MANIFEST","absent.graphs",1);
    off.init();off.encode();off.complete();
    assert(!off.enabled() && off.vision_calls==0);
    Position pos{};Vec dst(1024);
    auto push=[&](VisionInput& v,int tok,bool pre=true){return v.inject(tok,c.image,pre,dst.data(),pos);};
    reject("off-image",[&]{setenv("Q35_IMAGE",argv[1],1);off.init();});
    reject("off-pad",[&]{push(off,c.image);});
    reject("off-start",[&]{push(off,248053);});
    setenv("Q35_VISION","on",1);
    reject("missing-image",[&]{VisionInput v;v.init();});
    setenv("Q35_IMAGE",argv[1],1);
    reject("bad-manifest",[&]{VisionInput v;v.init();});
    unsetenv("Q35_VISION_MANIFEST");
    reject("dual-input",[&]{setenv("Q35_IMAGE_LIST","list",1);VisionInput v;v.init();});
    VisionInput v;
    v.init();v.reset();
    reject("oversized-rgb",[&]{setenv("Q35_IMAGE","emb.bf16",1);v.encode();});
    reject("short-rgb",[&]{setenv("Q35_IMAGE","params",1);v.encode();});
    reject("missing-rgb",[&]{setenv("Q35_IMAGE","absent.rgb",1);v.encode();});
    reject("no-placeholder",[&]{v.complete();});
    reject("unexpected-end",[&]{push(v,248054);});
    reject("video",[&]{push(v,248057);});
    auto fill_embedding=[&]{
        v.embedding.resize(64*1024);
        for(int i=0;i<64;i++)fill_n(v.embedding.data()+i*1024,1024,float(i+1));
    };
    fill_embedding();
    reject("short-image",[&]{push(v,248053);push(v,c.image);push(v,248054);});
    reject("long-image",[&]{push(v,248053);for(int i=0;i<65;i++)push(v,c.image);});
    reject("decode-image",[&]{push(v,248053);push(v,c.image,false);});
    // 覆盖 64 个占位符区间的全部切点以及起止符紧邻块边界的情形。
    AttentionInputs attn;
    for(int cut=1;cut<=70;cut++){
        v.reset();fill_embedding();
        int total=128+cut;
        for(int past=0;past<total;){
            int n=past==0?cut:128;
            vector<Position> coords;
            for(int j=0;j<n;j++){
                int p=past+j;
                bool image=p>=4&&p<68;
                int tok=p==3?248053:(p==68?248054:(image?c.image:42));
                assert(push(v,tok)==image);
                int k=p-4;
                int t=p<4?p:(image?4:p-56);
                Position expected={t,image?4+k/8:t,image?4+k%8:t};
                assert(pos==expected);
                if(image)assert(dst.front()==k+1 && dst.back()==k+1);
                coords.push_back(pos);
            }
            attn.prepare(c,coords,128,past);
            for(int j=0;j<n;j++){
                auto row=attn.mask.begin()+j*1024;
                assert(count(row,row+1024,_Float16(0))==past+j+1);
                for(int d=0;d<32;d++){
                    // 11,11,10 的交错坐标。最后两维 30,31 对应 T,H。
                    float angle=coords[j][d%3]*powf(10000000.f,-float(d)/32.f);
                    assert(fabs(float(attn.co[j*32+d])-cosf(angle))<.0006f);
                    assert(fabs(float(attn.si[j*32+d])-sinf(angle))<.0006f);
                }
            }
            past+=n;
        }
        v.complete();assert(v.logical==total-56 && v.index==64);
        assert(!push(v,10,false) && pos[0]==total-56 && pos[1]==pos[0] && pos[2]==pos[0]);
    }
    reject("second-image",[&]{push(v,248053);});
    v.reset();assert(!v.inside&&!v.closed&&!v.logical&&!v.index&&v.embedding.empty());
    cout<<"PASS 70 chunk splits, 8x8 MRoPE, physical mask, reset and OFF\n";
}
