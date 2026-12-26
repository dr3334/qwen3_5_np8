#pragma once
#include "backend.h"
#ifdef __aarch64__
#include <arm_neon.h>
#endif

// MT8792 上分别累计整个 DeltaNet CPU 段及递归矩阵耗时。按 token 计时，避免在每个 head 读时钟。
double delta_ms=0,state_ms=0;
bool optimized=true;
void scalar_update(float *mem,const float *q,const float *k,const float *v,float *out,
                   int r,int s,float qs,float ks,float decay,float beta,float *corr){
    fill_n(corr,s,0.f);
    for(int i=0;i<r;i++){
        float *row=mem+i*s;
        float ki=k[i]*ks;
        for(int j=0;j<s;j++){row[j]*=decay;corr[j]+=ki*row[j];}
    }
    for(int j=0;j<s;j++){corr[j]=(v[j]-corr[j])*beta;out[j]=0;}
    for(int i=0;i<r;i++){
        float *row=mem+i*s;
        float ki=k[i]*ks,qi=q[i]*qs;
        for(int j=0;j<s;j++){row[j]+=ki*corr[j];out[j]+=qi*row[j];}
    }
}
#ifdef __aarch64__
// 每头 64 KiB。每次取 32 个 value 列，16 KiB 工作集。首次遍历只读，第二次合并衰减和外积写回。
// 保持 key 维累加次序，避免低精度状态或逐步缩放带来的漂移。
static void neon_update(float *__restrict mem,const float *q,const float *k,const float *v,
                        float *__restrict out,int r,int s,float qs,float ks,float decay,float beta){
    for(int col=0;col<s;col+=32){
        float32x4_t corr[8]{},acc[8]{};
        for(int i=0;i<r;i++){
#ifdef Q35_TILE
            const float *p=mem+col*r+i*32;
#else
            const float *p=mem+i*s+col;
#endif
            float ki=k[i]*ks;
#pragma clang loop unroll(full)
            for(int j=0;j<8;j++)
                corr[j]=vfmaq_n_f32(corr[j],vmulq_n_f32(vld1q_f32(p+4*j),decay),ki);
        }
#pragma clang loop unroll(full)
        for(int j=0;j<8;j++)
            corr[j]=vmulq_n_f32(vsubq_f32(vld1q_f32(v+col+4*j),corr[j]),beta);
        for(int i=0;i<r;i++){
#ifdef Q35_TILE
            float *p=mem+col*r+i*32;
#else
            float *p=mem+i*s+col;
#endif
            float ki=k[i]*ks,qi=q[i]*qs;
#pragma clang loop unroll(full)
            for(int j=0;j<8;j++){
                auto row=vfmaq_n_f32(vmulq_n_f32(vld1q_f32(p+4*j),decay),corr[j],ki);
                vst1q_f32(p+4*j,row);
                acc[j]=vfmaq_n_f32(acc[j],row,qi);
            }
        }
        for(int j=0;j<8;j++)vst1q_f32(out+col+j*4,acc[j]);
    }
}
#endif
