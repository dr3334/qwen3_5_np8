// 通过 CLI 1.9.2 同一 NeuronUsdkExecutor 对照 MDLA 分组选择、CPU 标量和 NEON。
#include "executor/neuron_usdk_executor.h"
#include "backend/api/neuron/NeuronAdapterLib.h"
#include "lfm_argmax.h"
#include <algorithm>
#include <random>
#include <vector>
#include <cstdio>
#include <cstring>

int main() {
    if (!NeuronAdapterLib::SetCustomLibPath("./libneuron_adapter.8.so")) return 2;
    mtk::NeuronUsdkExecutor exec(FileSource("probe.dla"));
    exec.setNumInputs(1);
    exec.setNumOutputs(1);
    exec.initialize();
    if (exec.getModelInputSizeBytes()!=131072 || exec.getModelOutputSizeBytes()!=108) return 3;
    exec.registerRuntimeIO();
    constexpr int vocab=64402, width=2477;
    std::vector<int16_t> x(65536);
    std::mt19937 rng(1225);
    int mismatch=0, tie=0;
    for (int n=0; n<512; ++n) {
        std::fill(x.begin(),x.end(),INT16_MAX);
        for (int i=0;i<vocab;i++)
            x[i]=n<3 ? INT16_MIN : (n<80 ? -10 : (n%3 ? int16_t(rng()) : int16_t(rng()%8-8)));
        if (n==1) x[vocab-1]=-1;
        if (n==2) x[width-1]=x[width]=2;
        if (n>=3 && n<29) x[(n-3)*width+width-1]=2;
        if (n>=29 && n<55) x[(n-29)*width]=2;
        if (n>=55 && n<80) x[(n-55)*width+5]=x[(n-55)*width+6]=x[vocab-1]=100;
        const int best=int(std::max_element(x.begin(),x.begin()+vocab)-x.begin());
        tie+=std::count(x.begin(),x.begin()+vocab,x[best])>1;
        if (lfm_argmax(x.data(),vocab)!=size_t(best)) return 4;
        std::memcpy(exec.getInputBuffer(),x.data(),x.size()*2);
        exec.runInference();
        const auto y=static_cast<const int32_t*>(exec.getOutputBuffer());
        if (y[0]<0 || y[0]>=26 || y[1+y[0]]<0 || y[1+y[0]]>=width) return 5;
        const int chosen=y[0]*width+y[1+y[0]];
        if (best!=chosen && ++mismatch<=8) {
            std::printf("mismatch n=%d ref=%d dla=%d val=%d/%d\n",n,best,chosen,x[best],x[chosen]);
        }
    }
    std::printf("samples=512 ties=%d mismatches=%d neon_mismatches=0\n",tie,mismatch);
    return mismatch?1:0;
}
