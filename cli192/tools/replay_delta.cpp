// 仅离线复现 1t 首层误差。沿用 CLI 1.9.2 的 NeuronUsdkExecutor 和相同的真实 DMA 输入。
// 这里的计时只用于定位单层瓶颈，端到端速度必须通过 main 或 main_power 实测。
#include "backend.h"
#include "utils/NPUWareUtilsLib.h"

int main(int argc,char** argv) {
    require(argc>=3,"usage: replay_delta trace graph...");
    ScopePerformancer scope(30000);
    require(NeuronAdapterLib::SetCustomLibPath("./libneuron_adapter.8.so"),"NP8");
    for(int arg=2;arg<argc;++arg) {
        string name=argv[arg];
        Graph g{};
        g.ins={2048,2048,36864,524288,36864};
        g.outs={2048,524288,16448,16448,12288};
        g.init(FileSource(name+".dla"),name);
        ifstream trace(argv[1],ios::binary);
        ofstream dump(name+".trace",ios::binary);
        for(size_t i=0;i<g.ins.size();++i) {
            trace.read(g.in<char>(i),g.ins[i]);
            require(trace.good(),"trace length");
            dump.write(g.in<char>(i),g.ins[i]);
        }
        vector<double> samples;
        for(int j=-5;j<41;++j) {
            double start=now();
            g.execute();
            if(j>=0)samples.push_back(now()-start);
        }
        sort(samples.begin(),samples.end());
        for(size_t i=0;i<g.outs.size();++i)dump.write(g.out<char>(i),g.outs[i]);
        require(dump.good(),"diagnostic output");
        fprintf(stderr,"Q35_PROBE %s median_ms=%.6f p95_ms=%.6f\n",name.c_str(),samples[20],samples[38]);
    }
}
