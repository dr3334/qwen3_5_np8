#include "q35_cli.h"
extern "C" void setup(Callback fn){
    host_infer=fn;
    q35=new Q35Cli(LlmModelOptions{},LlmRuntimeOptions{});
}
extern "C" void restart(int n){
    q35->reset();q35->width=128;if(n)q35->begin_prompt(n);
}
extern "C" void step(int *ids,int n,int t,int last,int16_t* result){
    q35->switch_width(t);
    long start=calls;
    auto y=q35->run(vector<int>(ids,ids+n),last?mtk::LogitsKind::LAST:mtk::LogitsKind::NONE);
    require(size_t(calls-start)==q35->step_count()-(last?0:head_calls),"call count");
    if(last)memcpy(result,y,248320*2);
}

extern "C" void close_session(){
    q35->reset();delete q35;q35=nullptr;graphs.clear();
}
extern "C" int logical_position(){return q35->vision.logical;}
extern "C" int current_length(){return q35->used;}
extern "C" int image_count(){return q35->vision.index;}
