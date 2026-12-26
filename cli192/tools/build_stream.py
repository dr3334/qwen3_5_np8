"""Titan 1 LFM2.5 快速包的流式入口和单图调度。只在 CLI 1.9.2 独立副本应用。"""
import argparse

from build_compact import compact, grouped
from build_fast import OUT, replace, runtime
from build_window import build, edit


def stream(main, out, cache=1024):
    main = grouped(main, out, cache)
    # 首 ID 来源为 Prefill。先真正刷出首段，再切 1t。计时延后打印以免插入用户回答。
    main = edit(main, '''    // Swap to gen mode model
    if (promptTokenSize != genTokenSize) {
        llm_swap_model(llmRuntime, genTokenSize);
    }

''','')
    mark = '    const auto emitted=std::chrono::steady_clock::now();'
    main = edit(main,mark,mark+'''
    mtk_llm_swap_model(llmRuntime, genTokenSize);
    const auto decodeReady=std::chrono::steady_clock::now();''')
    mark = '    return {promptTokPerSec, genTokPerSec};'
    main = edit(main,mark,r'''    std::fprintf(stderr,"LFM_SWITCH target=1 total_ms=%.9f\n",
        std::chrono::duration<double,std::milli>(decodeReady-emitted).count());
'''+mark)
    return edit(main,'''            llm_reset(llmRuntime);
            llm_swap_model(llmRuntime, llmModelOpt.promptTokenBatchSize);''','''            // 末次请求直接释放，保留连续请求之间原有的清空与回切。
            if (i+1 < numPrompt) {
                llm_reset(llmRuntime);
                llm_swap_model(llmRuntime, llmModelOpt.promptTokenBatchSize);
            }''')


def dispatch(src,cache=1024):
    compact(src,'group',cache)
    replace(src/'llm_runtime/llm_runtime.cpp',[
        ('    // Use multi-threading to speedup model swapping (if necessary)', '''    // 单块图同步切换，不为一项任务新建整组工作线程。
    if (mLlmDlaExecutors.size()==1) {
        CHECK(mLlmDlaExecutors.front()->hotSwapModel(tokenSize,cacheSize));
        return;
    }
    // Use multi-threading to speedup model swapping (if necessary)''')])
    # 两个常驻执行对象各自拥有绑定记录。动态 KV 偏移仍在每次 prologue 绑定。
    replace(src/'executor/neuron_usdk_executor.h',[
        ('        NeuronExecution* execution = nullptr;', '''        NeuronExecution* execution = nullptr;
        std::vector<NeuronMemory*> inputs;
        std::vector<NeuronMemory*> outputs;'''),
        ('''    std::vector<NeuronMemory*> mRegisteredInputs;
    std::vector<NeuronMemory*> mRegisteredOutputs;''','')])
    replace(src/'executor/neuron_usdk_executor.cpp',[
        ('''    mRegisteredInputs.clear();
    mRegisteredOutputs.clear();''','''    getUsdkRuntime()->inputs.clear();
    getUsdkRuntime()->outputs.clear();'''),
        ('    mRegisteredInputs.resize(getNumInputs());','''    auto& mRegisteredInputs = getUsdkRuntime()->inputs;
    mRegisteredInputs.resize(getNumInputs());'''),
        ('    mRegisteredOutputs.resize(getNumOutputs());','''    auto& mRegisteredOutputs = getUsdkRuntime()->outputs;
    mRegisteredOutputs.resize(getNumOutputs());''')])
    replace(src/'executor/executor.cpp',[
        ('    resetIORegistration();  // Force re-register all IOs',
         '    if (!isSharedWeightsUsed()) resetIORegistration();  // 常驻图分别核对每个 NeuronMemory')])

def shadow(src,cache=1024):
    dispatch(src,cache)
    replace(src/'executor/llm_ringbuffer_executor.h',[
        ('    bool mDoneInitRingBuffer = false;', '''    bool mDoneInitRingBuffer = false;
    // 16 路 × 1 KiB，按实例持有上一帧，避免从未缓存的 DMA 输入再读一遍。
    alignas(64) unsigned char mLfmTail[16][1024]{};''')])
    replace(src/'executor/llm_ringbuffer_executor.cpp',[
        ('        constexpr size_t frame=512*sizeof(int16_t);','''        constexpr size_t frame=512*sizeof(int16_t);
        size_t slot=0;'''),
        ('''            if (valid==1) {
                std::memcpy(dst,dst+frame,frame);
                std::memcpy(dst+frame,src,frame);
            } else {
                std::memcpy(dst,src+(valid-2)*frame,2*frame);
            }''','''            CHECK_LT(slot,16);
            auto prev=mLfmTail[slot++];
            if (valid==1) {
                if (isCacheEmpty) std::memset(dst,0,frame);
                else std::memcpy(dst,prev,frame);
            } else {
                std::memcpy(dst,src+(valid-2)*frame,frame);
            }
            std::memcpy(prev,src+(valid-1)*frame,frame);
            std::memcpy(dst+frame,prev,frame);''')])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=['entry','dispatch','shadow'])
    parser.add_argument('--profile',action='store_true')
    parser.add_argument('--cache',type=int,default=1024)
    a=parser.parse_args()
    if not (128<=a.cache<=128000 and a.cache%128==0):
        parser.error('当前 LFM 版本 cache 必须是 128 至 128000 之间的 128 倍数')
    OUT.mkdir(exist_ok=True,parents=True)
    if a.kind=='entry':
        name='main_stream' if a.cache==1024 else 'main_stream'+str(a.cache)
        build(lambda main,out:stream(main,out,a.cache),OUT/name)
    else:
        name=a.kind if a.cache==1024 else a.kind+str(a.cache)
        patch=shadow if a.kind=='shadow' else dispatch
        runtime(('profile_' if a.profile else '')+name,'release',lambda src:patch(src,a.cache))
