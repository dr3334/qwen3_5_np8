"""CLI 1.9.2 的 LFM2.5-230M 专用后端。限制为单请求、右补齐、1024c、greedy。"""
import argparse
from build_fast import OUT, runtime, replace, runner
from build_window import build, edit
from shared_np8 import check


def compact(src,mode,cache=1024):
    size={'group':108,'raw':131072}[mode]
    exe=src/'executor/llm_executor.cpp'
    ring=src/'executor/llm_ringbuffer_executor.cpp'
    rt=src/'llm_runtime/llm_runtime.cpp'
    first='    // Ensure all stride sizes are the same across cache inputs'
    last='    // Verify cache type size using the first cache'
    s=exe.read_text()
    s=s[:s.index(first)]+s[s.index(last):]
    exe.write_text(s)
    replace(exe,[
        # 此处 index 为已消费个数，允许恰好 1024。setPosEmbed 仍禁止访问位置 1024。
        ('    if (effectiveTokenIndex >= kMaxTokenLength) {\n        LOG(FATAL) << "Attempting to set token index',
         '    if (effectiveTokenIndex > kMaxTokenLength) {\n        LOG(FATAL) << "Attempting to set token index'),
        ('    mCacheShapes.resize(numInputCaches);',r'''    CHECK_EQ(numInputCaches, 28);
    CHECK_EQ(getBatchSize(), 1);
    CHECK_EQ(getCacheLength(), 1024);
    CHECK_EQ(kCacheTypeSize, 2);
    CHECK(!kInitCacheFile && kInitTokenIndex == 0 && !isEnabledCacheEviction());
    mCacheShapes.resize(numInputCaches);'''),
        ('''        CHECK_EQ(cacheShape[kCacheLengthDim], getCacheLength())
            << "Please ensure the cache size option is set correctly.";''', r'''        // LFM2.5-230M 只有 2、4、6、8、10、12 是全注意力层。
        const size_t layer=i/2;
        const bool conv=(layer==0 || layer%2==1);
        CHECK_EQ(cacheShape[0], 1);
        CHECK_EQ(cacheShape[1], (conv ? 1 : 8));
        CHECK_EQ(cacheShape[2], (conv ? 2 : 1024));
        CHECK_EQ(cacheShape[3], (conv ? 512 : 64));'''),
        ('    const auto& cacheShape = mCacheShapes[0];','    const auto& cacheShape = mCacheShapes[4];'),
        ('    updatePosEmbAndMask(mModelTokenSize);',r'''    updatePosEmbAndMask(mModelTokenSize);
    CHECK_EQ(getModelOutputSizeBytes(0), LFM_OUT_BYTES);
    CHECK_EQ(getLeftPadding(), 0);
    CHECK(mModelTokenSize==128 || mModelTokenSize==1);
    if (mModelTokenSize==128) {
        // 独立 256 字节保留区，不覆盖任何一个有效的 RoPE 元素。
        CHECK_EQ(getModelInputSizeBytes(IOKind::RotEmb,0), 16640);
        auto sel=static_cast<int16_t*>(getInputBuffer(IOKind::RotEmb,0))+128*64;
        std::memset(sel,0,128*sizeof(*sel));
        CHECK_LT(getRightPadding(),128);
        sel[127-getRightPadding()]=32767;
    }'''.replace('LFM_OUT_BYTES',str(size))),
    ])
    if cache != 1024:
        replace(exe, [('getCacheLength(), 1024','getCacheLength(), '+str(cache)),
                      ('conv ? 2 : 1024','conv ? 2 : '+str(cache))])
    replace(ring,[
        ('    for (const auto i : this->getCacheInputIdxs()) {\n        this->setRuntimeOffsetedInput(i, ringOffsetBytes);',
         '''    const auto& inputs=this->getCacheInputIdxs();
    for (size_t j=0;j<inputs.size();++j) {
        if (mCacheShapes[j][2]==2) continue;
        this->setRuntimeOffsetedInput(inputs[j], ringOffsetBytes);'''),
        ('        cacheShapesForRB.emplace_back(cacheShape.begin(), cacheShape.end());',
         '''        if (cacheShape[2]==1024) cacheShapesForRB.emplace_back(cacheShape.begin(), cacheShape.end());'''),
        ('    mRingBufferCacheManager.initialize(cacheShapesForRB,', '''    CHECK_EQ(cacheShapesForRB.size(), 12);
    mRingBufferCacheManager.initialize(cacheShapesForRB,'''),
        ('        this->getInput(cacheIdx).sizeBytes += ringBufferOverheadSizeBytes;',
         '''        if (this->getModelInputSizeBytes(cacheIdx) != 2048)
            this->getInput(cacheIdx).sizeBytes += ringBufferOverheadSizeBytes;'''),
        ('''    std::vector<void*> inputCaches(numCaches), outputCaches(numCaches);
    for (size_t i = 0; i < numCaches; i++) {
        inputCaches[i] = this->getInputBuffer(inputCacheIdxes[i]);
        outputCaches[i] = this->getOutputBuffer(outputCacheIdxes[i]);
    }''', '''    std::vector<void*> inputCaches, outputCaches;
    for (size_t i=0; i<numCaches; ++i) {
        if (mCacheShapes[i][2]==2) continue;
        inputCaches.push_back(this->getInputBuffer(inputCacheIdxes[i]));
        outputCaches.push_back(this->getOutputBuffer(outputCacheIdxes[i]));
    }
    CHECK_EQ(inputCaches.size(),12);'''),
        ('        // Manually append KV cache via memory copy', r'''        // 两帧 ShortConv 独立更新。每路只保留最后 2048 字节，跳过右补齐。
        const auto& srcs=getCacheOutputIdxs();
        const auto& dsts=getCacheInputIdxs();
        const size_t valid=getValidModelNumInputToken();
        CHECK(valid>0 && valid<=128);
        constexpr size_t frame=512*sizeof(int16_t);
        for (size_t i=0;i<dsts.size();++i) {
            if (mCacheShapes[i][2]!=2) continue;
            auto dst=static_cast<char*>(this->getInputBuffer(dsts[i]));
            const auto src=static_cast<const char*>(this->getOutputBuffer(srcs[i]));
            if (valid==1) {
                std::memcpy(dst,dst+frame,frame);
                std::memcpy(dst+frame,src,frame);
            } else {
                std::memcpy(dst,src+(valid-2)*frame,2*frame);
            }
        }
        // Manually append KV cache via memory copy'''),
        ('        cacheBuffers[i] = cacheRingBuffer + ringOffsetBytes;',
         '        cacheBuffers[i] = cacheRingBuffer + (mCacheShapes[i][2]==2 ? 0 : ringOffsetBytes);'),
        ('            return {buffer + ringOffsetBytes, size};',
         '            return {buffer + (size==2048 ? 0 : ringOffsetBytes), size};'),
        ('    if (!mRingBufferCacheManager.rollback(tokenCount, modelBatchSize, cacheLength)) {',
         '''    CHECK_EQ(tokenCount,0) << "LFM compact does not support speculative rollback";
    if (!mRingBufferCacheManager.rollback(tokenCount, modelBatchSize, cacheLength)) {'''),
    ])
    if cache != 1024:
        replace(ring,[('cacheShape[2]==1024','cacheShape[2]=='+str(cache))])
    replace(rt, [
        ("""            size_t sizePerCache;
            llmDlaExec->getCacheBuffersWithSize(cacheBuffers, sizePerCache);""",
         """            std::vector<size_t> sizePerCache;
            llmDlaExec->getCacheBuffersWithSizes(cacheBuffers, sizePerCache);"""),
        ('cacheBuffers[i], sizePerCache);','cacheBuffers[i], sizePerCache[i]);'),
        ('        return logitsSize / numTotalTokens;', '        return logitsSize;'),
        ('    const size_t logitsSizePerToken = executor->getModelOutputSizeBytes() / execNumTokens;',
         '''    // 输出已在图内选择了当前块最后一个有效位置。禁止取全行分数。
    CHECK(outputKind!=LogitsKind::FULL && getEffectiveBatchSize()==1);
    CHECK_EQ(executor->getModelOutputSizeBytes(),LFM_OUT_BYTES);
    return Batched<void*>{logitsBuffer};
    const size_t logitsSizePerToken = executor->getModelOutputSizeBytes() / execNumTokens;'''.replace('LFM_OUT_BYTES',str(size))),
    ])
    s=rt.read_text()
    pos=s.index('    return Batched<void*>{logitsBuffer};')+len('    return Batched<void*>{logitsBuffer};')
    rt.write_text(s[:pos]+s[s.index('\n}',pos):])


def grouped(main,out,cache=1024):
    main=runner(main,out)
    # 此入口固定接收图内贪心结果，移除诊断版 CPU 选择开关。
    for line in ('#include "lfm_argmax.h"', 'static const bool fastArg = std::getenv("LFM_NEON") != nullptr;',
                 'static const bool auditArg = std::getenv("LFM_CHECK") != nullptr;'):
        main=edit(main,line+'\n','')
    main=edit(main,'    double elapsed = timer.reset();\n    LOG(INFO) << "Done model init.',r'''    if (llmModelOpt.modelOutputType != mtk::LLMType::INT32 ||
        mtk_llm_get_per_token_logits_size(*llmRuntime) != 27*sizeof(int32_t) ||
        llmModelOpt.numLayer!=14 || llmModelOpt.hiddenSize!=1024 ||
        llmModelOpt.cacheSize!=1024 || llmModelOpt.promptTokenBatchSize!=128 ||
        llmModelOpt.genTokenBatchSize!=1 || llmModelOpt.maxTokenLength!=1024) {
        LOG(FATAL) << "Expected LFM compact INT32 group output and 128t/1t, 1024c.";
    }
    double elapsed = timer.reset();
    LOG(INFO) << "Done model init.''')
    main=edit(main,'    // Convert string to tokens',r'''    const auto requestStart=std::chrono::steady_clock::now();
    // Convert string to tokens''')
    main=edit(main,'    // Swap to gen mode model',r'''    const auto idReady=std::chrono::steady_clock::now();
    // Swap to gen mode model''')
    main=edit(main,'    std::cout << tokStr << std::flush;\n    fullResponse += tokStr;',r'''    std::cout << tokStr << std::flush;
    const auto emitted=std::chrono::steady_clock::now();
    fullResponse += tokStr;''')
    main=edit(main,'    // Show the output tokens if the input is also tokens',r'''    std::fprintf(stderr,"LFM_FIRST id_us=%lld print_us=%lld\n",
        (long long)std::chrono::duration_cast<std::chrono::microseconds>(idReady-requestStart).count(),
        (long long)std::chrono::duration_cast<std::chrono::microseconds>(emitted-requestStart).count());
    // Show the output tokens if the input is also tokens''')
    main=edit(main,'    double elapsed = 0, genTotalTime = 0;', '    double elapsed = 0, genTotalTime = 0, firstStep = 0;')
    main=edit(main,'        genTotalTime += elapsed;', '        genTotalTime += elapsed;\n        if (genTokCount==1) firstStep=elapsed;')
    main=edit(main,'    return generatedTokens;',r'''    std::fprintf(stderr,"LFM_DECODE steps=%zu total_ms=%.9f first_ms=%.9f\n",
                 genTokCount,genTotalTime*1000,firstStep*1000);
    return generatedTokens;''')
    main=edit(main,'    mtk_llm_hint_num_prompt_tokens(llmRuntime, inputTokens.size());',r'''    if (inputTokens.empty() || inputTokens.size()>llmModelOpt.maxTokenLength) {
        std::fprintf(stderr,"LFM: expected 1..1024 input tokens\n");
        std::exit(2);
    }
    mtk_llm_hint_num_prompt_tokens(llmRuntime, inputTokens.size());''')
    main=edit(main,'    genTokPerSec = double(genTokCount) / genTotalTime;',
              '    genTokPerSec = genTotalTime>0 ? double(genTokCount) / genTotalTime : 0;')
    main=edit(main,'    promptTokPerSec = idealPromptSize / promptTimeTaken;',
              '    promptTokPerSec = inputTokenCount / promptTimeTaken;')
    if cache != 1024:
        for tag in ('cacheSize!=','maxTokenLength!=','1t, ','1..'):
            main=edit(main,tag+'1024',tag+str(cache))
    start=main.index('    if (!fastArg')
    end=main.index('\n}',start)
    return main[:start]+r'''    if (!p || n!=64402 || type!=mtk::LLMType::INT32) std::abort();
    // 输出是 INT32 [优胜组, 每组内的最优位置]，CPU 只取两个数。
    const auto a=static_cast<const int32_t*>(p);
    const auto row=a[0];
    if (row<0 || row>=26) std::abort();
    const auto col=a[1+row];
    if (col<0 || col>=2477) std::abort();
    return TokenType(row*2477+col);'''+main[end:]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['group','raw' ])
    p.add_argument('--profile',action='store_true')
    p.add_argument('--entry',action='store_true')
    a=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if a.entry:
        check(a.kind=='group','仅 group 需要组索引入口')
        build(grouped,OUT/'main_lfm192')
    else:
        runtime(('profile_' if a.profile else '')+'compact_'+a.kind,'release',lambda src:compact(src,a.kind))
