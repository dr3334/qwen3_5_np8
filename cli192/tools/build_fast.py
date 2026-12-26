"""只修改 LFM 独立编译目录内的 CLI 1.9.2 源码。保留原始 main 和 8.16 设备包。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess as sp
from build_window import CLI, NDK, edit, build
from shared_np8 import CLI as BRANCH, check, digest

TOOLS = Path(__file__).resolve().parent
WORK = Path(os.environ['LFM_WORK']).resolve()
OUT = WORK / 'build'


def replace(path, changes):
    s = path.read_text()
    for old, new in changes:
        s = edit(s, old, new)
    path.write_text(s)


def profile(src):
    shutil.copyfile(TOOLS/'lfm_perf.h', src/'lfm_perf.h')
    for f, markers in {
        'executor/llm_ringbuffer_executor.cpp': [
            ('    setOffsetedCacheInputs();', 'offset'),
            ('        mRingBufferCacheManager.appendInOutCaches(', 'append')],
        'executor/llm_executor.cpp': [('    updatePosEmbAndMask(mModelTokenSize);', 'maskrope')],
        'llm_runtime/llm_runtime.cpp': [('    const auto embInputBuffer = getTextEmbedding(flattenInputTokens);', 'embed')],
        'executor/neuron_usdk_executor.cpp': [('    CHECK_NP_ERROR(mLib->NeuronExecution_compute(getUsdkRuntime()->execution));', 'compute')]
    }.items():
        path = src/f
        s = path.read_text()
        for mk, tag in markers:
            end = s.index(';',s.index(mk)) + 1
            snippet = s[s.index(mk):end]
            cond = {'compute':'getModelInputSizeBytes(0)==2048','embed':'effectiveTokenSize==1'}.get(tag,'getModelTokenSize()==1')
            scope = '{ LFM_TIMER('+tag+', '+cond+') '+snippet+' }'
            if tag == 'embed':
                scope = 'const auto embInputBuffer = [&]() { LFM_TIMER(embed, effectiveTokenSize==1) return getTextEmbedding(flattenInputTokens); }();'
            s = edit(s, snippet, scope)
        if f.endswith('/neuron_usdk_executor.cpp'):
            # 在真实 uSDK 调用点计数，单独列出计算提交和输入地址绑定。
            s=r'''namespace {
struct LfmCalls {
    unsigned long prefill=0, decode=0, bind128=0, bind1=0;
    ~LfmCalls() {
        std::fprintf(stderr,"LFM_CALLS prefill=%lu decode=%lu bind128=%lu bind1=%lu\n",
                     prefill,decode,bind128,bind1);
    }
} lfmCalls;
}
'''+s
            key='void NeuronUsdkExecutor::runInferenceImpl() {'
            s=edit(s,key,key+'\n    ++(getModelInputSizeBytes(0)==2048 ? lfmCalls.decode : lfmCalls.prefill);')
            key='void NeuronUsdkExecutor::setRuntimeOffsetedInput(const size_t index, const size_t offset) {'
            s=edit(s,key,key+'\n    ++(getModelInputSizeBytes(0)==2048 ? lfmCalls.bind1 : lfmCalls.bind128);')
        if f.endswith('llm_ringbuffer_executor.cpp') and 'const auto& srcs=getCacheOutputIdxs();' in s:
            s=edit(s,'        const auto& srcs=getCacheOutputIdxs();',
                   '        { LFM_TIMER(conv_append, getModelTokenSize()==1)\n        const auto& srcs=getCacheOutputIdxs();')
            s=edit(s,'        // Manually append KV cache via memory copy',
                   '        }\n        // Manually append KV cache via memory copy')
        path.write_text('#include "lfm_perf.h"\n'+s)


def runtime(kind, opt, patch=None):
    dst = OUT/kind
    dst.mkdir(parents=True, exist_ok=True)
    pre = dst/'jni/prebuilt'
    shutil.copytree(CLI/'jni/prebuilt', pre, dirs_exist_ok=True)
    src = pre/'src'
    shutil.copyfile(BRANCH/'jni/prebuilt/src/executor/neuron_usdk_executor.cpp', src/'executor/neuron_usdk_executor.cpp')
    if patch:
        patch(src)
    if kind.startswith('profile'):
        profile(src)
    cmd = [NDK.parents[4]/'ndk-build','-j3','NDK_PROJECT_PATH=.',
           'APP_BUILD_SCRIPT=jni/prebuilt/src/Android.mk','NDK_APPLICATION_MK=jni/prebuilt/src/Application.mk',
           'APP_OPTIM='+opt,'EXTRA_GLOBAL_CPPFLAGS=-DUSE_USDK_BACKEND -DDISABLE_LLM_LEFT_PADDING']
    sp.run(cmd, check=True, cwd=dst)
    target = dst/'libs/arm64-v8a/libmtk_llm.so'
    shutil.copyfile(target, OUT/f'{kind}.so')
    print(kind, digest(target), flush=True)


def runner(main, out):
    for f in ['lfm_argmax.h','lfm_perf.h']:
        shutil.copyfile(TOOLS/f, out/f)
    main = edit(main, 'namespace fs = std::filesystem;', r'''#include "lfm_argmax.h"
#include "lfm_perf.h"
static const bool fastArg = std::getenv("LFM_NEON") != nullptr;
static const bool profileMain = std::getenv("LFM_PROFILE") != nullptr;
static const bool auditArg = std::getenv("LFM_CHECK") != nullptr;
namespace fs = std::filesystem;''')
    old = 'utils::argmaxFrom16bitLogits(logitsType, lastLogits, tokenizer->vocabSize())'
    check(main.count(old)==2,'需同时检查首 ID 与 Decode')
    main = main.replace(old, 'lfmPick(logitsType, lastLogits, tokenizer->vocabSize())')
    mark = 'TokenType llm_digest_prompt('
    main = edit(main, mark, r'''static TokenType lfmPick(const mtk::LLMType type, void* p, size_t n) {
    if (!fastArg || type!=mtk::LLMType::INT16 || n!=64402)
        return utils::argmaxFrom16bitLogits(type,p,n);
    const auto id=lfm_argmax(static_cast<const int16_t*>(p),n);
    if (auditArg && id!=utils::argmaxFrom16bitLogits(type,p,n)) std::abort();
    return TokenType(id);
}
''' + mark)
    mk='lastLogits = mtk_llm_inference_once(llmRuntime, {inputToken});'
    main=edit(main,mk,'{ LFM_TIMER(runtime, profileMain) '+mk+' }')
    mk='    auto outputToken = lfmPick(logitsType, lastLogits, tokenizer->vocabSize());'
    pos=main.rindex(mk)
    return main[:pos]+'    LFM_TIMER(pick, profileMain)\n'+main[pos:]


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('kind', choices=['profile','profile_opt','release','main_fast'])
    kind=ap.parse_args().kind
    OUT.mkdir(exist_ok=True,parents=True)
    if kind=='main_fast':
        build(runner,OUT/kind)
    else:
        runtime(kind,'debug' if kind=='profile' else 'release')
