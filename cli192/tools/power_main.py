"""从 CLI 1.9.2 发行包生成单锁实验副本。禁止覆盖原版 main 和原始源文件。"""
from hashlib import sha256
from pathlib import Path
import os

root = Path(os.environ['CLI'])
build = Path('build/power')
build.mkdir(parents=True, exist_ok=True)


def checked(name, digest):
    data = (root / 'jni' / name).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'CLI 1.9.2 源码指纹不符 {name}')
    return data.decode()


def replace(src, before, after):
    if src.count(before) != 1:
        raise ValueError(f'插入点有误 {before}')
    return src.replace(before, after)


if (root / 'version.txt').read_text().strip() != '1.9.2':
    raise ValueError('需要 CLI 1.9.2')
main = checked('main/main.cpp', 'f43f88c0683c4ccb9d5e68a63cea4969c471250b7b39b54f13d2fbaac634a86c')
hal = checked('utils/NPUWareUtilsLib.cpp', 'c72ff98aaa9116ade4722c2d14da036f79c1b95b5adf0f49b515ad1d34e7b262')
checked('utils/NPUWareUtilsLib.h', 'ae04c2daa7de49aea412e63a779011a5ef27f21b4ad48d8208e9d183f5724e1f')
main = replace(main, 'namespace fs = std::filesystem;', '''#include "power_window.h"
static Q35PowerWindow<ScopePerformancer>& q35Power() {
    static Q35PowerWindow<ScopePerformancer> window;
    return window;
}
namespace fs = std::filesystem;''')
main = replace(main, 'ScopePerformancer scopePerformancer; // Enable PowerHAL', '(void)q35Power();')
for marker, check in [
    ('std::string prompt = prompts[i];', 'q35Power().request();'),
    ('const auto curInputTokens = getNewTokens();', 'q35Power().check("prefill");'),
    ('outputToken = llm_autoregressive_per_step(llmRuntime, tokenizer, outputToken);',
     'if ((genTokCount & 7) == 0) q35Power().check("decode");')]:
    main = replace(main, marker, check + '\n            ' + marker)
(build / 'main_power.cpp').write_text(main)
# 独立诊断入口。next token 由 FP32 参考文件指定，原始 logits 始终在库内先写出。
# 正式 main_power 完全不包含此逻辑。
teacher = replace(main, '#include <filesystem>', '#include <filesystem>\n#include <fstream>')
teacher = replace(teacher, 'TokenType outputToken = firstInputToken;', '''TokenType outputToken = firstInputToken;
    if (!std::getenv("Q35_DUMP_LOGITS")) std::exit(2);
    std::ifstream reference("teacher.ids");
    std::fprintf(stderr, "Q35_TEACHER diagnostic_only=1\\n");''')
teacher = replace(teacher, 'outputToken = llm_autoregressive_per_step(llmRuntime, tokenizer, outputToken);',
                  '''if (!(reference >> outputToken) || outputToken >= 248070) std::exit(2);
        outputToken = llm_autoregressive_per_step(llmRuntime, tokenizer, outputToken);''')
teacher = replace(teacher, 'if (isStopToken(outputToken)) {',
                  'if (isStopToken(outputToken) && genTokCount==maxResponse) {')
(build / 'main_teacher.cpp').write_text(teacher)
# 只记录真实句柄和释放结果。编译时保持 CLI 发行版的默认模式及参数组。
hal = replace(hal, '#include "NPUWareUtilsLib.h"', '#include <cstdio>\n#include "NPUWareUtilsLib.h"')
hal = replace(hal, '\n};\n\nScopePerformancer::~ScopePerformancer()', r'''
    std::fprintf(stderr, "Q35_HAL enabled=%d handle=%d ms=%u\n", int(mLock), mHalHandle, ms);
};

ScopePerformancer::~ScopePerformancer()''')
hal = replace(hal, 'mLib.fnReleasePerformanceLock(mHalHandle);',
              r'''const bool released = mLib.fnReleasePerformanceLock(mHalHandle);
        std::fprintf(stderr, "Q35_RELEASE handle=%d result=%d\n", mHalHandle, int(released));''')
(build / 'NPUWareUtilsLib.cpp').write_text(hal)
