"""使用 CLI 1.9.2 原源码与 NDK r28b 构建独立的 PowerHAL 续期入口。"""
import shutil
import subprocess as sp
import tempfile
from pathlib import Path
from shared_np8 import ROOT, WORK, EVIDENCE, PACKAGE, check, digest, dump

CLI = ROOT / 'tools/llm_cmdline_tool-1.9.2'
NDK = Path('/qwen3_5_np8/tools/android-ndk-r28b/toolchains/llvm/prebuilt/linux-x86_64/bin')
OBJ = CLI / 'obj/local/arm64-v8a'
BIN = EVIDENCE / 'window/main_window'


def edit(s, a, b):
    check(s.count(a) == 1, f'入口匹配失败 {a}')
    return s.replace(a, b)


def read(name, sha):
    path = CLI / 'jni' / name
    check(digest(path) == sha, '源码指纹不符 ' + name)
    return path.read_text()


def deps(p):
    return sorted(x.split('[')[1] for x in sp.check_output(['readelf', '-d', p], text=True).splitlines()
                  if 'NEEDED' in x)


def build(transform=None, target=BIN):
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK, prefix='power-') as tmp:
        _build(Path(tmp), transform, target)


def _build(out, transform, target):
    main = read('main/main.cpp', 'f43f88c0683c4ccb9d5e68a63cea4969c471250b7b39b54f13d2fbaac634a86c')
    lib = read('utils/NPUWareUtilsLib.cpp', 'c72ff98aaa9116ade4722c2d14da036f79c1b95b5adf0f49b515ad1d34e7b262')
    read('utils/NPUWareUtilsLib.h', 'ae04c2daa7de49aea412e63a779011a5ef27f21b4ad48d8208e9d183f5724e1f')
    # 原版单进程只申请一次。保持原有的参数组，同一时刻只持有一个锁。
    main = edit(main, 'namespace fs = std::filesystem;', r'''#include <chrono>
#include <optional>
#include <cstdio>
#include <cstdlib>
#include <cstring>
static void checkPower(const char* where) {
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono;
    static const auto start = Clock::now();
    static const bool renew = [] {
        const char* v = std::getenv("LFM_RENEW");
        if (v && std::strcmp(v, "0") && std::strcmp(v, "1")) std::exit(2);
        return !v || !std::strcmp(v, "1");
    }();
    static std::optional<ScopePerformancer> scope;
    static auto last = start;
    const auto now = Clock::now();
    if (!scope || (renew && now-last >= seconds(25))) {
        last = now;
        scope.emplace(30000);
        std::fprintf(stderr, "LFM_WINDOW renew=%d elapsed_ms=%lld where=%s\n", int(renew),
                     (long long)duration_cast<milliseconds>(now-start).count(), where);
    }
}
namespace fs = std::filesystem;''')
    main = edit(main, 'ScopePerformancer scopePerformancer; // Enable PowerHAL', 'checkPower("entry");')
    for marker, op in [('std::string prompt = prompts[i];', 'checkPower("request");'),
                       ('const auto curInputTokens = getNewTokens();', 'checkPower("prefill");'),
                       ('outputToken = llm_autoregressive_per_step(llmRuntime, tokenizer, outputToken);',
                        'if ((genTokCount & 7) == 0) checkPower("decode");')]:
        main = edit(main, marker, op + '\n        ' + marker)
    lib = edit(lib, '#include "NPUWareUtilsLib.h"', '#include <cstdio>\n#include "NPUWareUtilsLib.h"')
    lib = edit(lib, '\n};\n\nScopePerformancer::~ScopePerformancer()', r'''
    std::fprintf(stderr, "LFM_HAL handle=%d ms=%u\n", mHalHandle, ms);
};

ScopePerformancer::~ScopePerformancer()''')
    lib = edit(lib, 'mLib.fnReleasePerformanceLock(mHalHandle);', r'''const bool ok = mLib.fnReleasePerformanceLock(mHalHandle);
        std::fprintf(stderr, "LFM_RELEASE handle=%d ok=%d\n", mHalHandle, int(ok));''')
    if transform is not None:
        main = transform(main, out)
    (out / 'main.cpp').write_text(main)
    (out / 'NPUWareUtilsLib.cpp').write_text(lib)
    inc = ['-I'+str(CLI / 'jni' / name) for name in ('', 'utils', 'prebuilt', 'prebuilt/include', 'prebuilt/third_party/include')]
    cmd = [NDK/'aarch64-linux-android31-clang++', '-O2', '-DNDEBUG', '-std=c++17', '-fPIE', '-pie',
           '-fexceptions', *inc, 'main.cpp', 'NPUWareUtilsLib.cpp', OBJ/'libutils.a',
           CLI/'jni/prebuilt/libdrafter.a', '-L'+str(OBJ), '-ltokenizer', '-lmtk_llm', '-lcommon',
           '-lyaml-cpp', '-llog', '-ldl', '-Wl,--no-undefined', '-o', target.name]
    sp.run(cmd, check=True, cwd=out)
    sp.run([NDK/'llvm-strip', '--strip-unneeded', out/target.name], check=True)
    check(deps(PACKAGE/'main') == deps(out/target.name), '动态依赖不匹配')
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(out/target.name, target)
    check(digest(target) == digest(out/target.name), '已有另一版本，拒绝替换')
    dump(target.parent / ('build.json' if transform is None else target.name + '.json'), dict(main=digest(PACKAGE/'main'), main_window=digest(target),
                                       argv=list(map(str, cmd)), obj=digest(OBJ/'libutils.a')))
    print('PASS', target, digest(target))


if __name__ == '__main__':
    build()
