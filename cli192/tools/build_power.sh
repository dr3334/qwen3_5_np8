#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$(realpath "$0")")/../.." && pwd)
export Q35_WORK=${Q35_WORK:-/qwen3_5_np8/work/q35-p0p4}
source "$repo/vision/src/env.sh"
out="$R/outputs/PowerDelta192/artifacts"
mkdir -p "$out"
bin="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
obj="$CLI/obj/local/arm64-v8a"
test "$(sha256sum "$CLI/libs/arm64-v8a/main" | cut -d' ' -f1)" = 277c267623f3443bdd7d53663faa0d344f6766680e7c353d85ad7740591f4580
# 假时钟只验证锁的生命周期与参数边界，设备成功与否仍检查实际句柄和释放结果。
clang++-18 -std=c++17 -I"$F" "$Q/cli192/tools/power_window_test.cpp" -o build/window_test
(
    ./build/window_test
    for value in 0 999 120001 -1 '+10000' bad '10000x' ''; do
        if Q35_POWERHAL_MS="$value" Q35_POWERHAL_RENEW_MS=0 ./build/window_test invalid; then exit 1; else test "$?" = 2; fi
    done
    for value in 1 30000 40000; do
        if Q35_POWERHAL_MS=30000 Q35_POWERHAL_RENEW_MS="$value" ./build/window_test invalid; then exit 1; else test "$?" = 2; fi
    done
    echo 'PASS window_test'
) >logs/window_test.log 2>&1
python3 "$Q/cli192/tools/power_main.py"
target=${1:-main_power}
[[ "$target" == main_power || "$target" == main_teacher ]]
"$bin/aarch64-linux-android31-clang++" -O2 -DNDEBUG -std=c++17 -fPIE -pie -fexceptions \
    -I"$CLI/jni" -I"$CLI/jni/utils" -I"$CLI/jni/prebuilt" -I"$CLI/jni/prebuilt/include" -I"$CLI/jni/prebuilt/third_party/include" -I"$F" \
    build/power/"$target".cpp build/power/NPUWareUtilsLib.cpp "$obj/libutils.a" "$CLI/jni/prebuilt/libdrafter.a" \
    -L"$obj" -ltokenizer -lmtk_llm -lcommon -lyaml-cpp -llog -ldl -Wl,--no-undefined -o "build/$target"
"$bin/llvm-strip" --strip-unneeded "build/$target"
deps() { readelf -d "$1" | awk '/NEEDED/{print $NF}' | sort; }
diff -u <(deps "$CLI/libs/arm64-v8a/main") <(deps "build/$target")
cp "build/$target" "$out/"
sha256sum "$CLI/libs/arm64-v8a/main" "$obj/libutils.a" "$out/$target" | tee "logs/$target.sha256"
