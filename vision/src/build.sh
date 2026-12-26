#!/bin/bash
set -euo pipefail
source "$(dirname "$(realpath "$0")")/env.sh"
test "$(cat "$CLI/version.txt")" = 1.9.2
"$PY" "$R/environment/check-converter.py"
kind=${1:-all}
if [[ ! -e "$DEPS/release-overlay/mtk_llm_sdk/__init__.py" ]]; then
    bash "$R/environment/prepare.sh" qwen3.5-dense
fi
mkdir -p release-overlay
cp -r "$DEPS/release-overlay/mtk_llm_sdk" release-overlay/
cp -r "$Q/sdk342/mtk_llm_sdk/." release-overlay/mtk_llm_sdk/
if [[ "$kind" = all || "$kind" = graph ]]; then
    "$PY" -u -m mtk_llm_sdk.ptq qwen3_5 --vision-encoder --precision "$VISION_PRECISION" --ends > logs/blocks_all.log 2>&1
    "$PY" -u -m mtk_llm_sdk.ptq qwen3_5 --vision-encoder --precision "$VISION_PRECISION" --join 14 4 > logs/join.log 2>&1
fi
if [[ "$kind" == graph ]];then python3 "$S/manifest.py"; exit 0;fi
[[ "$kind" == all || "$kind" == runtime || "$kind" == text ]]
flags=(-std=c++17 -O3 -fPIC -DQ35_CHAIN -DQ35_GATE -DQ35_POOL -DQ35_TILE -DQ35_EIGHT -DQ35_FINAL)
if [[ ${Q35_RECURRENT:-0} == 1 ]]; then flags+=(-DQ35_RECURRENT -fno-rtti); fi
lib="$DEPS/cli192"
test -f "$lib/obj/local/arm64-v8a/libexecutor.a" || bash "$R/environment/prepare.sh" qwen3.5-dense
# 只使用已提交且可从原版派生的 CLI 扩展，避免编入其他分支的改动。
python3 "$Q/cli192/tools/hook.py"
cmp build/mtk_llm.cpp "$Q/cli192/jni/prebuilt/src/mtk_llm.cpp"
cmp "$Q/cli192/graphs" "$PK/tuned19/graphs"
cmp "$Q/cli192/qwen35.yaml" "$PK/tuned19/qwen35.yaml"
cmp "$NP8/mt6897/lib/libneuron_adapter.8.so" "$PK/common/libneuron_adapter.8.so"
cmp "$lib/jni/prebuilt/src/executor/neuron_usdk_executor.cpp" "$Q/cli192/jni/prebuilt/src/executor/neuron_usdk_executor.cpp"
mkdir -p build stage
clang++-18 "${flags[@]}" -shared -pthread "$F/host.cpp" -o build/host.so
"$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang++" -shared "${flags[@]}" -DQ35_SHARED -fvisibility=hidden -Wl,-soname,libmtk_llm.so -Wl,--no-undefined -ffp-contract=fast -march=armv8.2-a+fp16 -DUSE_USDK_BACKEND -DDISABLE_LLM_LEFT_PADDING -DNUM_THREAD_WORKERS=16 -DDIRECT_IO_SHARED_WEIGHTS -I"$lib/jni/prebuilt/src" -I"$F" "$Q/cli192/jni/prebuilt/src/mtk_llm.cpp" -L"$lib/obj/local/arm64-v8a" -Wl,--start-group -lllm_runtime -lexecutor -lbackend -lllm_helper "$lib/jni/prebuilt/libmtk_cache_eviction.a" -Wl,--end-group -lcommon -llog -landroid -ldl -o build/libmtk_llm.so
cp build/libmtk_llm.so stage/libmtk_llm.so
cmp "$CLI/libs/arm64-v8a/main" "$PK/common/main"
for p in "$PK/common/"* "$PK/tuned19/"{graphs,qwen35.yaml,*.dla};do
    dst="stage/$(basename "$p")"
    if [[ ! -e "$dst" ]];then ln -s "$p" "$dst"; fi
done
if [[ "$kind" != text ]];then
    python3 "$S/manifest.py"
fi
file stage/libmtk_llm.so
sha256sum stage/main stage/libmtk_llm.so
