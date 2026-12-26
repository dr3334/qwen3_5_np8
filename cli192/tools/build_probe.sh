#!/bin/bash
# 单层算子消融，正式端到端请使用 main 或 main_power。
set -euo pipefail
repo=$(cd "$(dirname "$(realpath "$0")")/../.." && pwd)
export Q35_WORK=${Q35_WORK:-/qwen3_5_np8/work/q35-p0p4}
source "$repo/vision/src/env.sh"
test "$(cat "$CLI/version.txt")" = 1.9.2
P="$R/outputs/PowerDelta192"
mkdir -p "$P/artifacts"
lib="$DEPS/cli192"
obj="$CLI/obj/local/arm64-v8a"
"$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang++" \
    -fPIE -pie -std=c++17 -O3 -ffp-contract=fast -march=armv8.2-a+fp16 -DUSE_USDK_BACKEND \
    -DDISABLE_LLM_LEFT_PADDING -DNUM_THREAD_WORKERS=16 -DDIRECT_IO_SHARED_WEIGHTS \
    -I"$lib/jni/prebuilt/src" -I"$CLI/jni" -I"$F" "$Q/cli192/tools/replay_delta.cpp" \
    -L"$lib/obj/local/arm64-v8a" -Wl,--start-group -lllm_runtime -lexecutor -lbackend -lllm_helper \
    "$lib/jni/prebuilt/libmtk_cache_eviction.a" "$obj/libutils.a" -Wl,--end-group \
    -lcommon -llog -landroid -ldl -Wl,--no-undefined -Wl,-s -o "$P/artifacts/replay_delta"
sha256sum "$P/artifacts/replay_delta"
