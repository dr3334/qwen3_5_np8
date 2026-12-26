#!/bin/bash
set -eu
NDK=/qwen3_5_np8/tools/android-ndk-r28b
test "$(cat "$CLI/version.txt")" = '1.9.2'
mkdir -p stage build
lib="$Z/cli/obj/local/arm64-v8a"
cp "$CLI"/libs/arm64-v8a/{main,libcommon.so,libtokenizer.so,libyaml-cpp.so,libc++_shared.so} stage/
cp "$CLI"/jni/prebuilt/third_party/lib/{libre2,libhf-tokenizer,libsentencepiece}.so stage/
cp "$NP8/mt6897/lib/libneuron_adapter.8.so" stage/
python3 "$J/src/hook.py"
diff -u --label a/jni/prebuilt/src/mtk_llm.cpp --label b/jni/prebuilt/src/mtk_llm.cpp "$CLI/jni/prebuilt/src/mtk_llm.cpp" build/mtk_llm.cpp > "$J/src/cli192.patch" || test $? -eq 1
"$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang++" -shared ${Q35_FLAGS:-} -fPIC -fvisibility=hidden -Wl,-soname,libmtk_llm.so -Wl,--no-undefined -std=c++17 -O3 -ffp-contract=fast -march=armv8.2-a+fp16 -DUSE_USDK_BACKEND -DDISABLE_LLM_LEFT_PADDING -DNUM_THREAD_WORKERS=16 -DDIRECT_IO_SHARED_WEIGHTS -I"$Z/cli/jni/prebuilt/src" -I"$J/src" build/mtk_llm.cpp -L"$lib" -Wl,--start-group -lllm_runtime -lexecutor -lbackend -lllm_helper "$Z/cli/jni/prebuilt/libmtk_cache_eviction.a" -Wl,--end-group -lcommon -llog -landroid -ldl -o stage/libmtk_llm.so
cmp stage/main "$CLI/libs/arm64-v8a/main"
