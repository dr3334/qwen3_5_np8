set -eu
NDK=/qwen3_5_np8/tools/android-ndk-r28b
mkdir -p cli192/jni
cd cli192
cp -r "$CLI"/jni/prebuilt jni/
p=jni/prebuilt/src/executor/neuron_usdk_executor.cpp
sed -i 's/std::make_unique<AhwBufferAllocator>()/std::make_unique<DmaBufferAllocator>()/' "$p"
diff -u "$CLI/$p" "$p" > "$V/scripts/usdk-dma.patch" || test $? = 1
"$NDK/ndk-build" -B -j8 NDK_PROJECT_PATH=. APP_BUILD_SCRIPT=jni/prebuilt/src/Android.mk NDK_APPLICATION_MK=jni/prebuilt/src/Application.mk EXTRA_GLOBAL_CPPFLAGS='-DUSE_USDK_BACKEND -DDISABLE_LLM_LEFT_PADDING' >../build_usdk.log 2>&1
cp libs/arm64-v8a/libmtk_llm.so "$V/common/"
