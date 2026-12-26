#!/bin/bash
# Ubuntu-22.04-D。SDK / uSDK 依赖由 main 分支的 environment/prepare.sh 分模型准备。
export U=/qwen3_5_np8 R=/mnt/d/qwen3_5_np8
export Q=$R/branches/qwen3.5-dense E=$R/outputs/Vision192
export S=$Q/vision/src F=$Q/cli192/runtime
export VISION_PRECISION=${VISION_PRECISION:-w4}
case "$VISION_PRECISION" in w4|w8|mix|cal4) ;; *) echo 'VISION_PRECISION 仅支持 w4、w8、mix 或 cal4' >&2; return 2;; esac
export B=$U/artifacts/vision-inputs W=${Q35_WORK:-$U/work/q35-device-$VISION_PRECISION}
export Z=$B/w4 PREV=$B/attn192
export Q35_CAL4=$U/work/vision-check/cal4/out
export DEPS=$U/work/deps/qwen3.5-dense
export PY=$U/environment/sdk342-venv/bin/python
export M=$R/models/Qwen3.5-0.8B CLI=$R/tools/llm_cmdline_tool-1.9.2
export PK=$R/artifacts/tuned19
export NP8=$U/tools/np8/neuron_sdk ADB=$R/tools/platform-tools/adb.exe
export NDK=$U/tools/android-ndk-r28b
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$W/release-overlay
mkdir -p "$W"/{build,logs,stage,fixed} "$E"/{logs,results,images}
cd "$W" || return 1
