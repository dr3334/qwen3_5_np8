#!/bin/bash
# 生产编译入口使用管理根的独立环境和模型分支，保留早期实验为只读来源。
export U=/qwen3_5_np8 R=/mnt/d/qwen3_5_np8
export F=$R/branches/lfm2.5 M=$R/models/LFM2.5-230M
export CLI=$R/tools/llm_cmdline_tool-1.9.2 NP8=$U/tools/np8/neuron_sdk A=$R/tools/platform-tools/adb.exe
export Z=${LFM_PTQ_WORK:-$U/work/lfm25-ptq-8.16.0}
export V=$R/artifacts/lfm2.5
source "$U/environment/sdk342-venv/bin/activate"
export PYTHONPATH=$Z/release-overlay S=$Z/release-overlay/mtk_llm_sdk
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 MTKCVTR_DISABLE_DELEGATOR=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
mkdir -p "$Z"
cd "$Z" || return 1
