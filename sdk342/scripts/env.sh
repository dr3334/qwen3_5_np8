#!/bin/bash
# 只在管理目录的独立工作区内构建。参考实现使用独立的系统 Python。
export U=/qwen3_5_np8 R=/mnt/d/qwen3_5_np8
export Q=$R/branches/qwen3.5-dense M=$R/models/Qwen3.5-0.8B
export CLI=$R/tools/llm_cmdline_tool-1.9.2 NP8=$U/tools/np8/neuron_sdk
export PY=$U/environment/sdk342-venv/bin/python
export Z=${Q35_PTQ_WORK:-$U/work/qwen35-ptq-8.16.0}
export O=$Z
export S=$Z/release-overlay/mtk_llm_sdk PYTHONPATH=$Z/release-overlay
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
