#!/bin/bash
# 使用统一目录的固定输入复现，不修改原始 SDK 与权重。
set -euo pipefail
source "$(dirname "$(realpath "$0")")/env.sh"
case "${1:-help}" in
  cal4)
    # 模型与原版 W4 固定输入均只读，拟合后的 51 个投影放在独立目录。
    export VISION_PRECISION=cal4
    source "$S/env.sh"
    base="$U/work/vision-check"
    wheel=("$base"/data/scikit_image-0.24.0-cp310-*.whl)
    test -f "${wheel[0]}" || { echo '先按 BOARD.md 准备校准图片 wheel'; exit 1; }
    mkdir -p "$base/cal4"
    bash "$S/build.sh" text > "$W/prepare_cal4.log" 2>&1
    python3 -u "$S/vision_calibration.py" --wheel "${wheel[0]}" --out "$base/cal4/cal" | tee "$base/cal4/sample.log"
    "$PY" -um mtk_llm_sdk.q35_vision_calibrate --cal "$base/cal4/cal" --out "$Q35_CAL4" | tee "$base/cal4/fit.log"
    bash "$S/build.sh" graph
    python3 "$S/package.py" | tee logs/package.log
    ;;
  float)
    mkdir -p "$W/float"
    cd "$W/float"
    export O=$PWD
    cp "$R/artifacts/qwen3.5-dense"/ref_{off,on}.json .
    for p in "$B"/off "$B"/ref_*;do
      if [[ ! -e "$(basename "$p")" ]];then ln -s "$p";fi
    done
    "$PY" -u -m mtk_llm_sdk.inference_float qwen3_5 2>&1 | tee float.log
    ;;
  build)
    bash "$S/build.sh" all
    python3 "$S/package.py" |tee logs/package.log
    ;;
  host)
    bash "$S/unit.sh"
    mkdir -p "$E/runs"
    python3 "$S/check_cli.py" |tee logs/check_cli.log
    "$PY" -u "$S/verify_encoder.py" >logs/encoder.log 2>&1
    for mode in off smoke teacher extended;do
      "$PY" -u "$S/host.py" --mode "$mode" >"logs/$mode.log" 2>&1
      tail -1 "logs/$mode.log"
    done
    ;;
  *) echo '可用参数为 cal4、build、float、host';exit 2;;
esac
