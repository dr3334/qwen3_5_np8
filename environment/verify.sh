#!/bin/bash
# L1 和 L3 均在独立目录执行，历史实验和真机保持只读。
set -euo pipefail
model=$1
level=$2
R=$(dirname "$(dirname "$(realpath "$0")")")
U=/qwen3_5_np8
export U R
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PY=$U/environment/sdk342-venv/bin/python
case "$model" in
    qwen3.5-dense) M=$R/models/Qwen3.5-0.8B ;;
    lfm2.5) M=$R/models/LFM2.5-230M ;;
    *) echo "未知模型 $model" >&2; exit 2;;
esac
export M
base=$R/branches/$model
if [[ -z ${NP8_JOB_WORK:-} ]]; then
    exec python3 "$R/environment/accept.py" "$model" --level "$level"
fi
work="$NP8_JOB_WORK/$level"
mkdir "$work"
echo "独立日志 $work"
cd "$work"
mkdir -p logs stage
if [[ $level == L1 ]]; then
    "$PY" "$R/environment/check-converter.py"
    python3 "$R/environment/overlay.py" "$R" "$work" "$base"
    export PYTHONPATH=$work/release-overlay
    if [[ $model == lfm2.5 ]]; then
        "$PY" "$base/sdk342/scripts/check.py" >logs/conv.log
        [[ $(grep -cE '^[0-9]+ ' logs/conv.log) == 8 ]]
        echo '[PASS] LFM2.5 8 层 ShortConv，128t 和后续十步'
        exit 0
    fi
fi
if [[ $level == L3 ]]; then
    python3 "$R/environment/replay816.py" "$model"
fi
if [[ $model == qwen3.5-dense ]]; then
    export Q35_WORK=$work Q35_RECURRENT=1
    source "$base/vision/src/env.sh"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
    export Q35_BENCH_OUT=$R/outputs/PrefillRecheck192
    export Q35_DELTA_OUT=$Q35_BENCH_OUT/artifacts/recurrent
    export Q35_BLOCK_OUT=$Q35_BENCH_OUT/artifacts/prefill
    if [[ $level == L1 ]]; then
        ln -s "$PK/common/params" "$PK/common/text.f32" "$PK/common/emb.bf16" \
            "$Q35_DELTA_OUT/tile/d1/graphs" "$E/device/vision1-cal4/vision.graphs" stage/
        bash "$S/unit.sh" >logs/unit.log || { tail -20 logs/unit.log; exit 1; }
        g++ -std=c++17 -O2 -I"$F" "$Q/cli192/tools/power_window_test.cpp" -o build/power
        build/power >logs/power.log 2>&1
        python3 "$S/check_cli.py" >logs/cli.log
        python3 "$S/test_boundary.py"
        "$PY" "$base/sdk342/scripts/check_specialize.py"
        "$PY" "$S/check_math.py" >logs/math.log
        tail -1 logs/math.log
        echo '[PASS] C++ 缓存、线程、视觉、递归、PowerHAL 窗口和 CLI 解析'
        exit 0
    fi
    if [[ $level == L3 ]]; then
        python3 "$S/report_delta.py" --out "$work/delta" >logs/delta.log
        python3 "$S/check_prefill.py" "$Q35_BENCH_OUT" "$Q35_BENCH_OUT/index.json" \
            --out "$work/recheck" >logs/prefill.log
        for f in summary.csv summary.json verification.json; do
            cmp "$work/recheck/$f" "$Q/vision/evidence/prefill_recheck/$f"
        done
        cmp "$work/delta/power_delta.json" "$Q/vision/evidence/power_delta/power_delta.json"
        head -1 logs/delta.log
        head -1 logs/prefill.log
        echo '[PASS] 离线复算，缓存边界 40 对，固定历史 185 个位置，非新上板'
        exit 0
    fi
fi
if [[ $level == L3 && $model == lfm2.5 ]]; then
    python3 "$R/environment/inspect_np8.py" replay-lfm
    exit 0
fi
echo '仅接受 L1 或 L3' >&2
exit 2
