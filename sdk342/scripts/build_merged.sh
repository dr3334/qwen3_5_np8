#!/bin/bash
# 用已验收的 tuned19 和 cal4 参数重建 1+1 合图。输出留在新目录，不替换发布包。
set -euo pipefail
export Q35_WORK=${Q35_WORK:-$(mktemp -d /qwen3_5_np8/work/qwen35-merged-816-XXXXXXXX)}
source "$(dirname "$(realpath "$0")")/../../vision/src/env.sh"
export MTKCVTR_DISABLE_DELEGATOR=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
echo "独立输出 $W"
case "${1:-off}" in on|off) ;; *) echo '用法 build_merged.sh on|off'; exit 2;; esac
test ! -e fixed/l0p18_128.tflite && test ! -e fixed/l0r18_1.tflite || { echo '请使用新 Q35_WORK'; exit 1; }
"$PY" "$R/environment/check-converter.py"
python3 "$R/environment/overlay.py" "$R" "$W" "$Q"
# 13 GiB WSL 环境中顺序执行两次 NCC，避免与其他整模 PTQ 并行。
"$PY" -um mtk_llm_sdk.ptq qwen3_5 --fuse-runtime --recurrent --kernel tile --count 18 --groups 1 --probe >logs/decode.log 2>&1
"$PY" -um mtk_llm_sdk.q35_prefill --full >logs/prefill.log 2>&1
if [[ ${1:-off} == on ]]; then
    "$PY" -um mtk_llm_sdk.ptq qwen3_5 --vision-encoder --precision cal4 --ends >logs/cal4.log 2>&1
    "$PY" -um mtk_llm_sdk.ptq qwen3_5 --vision-encoder --precision cal4 --join 14 >logs/join.log 2>&1
fi
sha256sum stage/*.dla >logs/sha256.txt
