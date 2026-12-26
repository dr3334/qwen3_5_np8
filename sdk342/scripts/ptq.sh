#!/bin/bash
# 原始权重全投影 PTQ，按每批 24 组转换。输出单层图，不覆盖已验收的合图包。
set -euo pipefail
source "$(dirname "$(realpath "$0")")/env.sh"
case "${1:-}" in on|off) ;; *) echo '用法 ptq.sh on|off' >&2; exit 2;; esac
work=$Z/$1
mkdir -p "$work"/{stage,logs,fixed}
cd "$work"
"$PY" "$R/environment/check-converter.py"
python3 "$R/environment/overlay.py" "$R" "$Z" "$Q"
calibration=$U/artifacts/qwen3.5-dense/cal
if [[ $1 == off ]]; then calibration=$U/artifacts/qwen3.5-dense/off/cal; fi
if [[ ! -e cal ]]; then ln -sT "$calibration" cal; fi
test -f cal/head.npy
export PYTHONFAULTHANDLER=1 MTKCVTR_DISABLE_DELEGATOR=1
n=$("$PY" - "$1" <<'PY'
import os,sys
from mtk_llm_sdk.models.llm.modeling_qwen35 import Dense35
model = Dense35(os.environ['M'], sys.argv[1]=='on')
print((len(list(model.projections()))+23)//24)
PY
)
for ((i=0;i<n;i++));do
    echo "batch $i / $n"
    "$PY" -um mtk_llm_sdk.ptq qwen3_5 --vision "$1" --batch "$i" --resume >"logs/ptq-$i.log" 2>&1 || { tail -20 "logs/ptq-$i.log";exit 1; }
    tail -1 "logs/ptq-$i.log" | cut -c1-135
done
