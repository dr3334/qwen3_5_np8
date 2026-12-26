#!/bin/bash
# 在独立目录中构建 CLI 和 1t 递归增量。保留原来 19 个 128t 文件。
set -euo pipefail
here=$(dirname "$(realpath "$0")")
kernel=${1:-tile}
calls=${2:-1}
case "$kernel" in tile|tile_history|paired|bmm) ;; *) echo '不支持该外积实现' >&2; exit 2;; esac
case "$calls" in
  1|2|3|6) groups=$calls; count=$((18/calls));;
  18) groups=1; count=1;;
  *) echo '选择 1、2、3、6 或 18 次 Decode' >&2; exit 2;;
esac
if [[ "$kernel" == tile_history && "$calls" != 1 ]];then echo '历史移位只支持单图' >&2;exit 2;fi
export Q35_WORK=${Q35_DELTA_WORK:-/qwen3_5_np8/work/q35-p0p4}/outer_$kernel
source "$here/env.sh"
# graph 和运行库分别出到 fixed/stage 与 rt/build，避免覆盖只读基线链接。
Q35_RECURRENT=1 Q35_WORK="$W/rt" bash "$S/build.sh" text >logs/rt_build.log 2>&1 || { tail -30 logs/rt_build.log;exit 1; }
mkdir -p release-overlay
cp -r rt/release-overlay/mtk_llm_sdk release-overlay/
runlog="logs/d${calls}_compile.log"
"$PY" -u -m mtk_llm_sdk.ptq qwen3_5 --fuse-runtime --recurrent --kernel "$kernel" \
    --count "$count" --groups "$groups" --probe >"$runlog" 2>&1 || { tail -30 "$runlog"; exit 1; }
grep -E 'MDLA_5_0 l|RAM-Peak' "$runlog"
python3 "$S/recurrent_package.py" --kernel "$kernel" "$calls"
sha256sum rt/build/libmtk_llm.so stage/l*r*_1.dla
