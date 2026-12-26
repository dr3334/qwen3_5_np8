#!/bin/bash
# 只重编带词表的最后一段。其余图从同一重校准实验复用。
set -euo pipefail
mkdir -p tuned19/{stage,logs,fixed,build}
cd tuned19
if [[ ! -e weights ]];then ln -s ../tuned/weights weights;fi
"$PY" -u -m mtk_llm_sdk.ptq qwen3_5 --fuse-runtime --calibrate-w4 --build --template compact --names l22x_1 l22x_128 > ../logs/build19_w4.log 2>&1
python3 - <<'PY'
from pathlib import Path
for line in Path('stage/graphs').read_text().splitlines():
    tag=line.split()[0]
    if tag.startswith('l22x'):continue
    for k in ['stage','fixed','logs']:
        for p in (Path('../tuned')/k).glob(tag+'.*'):
            d=Path(k)/p.name
            if not d.exists():d.symlink_to(p.resolve())
PY
Q35_FLAGS='-DQ35_CHAIN -DQ35_GATE -DQ35_POOL -DQ35_TILE -DQ35_SHARED -DQ35_EIGHT -DQ35_FINAL' bash "$J/src/build.sh" >logs/build.log 2>&1
