#!/bin/bash
# Ubuntu-22.04-D 离线准备。从原环境复制通用依赖，三件 MTK 包全部由已校验的 wheel 安装。
set -euo pipefail
R=$(dirname "$(dirname "$(realpath "$0")")")
E=/qwen3_5_np8/environment
old=${SDK342_813_VENV:?请指定原有的 8.13 环境}
dest=$E/sdk342-venv-8.16.0
mode=${1:-prepare}
case "$mode" in prepare|activate|rollback) ;; *) echo '用法 install-converter816.sh [prepare|activate|rollback]' >&2; exit 2;; esac
cd "$R"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
[[ $(python3 -c 'import sys; print(sys.version_info[:2])') == '(3, 10)' ]]
[[ -L $E/sdk342-venv ]]
case "$(realpath "$E/sdk342-venv")" in "$old"|"$dest") ;; *) echo '保留未识别的原入口' >&2; exit 1;; esac
[[ $("$old/bin/python" -c "from importlib.metadata import version; print(version('mtk_converter'))") == 8.13.0 ]]
if [[ ! -L "$E/sdk342-venv-8.13.0" ]]; then ln -sT "$old" "$E/sdk342-venv-8.13.0"; fi
[[ $(realpath "$E/sdk342-venv-8.13.0") == "$old" ]]
if [[ "$mode" != rollback ]]; then
    python3 - <<'PY'
import hashlib, io, tarfile, zipfile
from pathlib import Path
manifest = {n: h for h,n in (line.split() for line in Path('environment/models-wheels.sha256').read_text().splitlines())}
name, = [k for k in manifest if '/mtk_converter-8.16.0-cp310-' in k]
wheel = Path(name)
if not wheel.exists():
    archive = 'neuropilot-sdk-premium-8.0.11-build20260211'
    item = archive + '/offline_tool/mtk_converter-8.16.0_packages.zip'
    with tarfile.open('installers/'+archive+'.tar.gz', 'r|gz', bufsize=1024**2) as src:
        for entry in src:
            if entry.name == item and entry.isfile():
                data = src.extractfile(entry).read()
                break
        else:
            raise FileNotFoundError(item)
    if hashlib.sha256(data).hexdigest() != '2dec4734ef5f61bed7ddf87f1a3dd8ef232a4f88b23ff6ceb8e43c68356327dc':
        raise ValueError('NP8 内置 Converter ZIP 指纹错误')
    with zipfile.ZipFile(io.BytesIO(data)) as src:
        key, = [k for k in src.namelist() if Path(k).name == wheel.name]
        blob = src.read(key)
    if hashlib.sha256(blob).hexdigest() != manifest[name]:
        raise ValueError('8.16 wheel 指纹错误')
    with wheel.open('xb') as out:
        out.write(blob)
PY
    grep -E 'tools/wheels/(mtk_converter-8\.16\.0-cp310-|mtk_llm_sdk-3\.4\.2-cp310-|mtk_quantization-8\.2\.1-py3-)' environment/models-wheels.sha256 | sha256sum -c -
    if [[ ! -e $dest ]]; then
        python3 -m venv --without-pip "$dest"
        site=lib/python3.10/site-packages
        rsync -a --exclude='mtk_converter*' --exclude='mtk_llm_sdk*' --exclude='mtk_quantization*' --exclude='__pycache__' "$old/$site/" "$dest/$site/"
        # 复制依赖自带的命令行入口，重写解释器路径，避免 pip 或 torchrun 落回旧环境。
        for file in "$old"/bin/*; do
            case "${file##*/}" in mtk_*|activate*|Activate.ps1|python*) continue;; esac
            [[ -f $file && $(head -c2 "$file") == '#!' ]] || continue
            sed "1s|^#!$old/bin/|#!$dest/bin/|" "$file" > "$dest/bin/${file##*/}"
            chmod +x "$dest/bin/${file##*/}"
        done
        "$dest/bin/python" -m pip install --no-index --no-deps --no-compile tools/wheels/mtk_converter-8.16.0-cp310-*.whl \
            tools/wheels/mtk_llm_sdk-3.4.2-cp310-*.whl tools/wheels/mtk_quantization-8.2.1-py3-none-any.whl
    fi
    # SDK 声明桌面版 OpenCV。保留原无界面依赖，只允许这一项已知差异。
    if ! status=$("$dest/bin/python" -m pip check); then
        echo "$status" >&2
        [[ "$status" == 'mtk-llm-sdk 3.4.2 requires opencv-python, which is not installed.' ]]
        "$dest/bin/python" -c "import cv2, numpy as n; assert cv2.resize(n.ones((2,2),n.uint8),(3,3)).shape == (3,3); print('cv2 headless OK',cv2.__version__)"
    fi
    "$dest/bin/python" environment/check-converter.py
    if [[ "$mode" == prepare ]]; then echo '环境检查通过，本次未改入口'; exit 0; fi
else
    dest=$old
fi
# 仅替换本项目的软链接，两个独立环境都保留。
ln -sT "$dest" "$E/.sdk342-venv-$$"
mv -Tf "$E/.sdk342-venv-$$" "$E/sdk342-venv"
readlink -f "$E/sdk342-venv"
