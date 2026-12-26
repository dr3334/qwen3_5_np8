"""从 UTF-8 工程与原始 SDK 3.4.2 wheel 创建隔离 overlay，供准备和离线测试共用。"""
from pathlib import Path
import sys,zipfile,shutil
root,ws,src=map(Path,sys.argv[1:])
wheel,=(root/'tools/wheels').glob('mtk_llm_sdk-3.4.2-cp310-*.whl')
overlay=ws/'release-overlay'
with zipfile.ZipFile(wheel) as z:
    for f in (root/'sdk342').rglob('*.py'):
        assert z.read(f.relative_to(root/'sdk342').as_posix())==f.read_bytes(),f
    for name in z.namelist():
        if name.startswith('mtk_llm_sdk/'):
            z.extract(name,overlay)
for f in (src/'sdk342/mtk_llm_sdk').rglob('*.py'):
    shutil.copyfile(f,overlay/f.relative_to(src/'sdk342'))
