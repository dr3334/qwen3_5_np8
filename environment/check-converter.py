"""校验实际加载的转换器，防止 PYTHONPATH 或旧 overlay 覆盖目标版本。"""
from importlib.metadata import version
from pathlib import Path
import sys

import mtk_converter
import numpy

expected = {'mtk_llm_sdk': '3.4.2', 'mtk_converter': '8.16.0', 'mtk_quantization': '8.2.1'}
for package, pin in expected.items():
    if version(package) != pin:
        raise SystemExit(f'{package} 需要 {pin}，当前为 {version(package)}')
module = Path(mtk_converter.__file__).resolve()
if mtk_converter.__version__ != expected['mtk_converter'] or not module.is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit(f'转换器被外部路径覆盖 {module}')
if int(numpy.__version__.split('.')[0]) >= 2:
    raise SystemExit('Converter 8.16.0 要求 NumPy < 2')
print(f'[PASS] SDK 3.4.2 / Converter {mtk_converter.__version__} / NumPy {numpy.__version__} / {module}')
