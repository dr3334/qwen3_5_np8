#!/bin/bash
# 使用固定十批校准数据，独立运行 SDK 3.4.2 转换、定形和 NP8 编译。
set -euo pipefail
source "$(dirname "$(realpath "$0")")/env.sh"
python "$R/environment/check-converter.py"
python3 "$F/sdk342/scripts/patch.py"
mkdir np8 || { echo '请通过 LFM_PTQ_WORK 指定新的工作目录'; exit 1; }
echo "LFM2.5 W4A16 $Z/np8"
python3 - <<'PY'
import os,json
from pathlib import Path
cfg=json.loads((Path(os.environ['F'])/'sdk342/scripts/lfm25_eval.json').read_text())
cfg['weight_dir']=os.environ['M']
original=json.loads((Path(cfg['weight_dir'])/'config.json').read_text())
for key in ('hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads','conv_L_cache','layer_types','vocab_size'):
    if cfg[key]!=original[key]:
        raise ValueError('模型结构不匹配 '+key)
Path('lfm25_eval.json').write_text(json.dumps(cfg,indent=2))
PY
# 3.4.2 还会直接扫描配置所在目录。工作区只链接实际权重、FP16 词嵌入和分词器。
for file in model.safetensors embedding_fp16.bin tokenizer.json tokenizer_config.json; do
    ln -sT "$M/$file" "$Z/$file"
done
cal=$U/artifacts/lfm2.5/calib
[[ $(find "$cal/llm" -name 'batch-*.npz' | wc -l) == 150 ]]
# 3.4.2 的通用转换器版本检查要求更高版本。项目预检固定 8.16.0，定形再次检查 LFM2.5 与 NP8。
python -u -m mtk_llm_sdk.ptq converter "$Z/lfm25_eval.json" -d "$cal" -p "$F/sdk342/scripts/w4a16.json" \
    -o np8/quant --skip_check --np_compat 8 >np8/ptq.log 2>&1 || { tail -20 np8/ptq.log; exit 1; }
test "$(find np8/quant/llm -name '*.tflite' | wc -l)" = 15
bash "$F/sdk342/scripts/shape.sh" 8
bash "$F/sdk342/scripts/compile.sh" 8
cd np8
sha256sum quant/llm/*.tflite fixed/llm/*/*.tflite *.dla >sha256.txt
tail -4 sha256.txt
