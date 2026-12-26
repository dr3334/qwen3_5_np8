set -eu
mkdir -p "$V"/{common,evidence,scripts}
cp "$CLI"/libs/arm64-v8a/{main,*.so} "$V/common/"
cp "$CLI"/version.txt "$V/common/"
cp "$CLI"/jni/prebuilt/third_party/lib/{libre2,libsentencepiece,libhf-tokenizer}.so "$V/common/"
python "$CLI"/scripts/prepare_huggingface_tokenizer.py "$M"/tokenizer.json -o "$V/common"
cp "$W/work/refs.json" "$V/evidence/"
python - <<'PY'
from pathlib import Path
import json,os
v=Path(os.environ['V'])
refs=json.loads((v/'evidence/refs.json').read_text())
(v/'common/cases.txt').write_text('\n'.join(' '.join(map(str,b['ids'])) for b in refs.values())+'\n')
PY
head -1 "$V/common/cases.txt" > "$V/common/paris.txt"
for v in 7 8; do
  n=NP$v
  d="$V/NP$v"
  mkdir -p "$d"
  cp "${!n}/mt6897/lib/libneuron_adapter.$v.so" "$d/"
  cat >"$d/config.yaml" <<YAML
modelOptions:
  promptTokenBatchSize: 128
  genTokenBatchSize: 1
  cacheSize: 1024
  hiddenSize: 1024
  numHead: 16
  numLayer: 14
  headDim: 64
  maxTokenLength: 1024
  rotEmbBase: 1000000.0
  rotEmbNumInputs: 2
  modelInputType: INT16
  modelOutputType: INT16
  cacheType: INT16
  maskType: INT16
  rotEmbType: INT16
  splitMask: true
runtimeOptions:
  specialTokens:
    bosId: 1
    eosId: 7
    addBos: false
    stopToken: 7
  tokenizerPath:
    - ./merges.txt
    - ./vocab.txt
    - ./added_tokens.yaml
  tokenEmbPath: ./embedding_int16.bin
  dlaPromptPaths:
    - ./prefill.dla
  dlaGenPaths:
    - ./decode.dla
  npLibPath: ./libneuron_adapter.$v.so
YAML
done
