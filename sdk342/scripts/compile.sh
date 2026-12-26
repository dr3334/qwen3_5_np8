#!/bin/bash
set -eu
v=$1
n=NP$v
sdk=${!n}
cd np$v
export LD_LIBRARY_PATH="$sdk/host/lib:${LD_LIBRARY_PATH:-}"
ncc=$sdk/host/bin/ncc-tflite
"$ncc" --version >ncc.version 2>&1
for graph in decode prefill; do
  t=1
  if [[ "$graph" == prefill ]]; then t=128; fi
  input=$(find "fixed/llm/llm_${t}t1024c" -name '*.tflite' |head -1)
  test -f "$input"
  "$ncc" --show-io-info "$input" >"$graph.io" 2>&1
  "$ncc" --arch=mdla5.0 --opt=3 --opt-footprint --opt-aggressive --stable-linearize --gno=LTS --gno-exp --gno-non-4d-tiling --fc-to-conv --split-16a4w-conv-oc --mdla-int16-lut --l1-size-kb=3072 --num-mdla=2 --suppress-input --suppress-output --show-memory-summary --show-exec-plan --disallow-bridge -d "$graph.dla" "$input" >"$graph.compile" 2>&1
  test -s "$graph.dla"
done
