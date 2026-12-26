#!/bin/bash
# 独立输出 LFM2.5-230M 的 NP8 包。沿用已验收的两个 DLA，运行库按当前分支源码重新链接。
set -euo pipefail
R=/mnt/d/qwen3_5_np8
U=/qwen3_5_np8
F=$R/branches/lfm2.5
ws=$U/work/deps/lfm2.5
cli=$R/tools/llm_cmdline_tool-1.9.2
src=$R/outputs/Converter816/lfm2.5/device
out=$(mktemp -d "$R/outputs/Converter816/lfm2.5/repack-XXXXXXXX")
echo "独立复核包 $out"
python3 "$R/environment/release816.py" lfm2.5
test -f "$ws/release-overlay/mtk_llm_sdk/__init__.py" && test -f "$ws/cli192/libs/arm64-v8a/libmtk_llm.so" || bash "$R/environment/prepare.sh" lfm2.5
cmp "$src/main" "$cli/libs/arm64-v8a/main"
cmp "$F/cli192/config.yaml" "$src/config.yaml"
cmp "$F/cli192/jni/prebuilt/src/executor/neuron_usdk_executor.cpp" "$ws/cli192/jni/prebuilt/src/executor/neuron_usdk_executor.cpp"
cmp "$src/libneuron_adapter.8.so" "$U/tools/np8/neuron_sdk/mt6897/lib/libneuron_adapter.8.so"
mkdir -p "$out"/{device,logs}
cd "$ws"
export PYTHONPATH=$ws/release-overlay OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export M=$R/models/LFM2.5-230M
"$U/environment/sdk342-venv/bin/python" "$F/sdk342/scripts/check.py" > "$out/logs/conv.log" 2>&1
cp "$ws/logs/"{build.log,usdk.sha256} "$out/logs/"
cp "$ws/lfm25_eval.json" "$out/logs/"
cd "$out/device"
while read -r hash name; do
    f=$src/$name
    test "$(sha256sum "$f" |cut -d' ' -f1)" = "$hash"
    if [[ "$name" == libmtk_llm.so ]];then f=$ws/cli192/libs/arm64-v8a/$name;fi
    cp "$f" .
done < "$src/SHA256SUMS.txt"
test "$(cat version.txt)" = 1.9.2
test "$(wc -l < cases.txt)" = 5
find . -maxdepth 1 -type f ! -name SHA256SUMS.txt -printf '%f\n' |LC_ALL=C sort |xargs sha256sum > SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt > "$out/logs/verify.log"
cmp SHA256SUMS.txt "$src/SHA256SUMS.txt"
sha256sum libmtk_llm.so "$src/libmtk_llm.so" main
cat "$out/logs/conv.log" |tail -8
