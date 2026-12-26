#!/bin/bash
# 在独立 WSL 目录按模型装配 SDK 3.4.2 和 CLI 1.9.2。原发行目录和已有部署只读。
set -euo pipefail
model=${1:?选择 lfm2.5 或 qwen3.5-dense}
case "$model" in lfm2.5|qwen3.5-dense) ;; *) echo "不支持 $model" >&2;exit 2;; esac
R=$(dirname "$(dirname "$(realpath "$0")")")
U=/qwen3_5_np8
src="$R/branches/$model"
ws="$U/work/deps/$model"
cli="$R/tools/llm_cmdline_tool-1.9.2"
ndk="$U/tools/android-ndk-r28b"
np="$U/tools/np8/neuron_sdk"
py="$U/environment/sdk342-venv/bin/python"
test "$(cat "$cli/version.txt")" = 1.9.2
"$py" "$R/environment/check-converter.py"
grep -q '28.1.13356709' "$ndk/source.properties"
LD_LIBRARY_PATH="$np/host/lib" "$np/host/bin/ncc-tflite" --version 2>&1 | grep -F '8.2.31'
for f in mtk_llm.cpp executor/neuron_usdk_executor.cpp;do
    cmp "$R/cli192/jni/prebuilt/src/$f" "$cli/jni/prebuilt/src/$f"
done
mkdir -p "$ws"/{cli192/jni,logs}
python3 "$R/environment/overlay.py" "$R" "$ws" "$src"
cd "$ws"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ws/release-overlay" "$py" - "$model" "$R" <<'PY'
import sys, json, pathlib
from mtk_llm_sdk import __version__
from mtk_llm_sdk.utils.utils import get_normalized_config, resolve_llm_class, resolve_tail_class
from mtk_llm_sdk.utils.const import SUPPORTED_LLMS
name='qwen3_5' if sys.argv[1]=='qwen3.5-dense' else 'lfm2.5'
model='Qwen3.5-0.8B' if name=='qwen3_5' else 'LFM2.5-230M'
cfg=json.loads((pathlib.Path(sys.argv[2])/'models'/model/'config.json').read_text())
if name=='lfm2.5':
    # HF model_type 为 lfm2，SDK 3.4.2 按 lfm2.5 解析。复用已审计的适配配置。
    adapted=json.loads((pathlib.Path(sys.argv[2])/'branches/lfm2.5/sdk342/scripts/lfm25_eval.json').read_text())
    for k in ('hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads','conv_L_cache','layer_types','vocab_size'):
        assert adapted[k]==cfg[k],k
    adapted['weight_dir']=str(pathlib.Path(sys.argv[2])/'models'/model)
    cfg=adapted
    pathlib.Path('lfm25_eval.json').write_text(json.dumps(cfg,indent=2))
assert __version__=='3.4.2' and name in SUPPORTED_LLMS
assert ('lfm2.5' in SUPPORTED_LLMS)==(name=='lfm2.5')
assert ('qwen3_5' in SUPPORTED_LLMS)==(name=='qwen3_5')
c=get_normalized_config(cfg,'llm',verbose=False)
chunk=resolve_llm_class(c)
tail=resolve_tail_class(None,c)[1]
assert c.model_type==name and chunk is not None and tail is not None
print(__version__,model,type(c).__name__,chunk.__name__,tail.__name__)
PY
# 用各自分支的 DMA executor 构建静态库。Qwen 随后单独编译其 mtk_llm.cpp。
cd "$ws/cli192"
cp -r "$cli/jni/prebuilt" jni/
cp "$src/cli192/jni/prebuilt/src/executor/neuron_usdk_executor.cpp" jni/prebuilt/src/executor/
"$ndk/ndk-build" -B -j4 NDK_PROJECT_PATH=. APP_BUILD_SCRIPT=jni/prebuilt/src/Android.mk \
    NDK_APPLICATION_MK=jni/prebuilt/src/Application.mk \
    EXTRA_GLOBAL_CPPFLAGS='-DUSE_USDK_BACKEND -DDISABLE_LLM_LEFT_PADDING' > "$ws/logs/build.log" 2>&1 || { tail -40 "$ws/logs/build.log"; exit 1; }
sha256sum "$cli/libs/arm64-v8a/main" jni/prebuilt/src/executor/neuron_usdk_executor.cpp \
    obj/local/arm64-v8a/{libbackend,libexecutor,libllm_runtime,libllm_helper}.a libs/arm64-v8a/libmtk_llm.so > "$ws/logs/usdk.sha256"
printf '%s CLI 1.9.2 uSDK OK %s\n' "$model" "$ws"
