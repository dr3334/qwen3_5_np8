set -e
cd np"$1"
python -u -m mtk_llm_sdk.shape_fixer quant 128t1024c 1t1024c --np_compat "$1" -o fixed --force_overwrite >shape.log 2>&1
