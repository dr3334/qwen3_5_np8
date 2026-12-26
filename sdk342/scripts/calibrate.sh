set -e
python -m mtk_llm_sdk.make_ptq_calibration_dataset converter "$PWD/lfm25_eval.json" wikitext -b 10 -o "$PWD/calib" --force_overwrite >calib.log 2>&1
