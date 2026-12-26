set -eu
for v in 7 8;do
  dir=/data/local/tmp/lfm25_sdk342_np${v}_usdk192
  (cd "$V/common"; sha256sum *; cd "$V/NP$v"; sha256sum *.dla *.bin *.so config.yaml) > "$V/evidence/local$v.sha256"
  "$A" -s "${ANDROID_SERIAL:?请先设置 ANDROID_SERIAL}" shell "cd $dir && sha256sum *" | tr -d '\r' > "$V/evidence/device$v.sha256"
  diff <(sort "$V/evidence/local$v.sha256") <(sort "$V/evidence/device$v.sha256")
  echo "NP$v PASS"
done
