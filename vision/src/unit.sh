#!/bin/bash
set -euo pipefail
source "$(dirname "$(realpath "$0")")/env.sh"
for input in params graphs text.f32 emb.bf16 vision.graphs; do
    [[ -s stage/$input ]] || { echo "缺少 $W/stage/$input，请检查 Q35_WORK 和已准备的 profile" >&2; exit 2; }
done
checks=(cache_test pool_test vision_test)
extra=()
if [[ ${Q35_RECURRENT:-0} == 1 ]];then
    checks+=(recurrent_test)
    extra+=(-DQ35_RECURRENT)
fi
for name in "${checks[@]}"; do
    # 系统只有 GCC sanitizer 运行库。Clang 支持此处的 _Float16，由 g++ 负责链接。
    clang++-18 -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined \
      -fno-sanitize=function "${extra[@]}" -DQ35_GATE -DQ35_TILE -pthread -c "$F/$name.cpp" -o "build/$name.o"
    g++ "build/$name.o" -pthread -fsanitize=address,undefined -no-pie -o "build/$name"
    (cd stage; UBSAN_OPTIONS=halt_on_error=1 "../build/$name" "$E/cases/dog.rgb") 2>&1 | tee "logs/$name.log"
done
