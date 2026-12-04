#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
compiler=/usr/local/corex/bin/clang++
for source in native_expert stream_lane; do
    output=libstream_lane.so
    if [[ $source == native_expert ]]; then output=libmr100.so; fi
    "$compiler" -x ivcore --cuda-path=/usr/local/corex -O3 -std=c++17 -shared -fPIC "$source.cu" -L/usr/local/corex/lib64 -lcudart -o "$output"
done
