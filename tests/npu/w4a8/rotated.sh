#!/usr/bin/env bash
set -eu
base=../../../ascendc/resident_bs1/verify
dg=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")/deep_gemm/include
mkdir -p build
bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only -std=c++20 -DDG_DEVICE_CODE -DDSV41_ROUTED_W4A8 \
    -I"$dg" -I"$base" @"$base/flags.rsp" -c rotated.asc -o build/rotated.rel
ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file build/rotated.rel -o build/rotated.o
python3 ../../../ascendc/audit_mix.py rotated build/rotated.o
