#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")"
base=../../../../ascendc/resident_bs1/verify
dg=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")/deep_gemm/include
cr=$ASCEND_HOME_PATH/$(uname -m)-linux
mkdir -p build
python3 extract.py "$base" build/routed.asc
for m in 6 8; do
    out=build/routed_$m
    bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only -std=c++20 -DDSV41_ROUTED_W4A8 \
        -DDG_DEVICE_CODE -DRESIDENT_VERIFY_M=$m -I"$dg" -I"$base" \
        -I"$cr"/{asc/include,asc/include/adv_api,tikcpp/tikcfw,tikcpp/tikcfw/impl,tikcpp/tikcfw/interface,include} \
        @"$base/flags.rsp" -c build/routed.asc -o "$out.rel"
    ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file "$out.rel" -o "$out.o"
    python3 ../../../../ascendc/audit_mix.py routed "$out.o"
done
