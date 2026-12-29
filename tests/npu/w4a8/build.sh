#!/usr/bin/env bash
# Run from this directory under a compile lease on dav-3510.
set -euo pipefail
base=../../../ascendc/resident_bs1/verify
dg=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")/deep_gemm/include
mkdir -p build
flags=(-O2 --npu-arch=dav-3510 --cce-aicore-only -std=c++20)
for m in 6 8; do
    for stage in up down gate; do
        down=0 gate=0
        if [[ $stage == down ]]; then down=1; fi
        if [[ $stage == gate ]]; then gate=1; fi
        name=build/m${m}_$stage
        bisheng "${flags[@]}" -DDG_DEVICE_CODE -I"$dg" -I"$base" @"$base/flags.rsp" \
            -DGATE="$gate" -DROWS="$m" -DDOWN="$down" -c stream.asc -o "$name.rel"
        ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file "$name.rel" -o "$name.o"
        python3 ../../../ascendc/audit_mix.py stream "$name.o"
    done
done
