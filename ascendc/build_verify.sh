#!/usr/bin/env bash
# Run under a compile lease after sourcing CANN set_env.sh.
# BASE_INC=... DG_INC=... bash ascendc/build_verify.sh NEW_OUTPUT_DIR
# bash ascendc/build_verify.sh --audit LINKED_OBJECT
set -euo pipefail
export LC_ALL=C

ascendc=$(cd "$(dirname "$0")" && pwd)
audit() {
    python3 "$ascendc/audit_mix.py" resident_layers_16x_m6_head_bs4_kernel "$1"
}

if [[ $# == 2 && $1 == --audit ]]; then
    audit "$2"
    exit 0
fi
# The cold path fits the published thresholds on CANN 9.3. Keep the
# explicit 9.3 invocation compatible with the paired build procedure.
if [[ ${1:-} == --cann-9.3 ]]; then
    shift
fi
# A BS=2 experiment writes a single object into a fresh output directory.
buckets=(2 3 4)
if [[ ${1:-} == --bs2-only ]]; then
    buckets=(2)
    shift
fi
thresholds=(35 44 45)
if [[ $# != 1 || $1 == --audit ]]; then
    echo "usage: $0 [--cann-9.3] [--bs2-only] NEW_OUTPUT_DIR | --audit LINKED_OBJECT" >&2
    exit 2
fi

cann=${ASCEND_HOME_PATH:?Source CANN set_env.sh first}
: "${BASE_INC:?Set BASE_INC to the resident kernel headers}"
: "${DG_INC:?Set DG_INC to the directory containing deep_gemm/}"
for header in "$BASE_INC/w9_ca.hpp" "$DG_INC/deep_gemm/ascend.hpp"; do
    [[ -r $header ]] || { echo "missing header: $header" >&2; exit 1; }
done
out=$1
mkdir -- "$out"
includes=(
    -I"$ascendc" -I"$BASE_INC" -I"$DG_INC"
    -I"$cann/include/asc" -I"$cann/ascendc/include/basic_api"
    -I"$cann/compiler/tikcpp/tikcfw" -I"$cann/compiler/tikcpp/tikcfw/impl"
    -I"$cann/compiler/tikcpp/tikcfw/interface"
)
for bs in "${buckets[@]}"; do
    unroll=${thresholds[bs-2]}
    echo "BS=$bs unroll=$unroll"
    stem="$out/v_bs${bs}_4m"
    bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only -std=c++20 \
        -mllvm "-unroll-threshold=$unroll" -DDG_DEVICE_CODE -DDSV41_VERIFY_BATCH="$bs" \
        "${includes[@]}" -c "$ascendc/kernels/ep8_tp8_verify_bs4.asc" -o "$stem.raw.o"
    ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file "$stem.raw.o" -o "$stem.o"
    audit "$stem.o"
    sha256sum "$stem.o"
done
