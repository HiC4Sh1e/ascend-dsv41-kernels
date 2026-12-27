#!/usr/bin/env bash
# Build the Draft v4 BS=4 M=20 overlay after sourcing CANN 9.3 set_env.sh.
set -euo pipefail
export LC_ALL=C

root=$(cd "$(dirname "$0")" && pwd)
audit() {
    python3 "$root/audit_mix.py" resident_draft_full_w8a8_bs4_kernel "$1"
}
if [[ $# == 2 && $1 == --audit ]]; then
    audit "$2"
    exit 0
fi
if [[ $# != 2 || $1 != --cann-9.3 ]]; then
    echo "usage: $0 --cann-9.3 NEW_OUTPUT_DIR | --audit LINKED_OBJECT" >&2
    exit 2
fi

cann=${ASCEND_HOME_PATH:?Source CANN 9.3 set_env.sh first}
: "${DG_INC:?Set DG_INC to the directory containing deep_gemm/}"
arch="$cann/$(uname -m)-linux"
[[ -d "$arch/asc/include" ]] || arch=$cann
includes=(
    -I"$root" -I"$DG_INC"
    -I"$arch/asc/include" -I"$arch/asc/include/adv_api"
    -I"$arch/tikcpp/tikcfw" -I"$arch/tikcpp/tikcfw/impl"
    -I"$arch/tikcpp/tikcfw/interface" -I"$arch/include"
)
mkdir -- "$2"
stem="$2/d_bs4_m20_1m"
"$cann/bin/bisheng" -O2 --npu-arch=dav-3510 --cce-aicore-only \
    --cce-disable-vf-stack-reserved-ubuf -std=c++20 -DDG_DEVICE_CODE \
    "${includes[@]}" -c "$root/kernels/d_both_bs4.asc" -o "$stem.raw.o"
ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file "$stem.raw.o" -o "$stem.o"
audit "$stem.o"
sha256sum "$stem.o"
