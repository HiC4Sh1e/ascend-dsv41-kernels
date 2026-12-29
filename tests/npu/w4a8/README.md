# W4A8 single-expert check

Use an isolated dav-3510 checkout with the CANN environment and deep_gemm headers available.
Run from this directory under the corresponding host compile and NPU leases.

```sh
bash build.sh
python3 -B chain.py /path/to/DeepSeek-V4.1-Flash-1214 --device 0
```

Each process uses one device and two experts (device index and index + 8) from layer 0.
Inputs are seeded random BF16. The reference runs two CANN FP8 × FP4 projections
separated by clipped SwiGLU and dynamic MX quantization. The gate kernel uses unit
routing weights. Timing includes the two queued launches, starting after the input
quantization and packing. It excludes routing, shared experts, TP and collectives.
The FP32 result is converted to BF16 for comparison. This is a full expert layout,
incompatible with TP8 packed planes.

For the mixed-instruction probe, compile probe.asc with
`bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only -std=c++20 -c` and repeat with
`-DCHECK_ASC`. Both fail on P036. Replacing the B element with fp8_e4m3fn_t
gives a positive control with MMAD_MX.e4m3e4m3.

## TP8 Resident and prefill

From the repository root run `make -C ascendc -j8 install build/resident_verify_w4a4_m6.o`.
The library embeds separate M6 Resident ELFs and the grouped W4A8 prefill ELF.
The original entry continues to load W4A4. W4A8 consumes the same five physical
tiles, with no scale bias or second weight copy. The central tile is owned by
one side of each pair, alternating by active slot for decode and by expert
number for prefill. Only the selected four or five tiles enter the matmuls.

From this directory run `bash rotated.sh` and then on each device 0 through 7
run the commands below with the built package on the Python path.

```sh
python3 -B rotated.py /path/to/DeepSeek-V4.1-Flash-1214 0
python3 -B prefill.py /path/to/DeepSeek-V4.1-Flash-1214 0
```

The first checks the M6 isolated routed path for both widths, with a zero
route and non-unit probabilities. The second checks grouped prefill on two
real expert shards per device at 1, 6, 16 and 33 rows. The reference is
BF16 CANN quant matmul, clipped weighted SwiGLU, dynamic MXFP8, and a second
BF16 CANN quant matmul. Neither check includes the TP all-reduce or model.
