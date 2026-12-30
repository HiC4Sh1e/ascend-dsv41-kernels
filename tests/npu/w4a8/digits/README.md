# Resident W4A8 routed layer

From this directory, build and run in a dav-3510 environment with CANN, deep_gemm and torch_npu.

```sh
bash build.sh
python3 -B verify.py --device 0 --bench
python3 -B verify.py --all --layers 40
```

The standalone kernel extracts production X encoding, top-6 compaction, W13,
weighted SwiGLU, W2 and BF16 stores. The one-layer case uses 23 unique
experts. The 40-layer sweep tests independently seeded synthetic inputs,
covering all eight logical shard ranks at U = 6, 7, 8, 23 and 6M. Each device
runs the same shard for byte comparison. Logs are in `build/rank*.log`.
The reference sums BF16 CANN quant matmul projections in FP32. Tests require
minimum per-row cosine ≥ 0.9999, identical repeated output and matching bytes
across devices. The optional timing uses the median of nine 50-launch batches.

This scope excludes gate selection, shared experts, TP reductions, attention
and end-to-end model latency.
