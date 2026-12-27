# Pure AscendC A2 — speculative decoding

**R1 kernel gate passed.** 27 paired cases and 12 additional boundary cases matched bit for bit on the defined outputs. 27/27 paired medians met Δ ≤ 0 µs. No tolerance was applied to positive time deltas.

## Scope and integration

The reference is commit `91ca706616d5821f5e687f65ed3c41473d396600`. The seven selected modules previously defined 19 launchable kernels and 12 device helpers. They now contain zero Triton imports or JIT decorators. The six public spec-decode modules retain their Python signatures. The private sampling JIT helpers moved into device code. There is no compatibility shim for external imports of those private JIT objects.

| Original module | Local implementation |
| --- | --- |
| _internal/sampling | sampling_rng.hpp with step seeds, Murmur3, uniform conversion, stable log and Philox |
| rejection_sampler | rejection.asc and greedy.asc with prefix decisions and TP8 winner resolution |
| dspark_glue | expand.asc and collapse.asc with HC, mean, RoPE, padding and counts |
| draft_embed_hc | shared expand_hc lookup mode |
| step_staging | staging.asc with target and draft staging |
| verify | verify.asc with slot-aware publication and cache packing/unpacking |
| markov | markov.asc with standalone and fused SWA preparation |

The spec decode family provides 16 A2 entry points. Expansion shares one kernel across two source paths. Three collapse modes share another entry point. `build.py` emits the stream-last C wrappers and JSON signatures from the kernel declarations. Checked addresses use uint64_t and integer spans include the element width. All calls use `_internal.ascendc.program`. The unified root Makefile now includes these wrappers.

The combined binary used for the 26 unchanged cases had SHA-256 `cc037cb98e15832e855e3687bd99206f618aa0e7622a50490f81c85662e524ec`. The final combined binary with the SIMT target staging kernel had SHA-256 `930c1af835ec52a6bec328f23bed91a94925416df8f101f1fa42f52061467fea`. A final accuracy-only sweep against the latter rechecked all 27 cases and 12 edge cases. `PURE_ASCENDC_A2_PRECISION.json` records differing bytes by output in the final sweep.

The combined binary exported 172 launch functions and 172 ABI functions. Both dynamic symbol and dependency checks found no cannbot references. All 14 embedded device ELF images across the seven A2 objects passed `ZERO_RODATA_OK`. Host ABI strings are outside the device audit. Existing non-Triton DSL paths, including the 64-core fused HC tail and TP8 communication, were left in place. The comparison isolates local kernels using prepared peer tensors and a private window. It does not exercise a live eight-rank collective or the external vLLM-Ascend PR.

## Measurement

The test ran in `rsi_dsv41_pod66` on .66 with CANN 9.3.0.P253, dav-3510, PyTorch 2.13.0 and Triton 3.6.0. The eight-device idle check preceded each hardware job. Only device 0 ran these local kernels. The lease was released after the test.

Both packages run in one Python process with seed 910706. The benchmark compares the first call on matching inputs, then warms each path five times. Each ACLGraph captures 20 invocations and warms up four replays. NPU events bracket one replay per measurement. Sixteen AB/BA rounds give 32 pairs per case. Target staging uses 64 rounds (128 pairs) after the fixed-length loop experiment. The last column is the median of paired AOT minus Triton times, which can differ from the difference between column medians. The gate compares the unrounded values.

| Case | Differing bytes | Triton µs | AOT µs | Paired Δ µs |
| --- | ---: | ---: | ---: | ---: |
| draft | 0 | 4.151575 | 3.653750 | -0.497850 |
| pack | 0 | 3.837275 | 2.149025 | -1.690000 |
| unpack | 0 | 2.851000 | 2.442500 | -0.410575 |
| publish | 0 | 6.750225 | 6.542550 | -0.198800 |
| prepare | 0 | 3.773600 | 3.558050 | -0.212600 |
| swa | 0 | 2.659800 | 2.315050 | -0.346350 |
| swa_prep | 0 | 4.387925 | 4.378975 | -0.017450 |
| winners | 0 | 5.217000 | 3.419525 | -1.801025 |
| greedy | 0 | 10.983350 | 10.532900 | -0.447600 |
| rows | 0 | 2.613475 | 2.444025 | -0.171150 |
| finish | 0 | 2.071925 | 2.072200 | -0.000875 |
| ratio | 0 | 3.500300 | 3.388550 | -0.118875 |
| synthetic | 0 | 4.373850 | 4.092925 | -0.274075 |
| dense | 0 | 6.378750 | 5.456700 | -0.928475 |
| entropy | 0 | 8.678175 | 5.966600 | -2.711575 |
| block | 0 | 5.346575 | 5.253100 | -0.095850 |
| residual | 0 | 6.173975 | 5.314850 | -0.842175 |
| embedding | 0 | 2.952725 | 2.685925 | -0.271375 |
| init | 0 | 2.386150 | 2.179825 | -0.209250 |
| collapse | 0 | 2.391350 | 2.186925 | -0.205775 |
| mean | 0 | 2.317475 | 2.269275 | -0.043550 |
| post | 0 | 4.305025 | 2.871475 | -1.436825 |
| padding | 0 | 2.071025 | 2.056500 | -0.001850 |
| counts | 0 | 2.099650 | 2.073125 | -0.004100 |
| rope | 0 | 2.151125 | 2.128950 | -0.018000 |
| target | 0 | 2.045600 | 2.046350 | -0.008775 |
| full_ratio | 0 | 2.513300 | 2.461825 | -0.051325 |

`ratio` exercises mixed request temperatures, five vocabulary blocks and placeholders. `full_ratio` uses a single request and 129280 BF16 logits per row with a partial final tile. Only accepted IDs and the greedy mismatch are defined before resampling. `publish` checks all six score fields, log-uniforms, Murmur prefixes, validity, IDs, state and counts. `prepare` checks the 80800 FP32 Gumbel values and metadata. The edge sweep varies the number of steps and blocks over (5,1), (5,33), (10,7) with zero-length draft prefixes, signed seed extremes, positions crossing 2^31, synthetic rates, zero prefix mass and strided dense draft storage.

`PURE_ASCENDC_A2_GRAPH.json` contains per-output triples of differing bytes, maximum absolute error and cosine, then every ordered [Triton, AOT] pair in microseconds. `PURE_ASCENDC_A2_EDGES.json` contains mismatch byte counts for sampled IDs, prefix lengths and both LSE vectors. `PURE_ASCENDC_A2_EAGER.json` preserves the first nine development probes before the fixes. Those probes include Python submission time and do not represent the final binary. `PURE_ASCENDC_A2_PRE_TARGET.json` and `PURE_ASCENDC_A2_UNROLL.json` retain both earlier target staging runs. The graph file uses the final target-only retest for that kernel and the combined-library sweep for all other kernels. The target-only retest was taken after replacing scalar stores with a single warp. No measured pairs were dropped within a run. Differences of a few nanoseconds varied in sign during development. The result is specific to these paired observations and does not establish a statistically significant speedup for those cases.

## Reproduction

Use an isolated source copy with the CANN environment loaded. The baseline package must be on a separate import path as `baseline`. Run the hardware commands only after leasing device 0 and confirming that all eight devices are idle.

```sh
set -eu
root=$PWD
ref=$(mktemp -d)
git archive 91ca706 src | tar x -C "$ref"
ln -s dsv41_kernels "$ref/src/baseline"
CXX=clang++ python -m pytest -q tests --ignore=tests/npu
cd ascendc/vector/spec_decode
make -j4 combined
cp build/combined/libdsv41_ascendc_aot.so "$root/src/dsv41_kernels/"
export PYTHONPATH="$root/src:$ref/src"
test "$(npu-smi info | grep -c 'No running processes found in NPU')" = 8
OMP_NUM_THREADS=1 python compare.py
python gate.py results.json edges.json
```

For offline review, extract the JSON files from commit 3e9bf94 first, then run `python ascendc/vector/spec_decode/gate.py docs/PURE_ASCENDC_A2_GRAPH.json docs/PURE_ASCENDC_A2_EDGES.json`. The target-only run can be repeated with `python compare.py --target`. CPU tests passed with Clang (234 tests). Default GCC treats a pre-existing signedness comparison in `tests/abi/verify.cpp:38` as an error in three parameterizations. Ruff passes on the seven changed Python modules and the A2 directory. Repository-wide Ruff is still red. All 119 findings match the base tree by path, line, rule and message.
