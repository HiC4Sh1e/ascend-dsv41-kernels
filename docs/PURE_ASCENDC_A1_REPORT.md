# A1 Pure AscendC attention verification

On 2026-12-28 (Asia/Shanghai), all 31 cases across 14 AOT entries matched the original 91ca706 outputs byte for byte. The 499,640 elements include sentinel-filled cache regions and private scratch. All 31 median paired differences were negative. These results cover the specified synthetic inputs on one Ascend950DT, without a claim about end-to-end model latency.

Raw events and device audit are archived at commit ecb0889 under docs/. [Reproduction harness](../ascendc/vector/attention/verify.py)

## Scope and implementation

The seven modules now have zero Triton imports or JIT decorators. Their 23 public function signatures match the baseline AST. The 25 former JIT functions comprised 14 launch sites and 11 device helpers. No public entry was dropped. The private four-worker decode call used by `tests/npu/grid_mla.py` remains available for CPU coverage and NPU launches. In `source_consumer.py` the code following the full-index publisher is unchanged.

* `rows.asc` shares the four-plane RoPE gather between ordinary decode and the five-row draft publisher.
* `decode.asc` copies selected 1024-word plans, shares the MLA record writer and fits five-plan publication in 26 workers. A single AIV copies the selected draft row. Splitting that copy across two ports cost +0.05813 µs and prefetching six rows cost +0.00430 µs in earlier full-library trials.
* `qsli.asc` shares the sort, prefix and candidate publishers for six and seven rows. The short standalone path distributes zeroing over eight workers.
* `meta.asc` handles ring, history, graph offsets, slot descriptors and window outputs. The replay case excludes history as in the local integration adapter.
* `indexer.asc` keeps separate E2M1 midpoint policies for query and compressed latent. Four query rows share one vector invocation. The original projection contains a 512-channel BF16 dot. Projected calls launch a Cube kernel followed by vector publication on the same stream, with a private BF16 intermediate. The measured event includes both launches. Seven-row replay uses quarter turns so repeated in-place rotation is periodic.

## Measurement

The designated container was `rsi_dsv41_pod57` on .57 with CANN 9.3.0.P253. The job checked all eight cards for zero utilization and no processes before using device 0. The lease released after the run and the postflight check found all eight idle.

The harness seeds each implementation independently with 725 and compares the initial outputs as unsigned bytes, including floating buffers. It captures 80 calls per graph after eight warmups, warms each graph, and times 48 NPU event pairs in alternating AB/BA order. Each raw pair is stored as [Triton, AOT] in µs per call regardless of execution order. The gate uses median(AOT − Triton) over the pairs. Individual pairs can fluctuate above zero. The two median columns are descriptive. The gate does not subtract those two columns.

| Case | AOT name | Elements | Triton µs | AOT µs | Paired Δ µs |
|---|---|---:|---:|---:|---:|
| rope | `gather_rope_rows` | 1536 | 1.09950 | 0.97616 | -0.12331 |
| draft | `draft_swa_inputs5` | 2580 | 1.97649 | 1.46607 | -0.50914 |
| table | `draft_swa_plan` | 1024 | 0.77346 | 0.74791 | -0.02520 |
| qli | `qli_decode_plan` | 2048 | 0.98811 | 0.95699 | -0.03118 |
| pair | `paired_qli_decode_plan` | 4096 | 1.12774 | 1.03032 | -0.09621 |
| mla | `decode_plan` | 1024 | 3.00283 | 1.65132 | -1.35079 |
| five | `decode_five` | 7168 | 3.22649 | 1.65733 | -1.56923 |
| meta | `opt41_attn_meta` | 3170 | 2.63948 | 2.46228 | -0.17771 |
| quant | `quantize_mxfp4_indexer` | 13056 | 6.68094 | 3.03317 | -3.65016 |
| cache | `write_mxfp4_indexer_cache` | 35392 | 2.92776 | 2.23323 | -0.69418 |
| cache.norm | `write_mxfp4_indexer_cache` | 79424 | 4.02679 | 2.83246 | -1.19604 |
| cache.proj | `write_mxfp4_indexer_cache` | 79424 | 4.14934 | 3.52687 | -0.62335 |
| plan | `qsli_plan` | 1024 | 2.48364 | 1.18748 | -1.29735 |
| finish | `finish_qsli` | 3078 | 3.30143 | 2.31191 | -0.99109 |
| publish | `publish_qsli_plan` | 4102 | 3.31152 | 2.53944 | -0.77496 |
| full | `publish_full_index` | 28690 | 3.72123 | 2.63044 | -1.09021 |
| rope.i32 | `gather_rope_rows` | 1536 | 1.10949 | 0.97824 | -0.12972 |
| draft.i32 | `draft_swa_inputs5` | 2580 | 1.89776 | 1.46258 | -0.43405 |
| mla.pack | `decode_plan` | 1024 | 4.05593 | 1.64056 | -2.41777 |
| pair.short | `paired_qli_decode_plan` | 4096 | 1.17091 | 1.04267 | -0.12826 |
| five.short | `decode_five` | 7168 | 3.23381 | 1.66469 | -1.56914 |
| plan.short | `qsli_plan` | 1024 | 0.92092 | 0.82005 | -0.09939 |
| finish.short | `finish_qsli` | 3078 | 1.58359 | 1.50696 | -0.07638 |
| finish.c2 | `finish_qsli` | 3078 | 3.29341 | 2.30706 | -0.98601 |
| publish.mid | `publish_qsli_plan` | 4102 | 3.31293 | 2.54307 | -0.77006 |
| full.short | `publish_full_index` | 28690 | 2.19654 | 1.95516 | -0.24079 |
| full.7 | `publish_full_index` | 32277 | 3.57666 | 2.23476 | -1.33964 |
| full.7.short | `publish_full_index` | 32277 | 1.92178 | 1.45101 | -0.47137 |
| full.short.pad | `publish_full_index` | 28690 | 2.20456 | 1.94865 | -0.25841 |
| cache.7.proj | `write_mxfp4_indexer_cache` | 80032 | 6.12815 | 4.57120 | -1.55591 |
| meta.replay | `opt41_attn_meta` | 3152 | 2.45903 | 2.35753 | -0.10260 |

## Build and checks

* The full `make -C ascendc -j5 install` linked 156 generated units and five A1 units. `make check` matched 170 launch/ABI symbol pairs and found no cannbot dynamic dependency or symbol. Each new object's embedded `.aicore_binary` ELF contained no nonempty section with `rodata` in its name (`ZERO_RODATA_OK`). Host-side ABI strings are outside the device ELF.
* `CXX=clang++ python -m pytest -q --ignore=tests/npu` passed 234 tests in the container. The default GNU host compiler reports a pre-existing signed/unsigned comparison under `-Werror` in `tests/abi/verify.cpp:38`. The separate CPU planner check covered 231 schedules.
* Ruff passed on the six fully migrated modules and verification script. The full repository reports 119 findings on both 91ca706 and this worktree. All 17 findings in `source_consumer.py` are unchanged and outside the authorized publisher. No diagnostics were suppressed.

## Reproduction

On the designated idle host, in an isolated checkout with the complete installed library, expose the original package under the name `base`. The original seven modules were extracted with `git show 91ca706:src/dsv41_kernels/attention/<module>.py` and used unchanged shared dependencies. An equivalent baseline namespace can be prepared from a full archive. Use an exclusive device-0 lease and verify all eight cards are idle before running.

```bash
make -C ascendc -j5 install
work=$(mktemp -d)
git archive 91ca706 src/dsv41_kernels | tar -x -C "$work"
ln -s "$work/src/dsv41_kernels" "$work/base"
npu-smi info
PYTHONPATH="$work:$PWD/src" python ascendc/vector/attention/verify.py
```

The script writes `paired.json` in the current directory and fails for any mismatched byte or positive median paired difference. It requires the baseline Triton environment only for comparison. The local vLLM adapter was inspected for argument layouts. No serving process or external PR was changed.
