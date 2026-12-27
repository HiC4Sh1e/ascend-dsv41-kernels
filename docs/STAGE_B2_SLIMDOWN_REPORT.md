# Stage B2 · MoE、HC 与辅助核归并

基线 `91ca706`。删除 58 份机器导出源码，按 Git 行数从 107,343 行减至 7 个 `.asc` 和 5 个共用头的 5,815 行，减少 94.58%。其余 98 份生成源码未改动。构建和 CPU 测试按公开头核对入口，允许一个编译单元提供多个变体。

## 验收

在 .66 的 `rsi_dsv41_pod66` 上使用 CANN 9.3、dav-3510、32C/64V。每次跑卡前确认八卡空闲，结束后复查八卡空闲，租约已释放。两份库的 `nm -D` 导出及 ctypes 读取的 ABI JSON 原始字节全部匹配，共 156 对，覆盖 B2 的 58 对。最终库通过 `make check`，无 cannbot 动态依赖或符号。7 个对象内 14 个设备 ELF 全部通过 `ZERO_RODATA_OK`。Clang CPU 测试 234 项通过。

| 归并单元 | 入口 | 实测 | 输出差异字节 | 配对中位 Δ 范围（µs） |
| --- | ---: | ---: | ---: | ---: |
| prefill_fp4_moe | 12 | 8 | 0 | −100.821197 至 −0.051100 |
| local_fp4_moe | 6 | 4 | 0 | −3.005901 至 −1.737525 |
| mxfp8_linear | 6 | 6 | 0 | −0.088675 至 −0.007975 |
| hc_ops | 14 | 12 | 0 | −0.712925 至 −0.026900 |
| draft_dspark | 10 | 10 | 0 | −0.105675 至 −0.006450 |
| engram_ops | 4 | 4 | 0 | −0.192600 至 −0.005875 |
| misc_decode | 6 | 6 | 0 | −0.100950 至 −0.007750 |

仅编译与 ABI 核验的 8 个 `aic36` 为 Prefill 的 cube_up、cube_down、vec_gate、vec_x，Local FP4 的 draft、target，以及 HC 的 gate_post、gate_nopost。它们要求 36C 或 72V。另 4 个带此后缀的 Draft 与 MXFP8 入口实际只启动 32 个混合块或 60 个向量块，已实测。

## 测量口径

同进程、同输入、不同预填字节，比较调用方定义的有效输出。排除未定义填充和内部暂存。固定种子 910706，TP8 各 rank 加自身编号。45 项单卡，3 个 Draft FC、opt65_ag 和 verify_resolve_t6 使用真实八卡窗口，按每次最慢 rank 计时。每侧预热 8 次，每图捕获 20 次调用，再预热 5 次回放。NPU event 计时除以 20，按 AB/BA 交替采 64 对，共 3,200 对。最终两次完整运行的 50 个入口均满足 median(新库 − 原库) ≤ 0，未剔除样本。27 个入口存在个别正差样本，纳秒级差距不代表稳定加速。

Prefill 的 96 token、576 路由分布在 384 个专家上。按有效行数向上对齐到 16 行，减少了空行计算，收益随负载变化。Local FP4 在等待激活时预取下投影权重，额外的共享专家用例也逐字节通过。结果仅覆盖上述输入和内核，不外推至整模。

## 复现与证据

在仓库根目录设置 `BASE` 为独立构建的基线库绝对路径。加载 CANN 环境，取得对应租约并确认八卡空闲后，分别运行两组实测。

```sh
make -C ascendc -j6 check
NEW=$PWD/ascendc/libdsv41_ascendc_aot.so
python ascendc/aot/audit.py "$BASE" "$NEW" ascendc/build/aot/*.o
export PYTHONPATH="$PWD/src:$PYTHONPATH" OMP_NUM_THREADS=1
python ascendc/aot/compare.py "$BASE" "$NEW" /tmp/accept.json
torchrun --standalone --nproc-per-node=8 ascendc/aot/compare.py "$BASE" "$NEW" /tmp/accept8.json --tp8
```

原始 JSON 已复制到本机临时目录，未入库。下表列出 SHA-256。

| 文件 | SHA-256 |
| --- | --- |
| 基线库 | `e7a530847b48303dd51530857aa64794d0d11761c53cb5e2e190db598e738d8b` |
| 最终库 | `47b5a5b410ff2328c67a0d8b83e9da38e7e1931c23e433bbeac75028bbfdd564` |
| `%TEMP%\b2-accept-vNVEyu.json` | `f9ad56a3c3003eaaee62dee963b63103101e107031238b079041290305ce7c6e` |
| `%TEMP%\b2-accept8-vNVEyu.json` | `6f8708f1fa3cd7bef522f7d3913a829e1ea4a3a2b979ef49507667bb496e0ee0` |
