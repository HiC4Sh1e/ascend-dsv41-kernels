# B3b 单层解码核验收

基线 `91ca706`。删除 6 份 `generated/layer_*.asc`，合并到 [decoder_layer.asc](../ascendc/aot/decoder_layer.asc) 和 [19 个头文件](../ascendc/aot/decoder_layer/)。按 Git 物理行数计，含注释、空行、导出包装和 ABI，158,145 → 2,995 行，压缩 **52.80×**。其余 150 份生成源码未变。

`Layer<Front, Boundary, ProjectionStride>` 选择 SWA、已有查询的 MLA 或 C1 短上下文路径。SWA 和 C1 执行 QKV，MLA 直接使用输入查询。三条路径共用 WO、Push32、门控、MoE 和 Push40。Boundary 写回 MoE 结果，连续层继续计算 mHC 和下一层量化输入。FP8 缓存一行显式解包四个 128 列分片，避免重复读取首段。

## TP8 实测

`.66` 的 `rsi_dsv41_pod66`，CANN 9.3、dav-3510，每卡 32C/64V。固定种子合成输入，6 token，真实八卡 peer window。每个用例先逐字节比较八个 rank 的有效输出，包括注意力、路由、残差、量化和对应分支的缓存或下一层输出。计时用 NPU Graph，每次回放执行 20 次单层调用，取八卡中最慢的事件耗时除以 20。每项 64 对 AB/BA 交替，Δ 为逐对新减旧的中位数。各列单位均为 µs。

| 入口 | 基线中位 | 新核中位 | 配对 Δ | 差异字节 |
| --- | ---: | ---: | ---: | ---: |
| layer_l0_swa_bnd | 78.040 | 71.600 | −6.416 | 0 |
| layer_l1_swa_s6 | 80.632 | 75.989 | −4.654 | 0 |
| layer_l1_swa_s32 | 80.754 | 76.404 | −4.340 | 0 |
| layer_mla_only_bnd | 77.881 | 69.496 | −8.379 | 0 |
| layer_mla_only_cont | 81.557 | 73.796 | −7.755 | 0 |
| layer_c1_short | 91.850 | 84.650 | −7.188 | 0 |

主测位置 506–511，MLA 和 C1 各拆为 5 片。另测位置 122–127 的 6 个无拆分用例，以及同一核处理前一行末片和后一行首片的 3 个用例。补测差异均为 0 字节，配对 Δ 在 −7.319 至 −4.327 µs 之间。共 15 项、960 对，无正时差。测量范围限于上述单层输入。

## 构建与复核

`make check` 通过，`nm -D` 与 `_abi()` 原始 JSON 字节全库 156/156 对匹配，含本次 6/6。无 cannbot 动态依赖或符号。新对象内两个设备 ELF 均为 `ZERO_RODATA_OK`。Bisheng 报告 6 条循环未展开警告。CPU 套件使用 Clang 通过 234 项，默认 GCC 下 231 项通过，既有 `tests/abi/verify.cpp:38` 的有符号与无符号比较在三个 batch 上触发 `-Werror=sign-compare`。

在已加载 CANN 环境、持有空闲八卡租约的容器内，令 `BASE` 指向基线库，复用 B2 的独立审计脚本。

```sh
make -C ascendc -j6 check
NEW=$PWD/ascendc/libdsv41_ascendc_aot.so
git show 34c9e83:ascendc/aot/audit.py > /tmp/b3b_audit.py
python /tmp/b3b_audit.py "$BASE" "$NEW" ascendc/build/aot/decoder_layer.o
export PYTHONPATH="$PWD/src:$PYTHONPATH" OMP_NUM_THREADS=1
torchrun --standalone --nproc-per-node=8 tests/npu/b3b_tp8.py "$BASE" "$NEW" /tmp/all.json --layout all
```

八卡已释放。原始 JSON 仅存临时目录。SHA-256 如下。

| 文件 | SHA-256 |
| --- | --- |
| 基线库 | `e7a530847b48303dd51530857aa64794d0d11761c53cb5e2e190db598e738d8b` |
| 新库 | `9e910a2c4dfb876bd6980dec1a9e43c662f89df633d7cdcff81fb6f9867e3c44` |
| `%TEMP%\b3b-all-ko4zZl.json` | `ca511cf2227f4ca667c44c3d7570b70bea14c8e38bda7ec991b3a23edea8559c` |
