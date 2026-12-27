# B3b Track F 实卡报告

基线为 `91ca706`。十份生成文件共 267,449 行，已全部删除。替代实现为
`ascendc/aot/track_f.asc` 和 26 份阶段头，共 4,743 行，缩减 56.39 倍，最长头文件 438 行。
六份 `layer_*.asc` 未改动。QKV 和索引复用 B3a 的投影与消费逻辑，注意力、HC 和专家阶段
基于同组单层实现适配，构建不依赖其他工作树。

## 执行与验证

一个混合核按描述符推进整组。28 核时前四个 Cube 再处理一个逻辑分块。
W2 释放 L1 后预取下一层 QKV 权重，保留跨层向量同步。Draft 使用五行布局、
独立的查询指数规则和共享专家的三次 BF16 舍入。

在 .60 的 rsi_dsv41_pod60 内使用 Ascend 950DT TP8 和 Bisheng 15.0.5。
`make check` 通过，156 对导出名称和 ABI 字节串与基线相同，含 Track F 全部 10 对。
三个 36C 变体仅编译及 ABI 核验。Track F 对象的两个设备 ELF 均为
`ZERO_RODATA_OK`。共享库的依赖、动态符号和字符串均无 cannbot。
编译有循环未展开警告。两个回归测试文件共 10 项通过。

## 配对结果

三层 Head、Tail、Draft 和 20 层 M1，后者使用 128 个有效位置，在第 5、9、13、17 层消费 C1。
逐字节比较首次调用、图回放、预热及各轮结束时的返回值、KV、查询和路由等张量。
查询尺度每行比较 40 个有效字节，64 字节暂存行的末尾 24 字节是填充，单核探针曾观察到差异。
本轮未验证长上下文 C1。

同一受限流，TASK_QUEUE_ENABLE=0。每组按 ABBA 交替顺序比较两张 ACLGraph，
各预热 10 次后用设备事件计时 80 次回放，取八卡中最慢的平均单次耗时。
单位为 µs。前两列时延分别取 20 组中位数，Δ 取逐对「候选减基线」的中位数。

| 变体 | 基线 | 候选 | Δ | 更快组数 | 差异字节 |
|---|---:|---:|---:|---:|---:|
| Head 32 | 241.343 | 239.209 | −2.296 | 11/20 | 0 |
| Head 28 | 312.652 | 296.498 | −17.308 | 12/20 | 0 |
| Tail 32 | 238.721 | 233.628 | −2.841 | 11/20 | 0 |
| Tail 28 | 310.034 | 288.384 | −21.787 | 19/20 | 0 |
| Draft 32 | 197.184 | 193.870 | −3.726 | 13/20 | 0 |
| Draft 28 | 253.143 | 229.585 | −21.975 | 19/20 | 0 |
| M1 20L 32 | 1646.049 | 1577.795 | −69.523 | 20/20 | 0 |

7/7 达到逐字节一致和 Δ ≤ 0。32C Head、Tail 优势小且有波动，未证明每次都更快。
原始时延在本机 `%TEMP%\b3b-trackf-r3.json`，每项依次为基线与候选的 20 个样本。
结束后 `npu-smi info` 确认八卡均无运行进程。

## 复测

以下命令对应 Track F 独立分支。合流版新增了 39 对导出，按[统一验收报告](PURE_ASCENDC_UNIFIED_REPORT.md)复核。

`GOLD` 指向基线库。基线与候选库 SHA-256 依次为
`e7a530847b48303dd51530857aa64794d0d11761c53cb5e2e190db598e738d8b` 和
`158aadb549ceb285724d6380dbb59cff144b5418981b15b9f6822f3aa9cc4245`。

```sh
make -C ascendc -j12 install
python ascendc/aot/audit.py "$GOLD" src/dsv41_kernels/libdsv41_ascendc_aot.so ascendc/build/aot/track_f.o
PYTHONPATH="$PWD/src:$PYTHONPATH" TASK_QUEUE_ENABLE=0 torchrun --standalone --nproc-per-node=8 \
  tests/npu/aot_track_f.py --interleave --gold-library "$GOLD" --grids 32 28 --device-events --samples 20 --replays 80
```
