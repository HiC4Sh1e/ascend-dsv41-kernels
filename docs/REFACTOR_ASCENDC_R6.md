# R6 · Verify BS=2 与 Draft v4 八卡验收

源树 `918571c`，Verify 候选 `5d2e1fd`，Draft 实现 `ba9f145`。在 pod-66 的 rsi_dsv41_pod66 内使用 CANN 9.3.0.P253。八张 950DT 启动前均为 OK 且无进程。发布目录只读核对 SHA256SUMS，Verify 14/14、Draft 19/19。

## 构建与计时

| 对象 | 构建参数 | mix_aic (B) | mix_aiv (B) | 只读段 |
|---|---|---:|---:|---|
| Verify BS=2 BM=16 u35 | build_verify.sh --cann-9.3 --bs2-only | 14596 | 20304 | ZERO_RODATA_OK |
| Draft BS=4 M=20 | build_draft.sh --cann-9.3 | 15096 | 19028 | ZERO_RODATA_OK |

沿用 [R4](REFACTOR_ASCENDC_R4.md) 的同进程独立句柄、计时前恢复输入和 NPU event。每项十对交替 AB/BA，A 为原件，B 为候选。逐对分别取各自八卡最大值再相减。主门禁取十对差值的算术平均，按未舍入值判断 Δ ≤ 0。保留全部样本，另列逐对差值中位数及不慢于原件的对数。单位均为 µs。

## Verify

[原始 JSON](validation/verify_r6.json) 中 r3 是沿用的候选键。R4 的 paired.py 仅将计时循环限定为 BS=2，每组预热 10 次，连续计时 50 次。BS=3/4 载入 R4 mask 的原对象参与精度和隔离，本轮未对这两桶计时。

| 统计 | 原件均值 | 候选均值 | 平均 Δ | 中位 Δ | Δ ≤ 0 |
|---|---:|---:|---:|---:|---:|
| rank 0 | 2842.9667 | 2830.1193 | −12.8474 | +0.4680 | 2/10 |
| max_rank | 2862.7833 | 2862.8339 | +0.0506 | +0.7442 | 1/10 |

**BS=2 未通过时延门禁。** 第 3 对 +65.924 和第 6 对 −71.507 大幅抵消。AB 平均 +13.7031，BA 平均 −13.6019。R4 mask 的中位差为 +5.975，本轮降至 +0.7442，但不同轮次不能直接归因为单项源码变化。BS=2 保留发布原件。BS=3/4 的 R4 平均差分别为 −56.467 和 −0.680。

三桶共 24/24 组有限，最大绝对差 0.000000e+00，logits 和 ring 字节一致。八个 rank 均通过单序列、跨桶、BS=4 序列 1 扰动及 BS=4 两种掩码与 ring 哨兵检查。

## Draft v4

[原始 JSON](validation/draft_r6.json) 的 seal 为发布版 bs4_draft_opt，r4b 为本轮复编对象，与 R4B SHA-256 一致。使用 draft_opt_v1/audit8/combo.py 的 TP8 权重、632 字节启动参数与独立 Draft 计时路径，移除 BS=1 对照调用。每组恢复输入，预热 30 次，连续计时 100 次。四个位置分别为 2048、16384、1048500、65536。

| 统计 | 原件均值 | 候选均值 | 平均 Δ | 中位 Δ | Δ ≤ 0 |
|---|---:|---:|---:|---:|---:|
| rank 0 | 349.7393 | 350.6711 | +0.9318 | +0.8826 | 0/10 |
| max_rank | 350.1409 | 351.0692 | +0.9283 | +0.8908 | 0/10 |

**Draft 未通过时延门禁。** AB 平均 +0.7458，BA 平均 +1.1109。对历史参考 349.75 也慢 1.3192。保留发布原件。

全量、翻转序列 1 的 KV ring、slot_valid=[1,0,1,1] 三种输入下，8/8 rank 的有效 logits 有限且逐字节一致，最大绝对差 0.000000e+00。扰动后序列 1 相对未扰动输入的最大差在各 rank 为 14.889 至 20.325，其他三序列变化为零。掩码下三个有效槽相对全量变化为零。Draft 未检查被屏蔽槽的 ring 写入。

## 证据与交接

两次独占租约 lease-39966f46c711、lease-ca968314eb02 均返回 exit_code=0、released=true、drained_clean=true。结束后 npu-smi info 确认 0–7 八卡 OK 且全部无进程。未替换发布件。

SHA-256 清单

~~~text
1928cdbcda1e722fdb2b657c11d2b341802ea48f1b1dc19a022279f8edb92f73  Verify 原件
8f98e0af9004d69badcf4fa285d12cffb198c8df509490025ad8f8168e8b9540  Verify 候选
dec36a32069ed5ad7757c245776a85101da9d56cb622f146cdd639381b9ed27c  Draft 原件
756ee1572cb7e3afb570f14586e8c8ec7b8b3fe1d6a6af152a5124a52e5c1f6c  Draft 候选
e0915d062c2cb40e898ab55ac1d587f50f0eefb5803c691dc4841f968676753a  paired.py
c86e8ec65aab8d3b210ab1e32cea403c9e73149db0609f821ba536024aab94a1  draft_pair.py
ac51210080546eb65c9c4ebb3200e7d99110d626b6a1464e89c884d6e72e9738  verify_r6.json
2013c4eacab41c4eead573893b77232c48ba9674a992f6fa6a12b23796f3e303  draft_r6.json
~~~
