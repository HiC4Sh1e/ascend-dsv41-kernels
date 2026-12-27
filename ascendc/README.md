# AscendC · TP8 resident kernels

面向 8×950DT，每卡 32 个 AIC、64 个 AIV。Verify 一次处理每请求 6 行、40 层，支持 BS=2/3/4。Draft v4 处理 BS=4、每请求 5 行、3 层，覆盖 1M SWA。更小的 Draft 桶沿用原有实现。

## 阅读顺序

从 [Verify](kernels/ep8_tp8_verify_bs4.asc) 或 [Draft](kernels/d_both_bs4.asc) 入口开始。按同一阶段对照 cube 和 vector 两侧，检查生产者、消费者与同步点。

| 目录 | 职责 |
|---|---|
| [abi](abi/launch.hpp) | 启动参数、层与请求描述符。列号由此生成 Python 枚举 |
| [config](config/kernel_config.hpp) | 编译期形状、分桶和 CA 阶段边界 |
| [memory](memory/layout.hpp) | UB、L1 与 Direct-UB 的半开字节区间、所有者分片和通信 |
| [stages](stages/verify_layer.hpp) | Verify 的阶段状态、QKV、MLA、WO/mHC、路由、MoE、残差和输出头 |
| [stages/draft](stages/draft/layer.hpp) | Draft 的种子、分层计算、专家列表和输出头 |

## 不能改变的契约

- 传值参数 `LaunchDesc` 按 8 字节对齐，共 632 B。Resident、Head、BS4Extra 分别占 376、176、80 B，起点为 0、376、552。层描述符 36 列，288 B。请求描述符 16 列，128 B。
- Direct-UB 为 8 MiB。保留 BS=1 下半区，批量数据在上半区，控制字遵循布局头。首次启动前清零，连续启动保留 epoch。八个 rank 必须选择相同版本，换句柄后重新捕图。
- Verify BS=2 按两组各四个 peer 累加。BS=3/4 由 20 个 AIV 分片归约，再取回 FP32 结果。保持 peer 顺序、BF16 舍入位置和写入完成后再发布的约束。Draft 使用[独立分片布局](memory/draft_owner.hpp)。

## 构建和验收

在仓库根目录执行。主机契约使用 C++17，设备使用 CANN 9.3.0.P253 的 Bisheng C++20、ld.lld 和 readelf。DG_INC 指向包含 deep_gemm/ 的目录。Verify 另需 BASE_INC 中的 w9_ca.hpp、eng.hpp 和 res_round5.hpp 等兼容头。外部 CA 宏仅在 [device.hpp](stages/detail/device.hpp) 引入依赖时生效。

```bash
python -m pytest -q tests/abi
source /usr/local/Ascend/cann/set_env.sh
export DG_INC=/usr/local/python3.12.13/lib/python3.12/site-packages/deep_gemm/include
export BASE_INC=/work/line2_bs4_m24/base_inc_compat
bash ascendc/build_verify.sh --cann-9.3 build-verify
bash ascendc/build_draft.sh --cann-9.3 build-draft
```

输出目录须为新路径。仅编 BS=2 可在输出目录前追加 `--bs2-only`。脚本不会切换 SDK，先确认 `bisheng --version` 和 ASCEND_HOME_PATH。链接后 [audit_mix.py](audit_mix.py) 要求两个全局 MIX 入口均存在、`mix_aic ≤ 16,384 B`、所有 rodata 段为空。记录 `ZERO_RODATA_OK` 和对象 SHA-256。

## 最近一次八卡基线

[R8 验收报告](../docs/REFACTOR_ASCENDC_R8.md) 使用修复后的 Verify `a49daf1` 和 Draft `3ccf19b`。[构建清单](../docs/validation/build_r8.json) 记录每个对象的 SHA-256。四项均通过有效 logits 逐字节比较和隔离检查。

每项十对交替 AB/BA。逐对取各版本最慢 rank 的时延，Δ 为候选减同轮原件。时延门禁取未舍入的平均 Δ ≤ 0。

| 已测对象 | mix_aic (B) | 平均 Δ (µs) | 中位 Δ (µs) | Δ ≤ 0 | 时延 |
|---|---:|---:|---:|---:|---|
| [Verify BS=2](../docs/validation/verify_r8.json) | 14520 | +2.3104 | +1.6154 | 0/10 | 未过 |
| [Verify BS=3](../docs/validation/verify_r8.json) | 14564 | −9.7686 | −10.4312 | 10/10 | 通过 |
| [Verify BS=4](../docs/validation/verify_r8.json) | 14860 | −3.4202 | +7.4385 | 1/10 | 均值通过，需复核 |
| [Draft BS=4](../docs/validation/draft_r8.json) | 15096 | +0.8423 | +0.8079 | 0/10 | 未过 |

保留当前发布件。BS=4 的平均收益由第十对驱动。新对象须重新核验指令预算、精度、隔离及配对时延。
