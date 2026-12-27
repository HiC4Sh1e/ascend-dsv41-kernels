# R4 · Verify 同工具链复测与 Draft v4 拆解

**Verify 未通过全桶零退化门禁。** 保留 v1.0-SEAL 作为部署基线。最终候选在 BS=3、4 满足两种均值门禁，BS=2 的最慢卡在十对中全部回退。Draft 本轮只做宿主与离线验证，未更换线上对象。

## Verify 测量范围

在 .66 的 rsi_dsv41_pod66 上使用八张 950DT。CANN 9.3.0.P253、clang-5c68a1cb1231，原件 14/14 清单核验通过。R3 已在该环境逐字节复现三桶发布 ELF。每轮重新检查空闲，独占租约结束即释放，三次释放均复核无占卡进程。

沿用 R3 的 paired.py（SHA-256 为 377f91f58a4c69dbcc2c76eb9641d932e84027d108322c0da1a6b7917a21c49c）。每桶交替 AB/BA 十对，每组预热 10 次，再以 NPU event 计 50 次连续启动。计时前恢复输入和工作区。取 rank 0 或每组八卡最大值，再对十组取均值。Δ 为本轮候选减同轮原件。下表另列逐对差的中位数和 Δ ≤ 0 的对数，保留全部样本，按未舍入值判断。

三轮各 24/24 组 logits 和 ring 原始字节一致，有限性通过，最大绝对差 0.000000e+00。八个 rank 上单序列、跨桶一致性、序列扰动隔离、掩码与哨兵四项均通过。原始 JSON 沿用脚本键名 r3 表示该轮候选。

| 轮次 | BS=2/3/4 unroll | mix_aic B | mix_aiv B | 租约 |
|---|---|---|---|---|
| initial | 35/35/44 | 16308/15752/16232 | 21524/23024/22800 | lease-f2081f246a4a |
| cold | 35/44/45 | 14456/14744/14852 | 20120/21636/21432 | lease-d55194f3ddf9 |
| mask | 35/44/45 | 14592/14564/14900 | 20244/21748/21868 | lease-b95d0a609b76 |

所有对象均通过 16384 B 上限和 ZERO_RODATA_OK。initial 来自 eb33682。cold 将只在阶段 0 和 2 调用的 Engram 交换与投影放入独立 noinline 函数，保留先交换后投影的次序。mask 进一步用位掩码传递有效请求。位置在一次启动内只读，步长改变发生在第 20 层的阶段边界，因而可以把最后一个 token 的位置读取从逐层移到每阶段一次。每层仍独立判断 CA 模式。S6 只对同一阶段内的下一层复用分类。

三桶变化方向不同，无法把时延变化单独归因于 unroll。mask 的 BS=3 有一对最慢卡差约 −505 µs，BS=4 有一对约 +71 µs。BS=2 在三轮中最慢卡均为 0/10 对达到目标。后续优先单独比较该桶 BM=16 的 12 行调度与发布原件，保持 BS=3、4 固定。

### R3-03 原生初测

[逐 rank 原始结果](validation/verify_r4_initial.json)。时间单位为 µs。

| BS | 口径 | 原件 | 候选 | 平均 Δ | 中位 Δ | 不慢于原件 |
|---|---|---:|---:|---:|---:|---:|
| 2 | rank0 | 2868.412 | 2872.257 | +3.846 | +3.665 | 0/10 |
| 2 | max_rank | 2868.774 | 2872.517 | +3.743 | +3.632 | 0/10 |
| 3 | rank0 | 3648.075 | 3633.210 | -14.865 | -22.291 | 9/10 |
| 3 | max_rank | 3664.918 | 3641.697 | -23.221 | -21.958 | 10/10 |
| 4 | rank0 | 3919.515 | 3960.378 | +40.863 | +17.820 | 0/10 |
| 4 | max_rank | 3955.944 | 3978.884 | +22.940 | +17.429 | 1/10 |

~~~text
884164bc74f9803708326d6f8a868f441cdb58a255854f191e4ca9d6ce36f18d  verify_r4_initial.json
bb7e49b07ee60f557419c636342da3ff0be08d3cea32025ccb0089eb6022c191  v_bs2_4m.o
e28d93f9cb255b1669e0ca556a842b5e0a8b4c196e6e265b1d4457f9f45b9a2e  v_bs3_4m.o
72e5f12e6639fb9cedc27bd3127234e880601b0b47b26eb981ad2b7fc614d4c7  v_bs4_4m.o
~~~

### 冷路径

[逐 rank 原始结果](validation/verify_r4_cold.json)。时间单位为 µs。

| BS | 口径 | 原件 | 候选 | 平均 Δ | 中位 Δ | 不慢于原件 |
|---|---|---:|---:|---:|---:|---:|
| 2 | rank0 | 2713.761 | 2738.176 | +24.415 | +75.038 | 4/10 |
| 2 | max_rank | 2861.999 | 2879.967 | +17.969 | +11.521 | 0/10 |
| 3 | rank0 | 3561.552 | 3553.314 | -8.238 | -10.654 | 6/10 |
| 3 | max_rank | 3627.953 | 3651.384 | +23.430 | -11.162 | 9/10 |
| 4 | rank0 | 3806.001 | 3768.232 | -37.769 | +13.721 | 4/10 |
| 4 | max_rank | 3966.395 | 3981.484 | +15.089 | +14.942 | 0/10 |

~~~text
03a759c534b52e31359ac6f2e135d18a85fbabbcddd088bbe62e9373d6f4bd12  verify_r4_cold.json
423d37319484c95cc4cfc61c5d273a5b6fbe1bc19b5c41a5f9536bf943eb6d53  v_bs2_4m.o
656c7ca209bfc5d8258886d6059a69a57ddde45e0d173789e7ab4d16fd73f6f0  v_bs3_4m.o
9a1cb0b16f1862455bb8201e722bdc392b9dae0617e2f1ef05a15bb7f1e40f4d  v_bs4_4m.o
~~~

### 请求掩码（最终版）

[逐 rank 原始结果](validation/verify_r4_mask.json)。时间单位为 µs。

| BS | 口径 | 原件 | 候选 | 平均 Δ | 中位 Δ | 不慢于原件 |
|---|---|---:|---:|---:|---:|---:|
| 2 | rank0 | 2835.635 | 2841.695 | +6.060 | +6.155 | 1/10 |
| 2 | max_rank | 2868.546 | 2874.497 | +5.950 | +5.975 | 0/10 |
| 3 | rank0 | 3637.545 | 3580.430 | -57.115 | -7.332 | 9/10 |
| 3 | max_rank | 3662.804 | 3606.337 | -56.467 | -7.304 | 10/10 |
| 4 | rank0 | 3958.248 | 3939.477 | -18.771 | -5.903 | 9/10 |
| 4 | max_rank | 3958.395 | 3957.714 | -0.680 | -5.697 | 9/10 |

~~~text
285ec3b9ac46d209e324fe1641073db8fe5dc752fa33e91e3c10e8f8b16d9de5  verify_r4_mask.json
1e767e7c537c50cb019f945171e41068714b1f481e2098cb7338d0df211ca86a  v_bs2_4m.o
3aa2be9c5d95ed4add4abfa9180451e7002fa190bbb0928fd2886fa50e7929eb  v_bs3_4m.o
0e4109afa04e26a657cdf6d94971999f3b8bda0f481bfb419d67c0993e7562d4  v_bs4_4m.o
~~~

## R4B · Draft v4

范围仅 BS=4、M=20、1M SWA。19 项发布文件校验通过。BS=1..3、Verify 启动器及 Tail 保持独立。原发布对象 SHA-256 为 dec36a32069ed5ad7757c245776a85101da9d56cb622f146cdd639381b9ed27c。

[入口](../ascendc/kernels/d_both_bs4.asc) 由 6387 行减至 38 行，原 235 条条件编译开头减至 0。按入口和所有自有依赖计算，原 9 文件 7298 行，现 28 文件 4239 行，含共用 ABI、策略及布局。删除 43 个发布特化参数，仅保留 DeepGEMM 设备编译标记。外部依赖为 CANN 和 DeepGEMM。

1. [配置](../ascendc/config/draft.hpp) 绑定 BS=4、32 核、TP8、3 层。路由专家按奇偶使用 4 或 5 个 64 列分片，每个专家保留 320 列。实际激活上限为 60，保留 80 项宿主分配约定。
2. [运行状态与路由](../ascendc/stages/draft/layer.hpp) 使用 632 B LaunchDesc，种子生成在循环前完成。S4 把路由个数与 ID 显式传给 S5，W2 预取八槽中的四槽。S6 维护延迟 FFN 状态与 epoch。head_join 后仅保留发布实例 SaveLogits=true 的有效投影路径。
3. [Owner 布局](../ascendc/memory/draft_owner.hpp) 与 [通信原语](../ascendc/memory/collectives_draft.hpp) 保留 FP32 有序累加、BF16 存储。结果位于每页 [204800, 230400)，就绪标志占 [8290304, 8300544)。首次启动前清零 8 MiB，后续连续启动保留 epoch。切换对象须八个 rank 一致并重新捕图。
4. [CPU 契约](../tests/abi/draft.cpp) 覆盖分片、轮转与缓冲地址。另在本机对照发布源码核查 52+24+12 个启动字段、36 列、95 项地址及配置。有效阶段中的 341 条同步调用顺序与实参核对一致，范围不含所有 helper 内部。

CANN 9.3 离线产物 mix_aic 15096 B、mix_aiv 19028 B，ZERO_RODATA_OK。相对发布清单分别变化 −68 B 和 +124 B。构建对象 SHA-256 为 756ee1572cb7e3afb570f14586e8c8ec7b8b3fe1d6a6af152a5124a52e5c1f6c。Draft 尚未实测精度、通信活性及延迟。

## 复现

加载 CANN 9.3 及编译租约后，在独立工作副本中执行。使用新的输出目录。两个脚本都调用 audit_mix.py 检查链接后全局 MIX 符号及只读段。R3-03 的旧阈值可在 eb33682 复现。

~~~sh
export DG_INC=/usr/local/python3.12.13/lib/python3.12/site-packages/deep_gemm/include
export BASE_INC=/work/line2_bs4_m24/base_inc_compat
bash ascendc/build_verify.sh --cann-9.3 build-r4-verify
bash ascendc/build_draft.sh --cann-9.3 build-r4-draft
~~~

最终构建所用 ascendc 文件 61/61 与 Git 内容一致。Verify 复编的三个对象均与 mask 实测对象逐字节一致。Draft 编译时与最终树的差异仅在六个不参与 Draft 编译的 Verify 文件。两次离线编译租约均已释放。

宿主 C++17 测试使用 Zig 0.13。pytest -q --ignore=tests/npu 共 85 项通过。TRITON_INTERPRET=1 下 tests/cpu_tensor_checks.py 共 20 项通过，有 7 条既有环境与弃用警告。
