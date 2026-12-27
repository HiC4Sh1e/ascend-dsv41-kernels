# R5 · BS=2 静态审计与 Python 迁移

本轮仅使用本地 CPU，基点 ba9f145。结论来自本地发布源码副本（按 R2 清单核对 7/7）、R4 ELF、[三轮八卡数据](REFACTOR_ASCENDC_R4.md) 和 C++17 契约。尚未验证候选在设备上的指令预算、精度与时延。部署沿用原件。

## 哪些差异可以确定

BS=2 固定 BM=16，M=12，32 核，u35。下表按每组最慢 rank 计算，Δ 为候选减同轮原件，单位 µs。每轮十对全部慢于原件。

| R4 版本 | 均值 | 中位 | 最小至最大 | AB 均值 | BA 均值 |
|---|---:|---:|---:|---:|---:|
| initial | +3.743 | +3.632 | +1.904 至 +7.776 | +3.666 | +3.820 |
| cold | +17.969 | +11.521 | +10.237 至 +76.666 | +11.563 | +24.375 |
| mask | +5.950 | +5.975 | +5.336 至 +6.645 | +6.251 | +5.649 |

mask 的差值在配对顺序反转后仍为正。cold 的最大值拉高均值。三次的原件各自计时，不能把相邻两行相减当成一次函数调用的代价。

| BS=2 的位置 | 发布入口 ep8_tp8_verify_bs4.asc | R4 的对应实现与判断 |
|---|---|---|
| QKV、WO | 4002、4722 行 | stage1_qkv.hpp 的五个 L1 A 槽及 stage3_wo_mhc.hpp 的 12..15 号块早预取条件相同 |
| S3/S6 通信 | build_verify_bs4.sh 的 BS=2 不启用两个 Owner 宏 | owner_reduce_scatter 为假，排除 BS=3/4 的 20-AIV Owner 分支 |
| Engram | 3591、3705–3726 行 | 由 bs4_flags 的 bit 1 控制，仅阶段 0、2。cold 将两个请求循环移到 noinline 函数并传数组指针，mask 改传整数。仅凭分支存在无法确认测试时执行，更无法计出调用耗时 |
| 请求位置 | 3585–3588、3930–3936、8226–8227 行 | 原件每层按请求计算末行位置，S6 在满足条件时另读下一层。mask 每阶段计算一次，S6 复用。每层的 CA 模式、SWA 首行及 MLA 逐行读取仍独立 |
| 状态生存期 | 入口的层内局部变量 | VerifyRun 跨阶段持有有效位与位置分类，VerifyLayer 按层构造。C++ 对象布局不等于设备物理寄存器分配 |

本地候选 ELF 的 MIX 函数与调试帧信息如下，单位 B。CFA 是调用帧地址规则的偏移，不能用作寄存器溢出计数。

| 版本 | MIX AIC / AIV | Engram cube / vector | AIC / AIV CFA |
|---|---|---|---|
| initial | 16308 / 21524 | 内联 | 2200 / 2952 |
| cold | 14456 / 20120 | 1652 / 1192 | 1856 / 2352 |
| mask | 14592 / 20244 | 1660 / 1228 | 2144 / 2912 |

cold 的帧偏移最小而延迟最高。入口和独立 Engram 函数相加分别为 37832、37420、37724 B，入口缩小主要包含代码外移。初版已有 +3.743 µs，因此 noinline 不能解释全部缺口。指定本地副本中没有 SHA-256 为 1928cdbc… 的发布 BS=2 ELF。静态数据无法把 +5.950 µs 精确分摊到指令、栈访问或等待事件。

## 单变量候选 · 仅在步长变化时刷新 BS=2 分类

[KernelPolicy](../ascendc/config/kernel_config.hpp) 以 phase_start(4) 表示步长从 2 变为 1 的第 20 层。[VerifyRun](../ascendc/stages/verify_layer.hpp) 在第 0、20 层开始前刷新原有 linear_slots 和 all_valid_linear。位置与有效请求在一次 launch 内只读，且没有阶段跨越边界。每层仍判断 li_ca_mode，未改动 Engram 调用、成员布局、搬运及同步。BS=3、4 仍逐阶段刷新。

按源码执行次数，BS=2 每个执行单元的分类读取从 9 × 2 降至 2 × 2。省下 14 次分类读取的同时，掩码跨阶段存活更久。原件的逐层实现也可能更快，若设备结果不改善，应撤回该候选。没有用源码读取次数折算 µs。

[宿主契约](../tests/abi/verify_positions.cpp) 穷举两请求的 64 种末行组合、4 个有效掩码、40 层、4 种模式，覆盖 511/512、1024/1025 及长上下文。verify.cpp 单独锁定三桶的 4/27/36 次分类读取。构建参数在本机仅检查了 Bash 语法和参数展开。

下一窗口仅生成 BS=2 对象，复用 R4 的 BS=3、4 已测对象，按 R4 报告核 SHA。容器加载 CANN 9.3 并设置 BASE_INC 与 DG_INC 后执行以下命令。

~~~sh
bash ascendc/build_verify.sh --cann-9.3 --bs2-only build-verify-bs2
bash ascendc/build_draft.sh --cann-9.3 build-draft-v4
~~~

先核 16384 B 和 ZERO_RODATA_OK，再用同一输入、同机、同工具链比较原件、R4 mask 与候选。保持十对 AB/BA、每组十次预热和五十次计时，核八个 rank 的 logits、ring、四项隔离及两种均值。Draft v4 单独按 BS=4 M=20 1M SWA 发布范围认证，保持 BS=1..3 不变。

## Python 名称与兼容范围

| 旧路径或标识 | 新入口 |
|---|---|
| fused_layer.w4a | fused_layer.attention_epilogue |
| fused_layer.w4b | fused_layer.moe_epilogue |
| attention.r21_projection | attention.qkv_swa_mla |
| W4AInputs、R21FrontBundle | AttentionEpilogueInputs、QkvSwaMlaBundle |
| bind_w4a_inputs | bind_attention_epilogue_inputs |
| R19 残差计算和交换 | _load_residual_inputs、_exchange_residual |
| R22 贪心采样 | _local_greedy_winners、_finish_greedy |

旧模块直接引用新工厂，不重复装饰。枚举保留原 name 和 value。旧构造关键字和 dataclass 字段顺序用于序列化、replace 及缓存。语义属性只读，旧同步编号与 STAGE_FLAGS 键保留。W1/W2/W13 权重名保持原义。

Triton 3.5.1 将源码和行号计入键，因此两份 JIT 定义保留历史拼写，调用处使用语义别名。与 ba9f145 的两个实际 cache_key 对照一致。本机未安装 CANNBotDSL，相关两个导出模块做静态绑定检查，设备端编译缓存仍需在具备依赖的环境确认。

## 本机核验

- 5d2e1fd 的 BS=2 候选与 dcfc780 的 Python 迁移合并测试，CPU/ABI 91 项通过，Triton 解释器 20 项通过（7 条警告）。Ruff check 和 format --check 通过。
- 对比 ba9f145 的三个迁移模块，35 个函数的参数和装饰器逐项一致，W1/W2/W13 相关标识符序列一致。
- 构建脚本通过 Bash 语法和参数展开检查，--cann-9.3 --bs2-only 仅选 BS=2 u35。未调用设备编译器，未连接远端。
