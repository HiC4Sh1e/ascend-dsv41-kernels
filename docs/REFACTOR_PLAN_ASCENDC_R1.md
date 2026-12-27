# AscendC 算子仓 R1 重构设计与审美自查报告

**评审结论**　可以审阅主机契约。暂不替换冠军入口。最危险的改动是把不同阶段、不同桶里同名的常量合并。例如 BS=3 的两条路径需要不同 BM，两个布局也都存在跨阶段复用。先固定字节契约和生命周期，再移动指令。

## 1. 审计基线

2026-12-27 本机。按 `docs/STAFF_ENGINEER_CRAFT_RUBRIC.md` §1 核对。原树 `feat/opt-f-group-kernel@ebcaa04` 有 39 个未提交 tracked 修改，冠军目录不在该提交中。分支 `refactor/craftsmanship-r1` 从相同提交建独立工作树。下列统计取自原树，测试结果按工作树分列。

| 范围 | 实测 | 判断 |
|---|---|---|
| 根目录 | `git ls-files --others --exclude-standard -- ':(top,glob)tmp_*.py'` 为空，全树同名匹配也为 0 | 删除 0。保留 `tmp_build_oracle.sh` 及子目录诊断脚本 |
| `ascendc/` | 除缓存 24 文件，含 4 个 Python 文件 | 现有导出、独立编译和生成单元各自保留。手写契约放生成目录之外 |
| `tools/rsi_r3/line2/bs4_opt/` | 7 文件。`ep8_tp8_verify_bs4.asc` 8,787 行，423 条条件起始指令 | `build_verify_bs4.sh` 的 COMMON_FLAGS 有 86 个 -D，另有 BS_MAX 及分桶开关 |
| `work_bs4_m24_src/line1_draft_golden/` | 10 文件。`d_both_bs4.asc` 6,426 行，252 条条件起始指令 | 运行形状用 .asc 和 `bs4_draft_manifest.json` 交叉确认 |
| `src/dsv41_kernels/` | 去缓存 75 文件，其中 74 个 Python 文件 | 保留惰性加载。包入口与 `tools/rsi_r3/line2/fast_chunked_prefill.py` 的会话协议需要统一 |
| `tests/` | 全部 1,878 文件，去掉 __pycache__ 后 1,666，Python 470，其中 npu 下 322 | 顶层 148 个文件有 125 个文件名匹配 `wave|_w[0-9]`。按断言内容去重，文件名只用于筛选 |

源码 SHA-256 前 16 位分别为 Verify `cc6ee33ffd3c45fa`、Draft `4140b1abdd909821`。三份 `bs4_abi.hpp` 分别为 bs4_opt `0c6d9e39c3d8be04`、line1_draft_golden `f47152f257c0fca3`、line1_golden `dca00d7f8a127589`。本次未读取远端封板产物，不能由文件名推断二进制一致性。

## 2. 第一刀的边界与证据

### ABI

`ascendc/abi/launch.hpp` 定义定宽、自然对齐的主机线格式。Verify:270、Draft:229 的 ResidentLayerDesc 同为 36 个 uint64，KV_CA_PACKED 在 31，AUX_DESC_PTR 在 35。RequestDesc 每请求 16 列，四个 CA plane 从 1 起，八个索引从 5 起。`generate_python.py` 从枚举生成包内 IntEnum，测试逐字节比对。禁止把该枚举套到 `fused_layer/group_compose.py` 的 34/38/47 列变体。

| LaunchDesc 字段 | 起点 / B | 长度 / B | 交叉检查 |
|---|---:|---:|---|
| resident | 0 | 376 | n_layers 在 328。GM 地址按 uint64 传递 |
| head | 376 | 176 | 对照本地 src_r55 两条路径的 res_round6_args.hpp |
| bs4 | 552 | 80 | bs_max 在块内 64，bs4_flags 在 72，总长 632，对齐 8 |

R2 接入时保留 `__gm__` 类型化视图，用逐字段偏移约束主机与设备。地址整数不持有张量，图捕获期间由会话保活。新增枚举生成物无需运行时找源码文件。

### Policy

`ascendc/config/kernel_config.hpp` 的 `KernelPolicy<BS, Cores, Pass>` 在 32 核 TP8 下提供以下可实例化组合。Verify 是默认 Pass。BS=1 继续用原单请求入口。

| BS | Verify 行 / BM / max_active | Draft 行 / BM / max_active | Verify Owner / CA QK 预取 |
|---|---|---|---|
| 2 | 12 / 16 / 72 | 10 / 16 / 30 | 关 / 关 |
| 3 | 18 / 32 / 108 | 15 / 16 / 45 | 开 / 关 |
| 4 | 24 / 32 / 144 | 20 / 32 / 60 | 开 / 开 |

Draft:105–113 用 M=5×BS 决定 BM，manifest 的 max_act=3×M。旧头文件的 4×M 单列为容量。Draft BS=2 头文件槽距 128 KiB，实际 Draft:112、3794–3795 取 256 KiB。禁止按头文件缩短步长。现有脚本保持原样。迁移时先导出每桶完整编译参数，按数值格式、预取、同步、通信分组。每次替换一个条件族，检查预处理结果和反汇编后删对应 -D，最后只让构建选择命名 preset。不能直接丢掉其余开关。

### 内存与生命周期

`ascendc/memory/layout.hpp` 用半开字节区间，`next` 串接相邻区，`fits` 按地址顺序校验起点对齐、非空、边界与同一时段不重叠。UB 上限取已建模阶段的预留终点，不宣称物理容量。校验范围如下。

- UB 覆盖 S3/S6 peer、归约、归一化、量化、路由、残差与 Draft Markov 工作区。Verify 固定 Y 为 48 KiB，但 Owner 的 FP32 输出紧跟 8 个实际桶条带。残差起点分别为 192 / 96 KiB。Draft 尾部 scratch 只能在残差释放后复用。
- L1 为 512 KiB。Verify:4002–4009 的 QKV A 取 2 或 5 面板。HC A 从 352 KiB 开始，BM=32 时至 416 KiB，与 KV 的 [384,512) 有 32 KiB 交集。Draft:1934、3814 的 BM=32 QKV 也会越过 HC 起点 384 KiB。两者都要跟踪最后读和首次覆盖的事件。W2 Verify 环末端为 308/340 KiB，共享权重从 448 KiB 起。Draft 小桶按 ring8 建模，BS=4 用四槽。小桶另一种四槽编译分支未确认为冠军参数，接入前要对构建记录。
- DirectUB 上半区 [4,8) MiB 包含双页 WO/MoE、量化与 scale、路由邮箱、复制区、尾部、Engram、同步和 Owner 页。5 条 FP32 输出在 BS=4 占 60 KiB/页，小于 64 KiB。160 条季度完成标记占 10 KiB，epoch 位于同步块内 12 KiB。Draft 分阶段借用 gate 和 tail，跨节点 staging 与 X 区有别名，不能当并发分配。
- **低页风险**。Draft:94、5280、6373 的 local_flags / local_epoch 使用 local_base + 2048 / 2624。条件复制分支还出现页 42–46。保留原地址并与上半区分开表示。只有确认实际编译开关、local_base 所指窗口与 BS=1 生命周期后才能证明隔离。不得自行平移地址。

这些断言覆盖已提取的具名布局。两份原核仍有阶段内联指针算术、条件路径和异步事件。R1 没有改写原核，也没有证明所有原始访问均在界内。每个 Stage 接入前须核查剩余 UB/L1/DirectUB 的每次读写，逐项补充区域、读写宽度、生产者、最后消费者、交接事件，禁止以阶段间重叠为由放行同阶段冲突。

## 3. 后续拆分顺序

依赖方向为 `kernels → stages → memory → config`，`abi` 只描述线格式。每个阶段接收只读参数视图、明确的 scratch 切片与事件，帮助函数目标 80–120 行以内。复用模板时保留编译期专门化，不增加运行时分派。

| 模块 | 输入 → 输出 | 必守顺序 |
|---|---|---|
| Stage1QKV | 层权重、位置、残差 → Q、K、V、平方和 | 上层预取与 HC 释放 |
| Stage2MLA | Q 与 SWA/CA → 分段 softmax 与 attention 输出 | KV 搬入前排空别名区 |
| Stage3WO | attention → WO 条带与 mHC | FP32 累加次序、归一化前完成拉取 |
| Stage4GateRoute | 归一化输入 → IDs、权重、邮箱 | 保持 tie-break、专家排序及无效槽掩码 |
| Stage5MoE | 路由表 → W13、激活、W2 | 保留 Draft 专家 ID 奇偶映射，按消费事件复用环槽 |
| Stage6PostCA | MoE 条带、CA 状态 → 残差与下一层输入 | epoch 发布晚于数据写回 |
| StageHead | 末层状态 → logits、token 与 cursor | 分离 Verify 接受计数和 Draft Markov 更新 |

先把 Verify:6819、8159 的重复通信收进 `memory/OwnerReduceScatter` 与 `PollAllGather`。按 rank 分 5 条，再按 floor(q×M/4) 分行，BS=3 需验证 4/5/4/5 行，保持 peer 轮转、双页选择、flag 间距及 epoch 顺序。BS=2 保留原 pull 路径。再逐阶段提取，最后让 `kernels/` 的薄 `__global__` 只负责解包、选择 preset 和编排 AIC/AIV。每步独立提交，可单步撤销。

### Python 与测试

保留顶层兼容性探测。建议 `Session.prepare(weights, context_limit=1_048_576)` 一次绑定权重、ring、CA 和物理槽，`prefill(ids, chunk_size=8192)` 复用 ResidentWeightResolver 与 FastChunkedPrefillEngine，返回同一会话的游标。`verify(batch)` / `draft(batch)` 由活动请求数选择 BS=1..4，显式校验物理槽、有效掩码、位置范围及 graph 生命周期。公共参数不暴露 w11、w33、r57。旧入口先用兼容测试锁定，按调用方迁移后删除。

- `tests/unit/` 保留纯 CPU 数学、槽映射、边界、权重布局与导入隔离。把历史 wave 中相同输入输出契约参数化。
- `tests/abi/` 编译正反例，覆盖字段顺序、偏移、桶、内存区及 Python 生成物。历史脚本按入口、fixture、断言三元组建立去重表，独有反例留在对应层。
- `tests/silicon/` 收纳现有 npu 真卡验证，单独显式运行。归档前记录旧测试到新用例的映射和可回溯提交。R1 未删除历史测试。

## 4. 验证记录与放行条件

分支工作树使用 Python 3.13、pytest 9.2、CPU PyTorch、Triton 3.5.1 和 Zig 0.13 的 C++17 前端。`CXX` 可指定 `c++` 或 `zig c++`。以下两条测试使用独立进程。

~~~powershell
python -m pytest -q --ignore=tests/npu
$env:TRITON_INTERPRET = '1'
python -m pytest -q tests/cpu_tensor_checks.py
~~~

- 分支 **76 passed**，另有 CPU 解释器 **20 passed**，后者有 7 条环境及弃用警告。六个 preset 编译到宿主 .o；BS=1 和 36 核负例均因指定断言拒编。额外本机比对原始源码，逐桶校验 29 个 Verify DirectUB 起点、13 个 Verify UB 起点、9 个 Draft UB 起点及 ring stride，共 156 项通过。层字段、ResidentArgs、HeadArgs 与三份 BS4Extra 顺序一致。此额外对照依赖原树未跟踪输入。
- 基线导入审计曾拒绝裸 FLAG_13 和 dataclasses.replace。将下一层 QKV 事件登记为 GROUP_NEXT_QKV_READY，数值不变。只对来自 dataclasses 的 replace 解析完整符号，保留字符串改写与 os.replace 拒绝测试。
- 原脏树的扩展 CPU 套件收集受 `cannbotdsl` 缺失阻塞。排除 `tests/npu` 和 `test_track1_fast_prefill_cpu.py` 后 **1,525 passed / 8 failed / 2 skipped**。失败分布为 Track F dispatch 预期差异 1、包边界 1、CRLF 1、stripes 测试替身缺 exclusive 参数 5。未将这些在途改动带入分支。不能声称原树全绿。
- **暂不放行设备替换**。Track 2 在 .57/.66 封板后，经授权在隔离 8×950DT 环境逐桶对比同编译器、权重和输入的旧新产物。先核 `mix_aic <= 16,384 B`、`ZERO_RODATA_OK` 与指令/事件差异。覆盖 1M 边界、分块交接、空槽、换槽、页翻转、图重放。逐阶段与端到端均要求 0-ULP，漂移记录首个不同元素及原始位。交错重复测量，保留原始配对样本与分位数，按本轮更严的每桶 Δ≤0 µs 放行。噪声无法判定时复测，不能用平均值抵销退化。R1 没有设备编译、性能或精度结论。
