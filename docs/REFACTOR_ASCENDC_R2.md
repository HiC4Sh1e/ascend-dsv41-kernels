# AscendC R2 · TP8 Verify 二审

本轮覆盖 BS=2、3、4 的 32 核 Verify。入口为 [ep8_tp8_verify_bs4.asc](../ascendc/kernels/ep8_tp8_verify_bs4.asc)。原始本地副本留在原工作区 tools/rsi_r3/line2/bs4_opt，逐文件对照线 2 发布消息 0001798308622229-000198-53ca600f 的 v1.0-SEAL SHA256SUMS。未读取封板目录。R1 基点 ef2622e 未跟踪这些副本，因此 Git 显示为新增。

## 代码量与预处理

| 口径 | 文件 | 行 | 条件开头 | 其中 #ifdef | #define |
|---|---:|---:|---:|---:|---:|
| 原入口 | 1 | 8787 | 423 | 276 | 30 |
| R2 入口 | 1 | 46 | 0 | 0 | 0 |
| 发布源码含入口与五份头文件 | 6 | 9932 | 428 | 277 | 31 |
| R2 ascendc 下全部 .asc 和 .hpp | 32 | 6602 | 3 | 3 | 4 |

按物理行计数，条件开头匹配行首去空白后的 #if、#ifdef、#ifndef。两边均排除外部依赖和脚本。构建脚本全文按 -D 后的标识符去重，从 91 个减到 DG_DEVICE_CODE 和 DSV41_VERIFY_BATCH 两个。Owner 的三处设备限定兼容宿主编译。生成的 w9_ca.hpp 仍依赖四个开关，集中在 detail/device.hpp，包含后即取消定义。

## 二审顺序

1. [LaunchDesc](../ascendc/abi/launch.hpp) 按值传参。VerifyRun 持有请求掩码、跨层指针及 epoch，VerifyLayer 绑定本层描述符。配置按桶编译实例化。前两层之后依次执行三组六层和五组四层，head 预取在最后一组触发。
2. [布局](../ascendc/memory/layout.hpp) 按并行存活区间检查重叠。512 KiB 为 L1 容量。Verify 192 KiB 和 Draft 96 KiB 是跨阶段残差地址约定。复用区独立描述，连续区用 Region::next 推导。DirectUB 下半区保留给 BS=1，当前三桶使用上半区。[短期工作区](../ascendc/memory/verify_scratch.hpp) 单列各阶段局部复用，CA 的 143520 字节由生成代码约定。
3. [Owner RS-AG](../ascendc/memory/collectives_owner_rsag.hpp) 供 S3 和 S6 共用。BS=2 保留原路径。BS=3/4 每 rank 由 20 个 AIV 分担五条 stripe，按四段发布。先完成载荷再发布 flag，保留局部流水同步，无新增全局屏障。宿主检查覆盖 2 × 8 × 20 个分片。
4. stages/stage1_qkv.hpp 至 stage6_post_ca.hpp 分别实现 Cube、Vector 路径。stage_head.hpp 负责 head 预取及投影。仅保留当前 TP8 发布配置，未验证其他拓扑和旧实验开关。

## 复现与验收

宿主使用 C++17、Zig 0.13、CPU PyTorch 及 Triton 3.5.1。设置 CXX 为 zig c++，运行以下命令。第一组 80 项通过，第二组 20 项通过。解释器有 CUDA 探测与 NumPy 弃用警告。

```sh
python -m pytest -q --ignore=tests/npu
TRITON_INTERPRET=1 python -m pytest -q tests/cpu_tensor_checks.py
```

设备编译在 .66 宿主独立目录使用 CANN 9.2、dav-3510、C++20。加载 CANN set_env.sh 后，BASE_INC 指向 R55 的 src_lv_r55/csrc，DG_INC 指向包含 deep_gemm/ 的 include。该宿主 GCC 12 与 bisheng 头文件冲突，独立依赖副本中 deep_gemm/common.hpp 的 utility 改为 type_traits，供 std::is_same_v 使用。原版对照编译另在外部依赖副本中去重 ep8_bf16_b32_scales，R2 无需该处理。重编原版的对象哈希与发布件不同，不能作为发布件替身。

```sh
bash ascendc/build_verify.sh build-r2
bash ascendc/build_verify.sh --audit build-r2/v_bs4_4m.o
```

| BS | unroll | mix_aic (B) | 距上限 (B) | mix_aiv (B) | 只读数据 | 发布 STEADY (µs) | R2 实测 |
|---|---:|---:|---:|---:|---|---:|---|
| 2 | 35 | 16316 | 68 | 21396 | ZERO_RODATA_OK | 2868.77 | 未测 |
| 3 | 44 | 16284 | 100 | 23156 | ZERO_RODATA_OK | 3663.12 | 未测 |
| 4 | 45 | 16320 | 64 | 22732 | ZERO_RODATA_OK | 3966.30 | 未测 |

实卡验收尚未完成。需要独立的 TP8 运行环境、权重、双通道验收脚本及封板目录外的发布对象副本。核对下方三枚发布件哈希后，同机同卡交替运行两组对象，沿用发布版输入、预热、采样和统计口径。逐桶检查数值差 0.000000e+00、输出字节一致及 STEADY 时延差 ≤ 0 µs。历史时延只作参考。编译产物和宿主断言都不能判定通信活性、数值或速度。

## 证据

发布清单节选，前七项与本地源文件逐字节核对，末三项为后续实卡对照件的预期哈希。

```text
0c6d9e39c3d8be04dd89a7f0d0ac877fc98309bd07abb6daf09befdf60e2fbed  bs4_abi.hpp
c6324e305991ff62abf5ae951803a80655455e6cb4385db7afc116e82475dc67  build_verify_bs4.sh
f00a6793ca033c15163a4856adee647148a37c165270d6f0eb8aa661579509ce  ep8_fast_native_bs4.hpp
cc6ee33ffd3c45fa1ea29deb7185f290607c56502235ed50294644fda54258a2  ep8_tp8_verify_bs4.asc
8e63db0d8dec355ce26bb31622a03efa74cc10c79ad9a81412fcaf7a54a7c893  ep8_tp8_w2_bs4.hpp
6dc5a27b7fa5750cc5189436dbf6e345a5b4944eb1095f8e59442b6e11d2d47a  res_round4_bs4.hpp
4e9a8b874cdd13b0f0da4e622a17b668c93258056bbb1b861123a2b63ec09136  w12_bs4.hpp
1928cdbcda1e722fdb2b657c11d2b341802ea48f1b1dc19a022279f8edb92f73  v_bs2_4m.o
37c1a55f3ebb2dc9a21697cbf89365149f2c926be2225cf7fb50bb98f36d6f57  v_bs3_4m.o
3428707f1831229cd04e4b61cd9ea7217f286a20bb5c147533e2ab07eb469f26  v_bs4_4m.o
```

R2-08 构建回执节选

```text
szxlgf5a5-34
Sat Dec 26 07:43:15 PM UTC 2026
0
f52888e2f9175d80763199af16ae2c46f6921847066230f7726fa40e25550163  compile.log
03d55f0e3eadf94209c1b7ec31f554eb4f926ec9e0bf7c8cd5ca8aa90076aaa7  ../r2-08.tar.gz
build/v_bs2_4m.o: mix_aic=16316 B mix_aiv=21396 B
ZERO_RODATA_OK
5702ae27c44e5ffc6229860ac473a94e5ebe539434a1f69672baed8271fef397  build/v_bs2_4m.o
build/v_bs3_4m.o: mix_aic=16284 B mix_aiv=23156 B
ZERO_RODATA_OK
cf58ae95c92c1ba8bd1f1412a745e1cae46353a0acf51142915628980bf6108c  build/v_bs3_4m.o
build/v_bs4_4m.o: mix_aic=16320 B mix_aiv=22732 B
ZERO_RODATA_OK
d54f9809f2377e3983c202a356c7f369934d7274513785bbbeece5c330ebf680  build/v_bs4_4m.o
```

编译租约 lease_compile_27f02b4afecd 已释放。34 个 ascendc 文件与 Git 暂存内容逐个校验 SHA-256。三桶对象、日志及回执已在本机校验。CANN 9.2 对部分 asc_* 接口发出弃用警告。
