# R3 · TP8 Verify 实卡验收

## 源码与构建

基于 fefdbdb。将 Verify 的 CA 控制字解码集中到 dsv41::config::VerifyMode，保留独立的 dense、routed、KV 三类 L2 策略。移除层内及全局重复别名、32-rank 专有路由、分页与跨节点 epoch、不可达的 HC B 预取。每层直接读取 LAYER_FLAGS，页号按层奇偶切换。S6 仍向 first_kv_ca 写入下一个阶段的 BF16 输入。

宿主 C++17 按 BS=2、3、4 检查控制字、调度、布局及 Owner 协议。pytest --ignore=tests/npu 通过 80 项，TRITON_INTERPRET=1 下 tests/cpu_tensor_checks.py 通过 20 项，有七条既有环境与弃用警告。

复用 R2 的 CANN 9.2 和隔离依赖，执行 bash ascendc/build_verify.sh build。编译租约 lease_compile_0a5591729e91 已释放。实测提交 473abad 中的 34 份 ascendc 文件与远端逐个核验 SHA-256。三个对象的指令字节均发生变化。

| BS | unroll | mix_aic B | 预算余量 B | mix_aiv B | 只读数据 |
|---|---:|---:|---:|---:|---|
| 2 | 35 | 16268 | 116 | 21392 | ZERO_RODATA_OK |
| 3 | 44 | 16376 | 8 | 23156 | ZERO_RODATA_OK |
| 4 | 45 | 16288 | 96 | 22732 | ZERO_RODATA_OK |

## 同机配对方法

在 .66 专属 rsi_dsv41_pod66 容器只读核对 v1.0-SEAL 发布清单 14/14。以发布原件和本次对象分别加载同一进程内的独立句柄。使用相同 40 层权重和输入，在计时区外恢复 DirectUB、位置、ring、残差、系数与输出。各桶先检查 8 个 rank 上 logits 有限性、最大绝对差、logits 与 ring 的原始字节。

按预先确定的口径，每桶 10 对，交替 AB、BA。每组预热 10 次，以 NPU event 计 50 次连续启动的单次均值。主判据为发布脚本使用的 rank 0，另列每组八卡最大值。对各自十组取算术平均，差值为 R3 减原件，按未舍入值判断。发布历史值仅供参考。

## 结果与放行决定

**未通过零回归门禁。** 三桶均为 8/8 rank 有限、最大绝对差 0.000000e+00、logits 及 ring 逐字节一致。单序列、跨桶、扰动隔离和掩码哨兵四项检查在八个 rank 均通过。下表时间单位为 µs。

| BS | 口径 | 原件 | R3 | Δ | 不慢于原件的对数 |
|---|---|---:|---:|---:|---:|
| 2 | rank0 | 2822.604 | 2825.925 | +3.321 | 3/10 |
| 2 | max_rank | 2869.428 | 2872.441 | +3.013 | 0/10 |
| 3 | rank0 | 3546.963 | 3607.611 | +60.648 | 2/10 |
| 3 | max_rank | 3662.820 | 3675.123 | +12.303 | 1/10 |
| 4 | rank0 | 3929.048 | 3900.237 | -28.811 | 3/10 |
| 4 | max_rank | 3965.503 | 3963.202 | -2.301 | 1/10 |

BS=2、3 主判据均未过。BS=4 主判据通过，但最慢卡的首对差为 −84.36 µs，后九对均为正。三桶最慢卡逐对差的中位数依次为 +2.13、+7.30、+6.41 µs。保留全部样本。BS=3 的 rank 0 均值与慢卡差值相距较大，应分别检查各 rank 的启动偏差和设备端关键路径。本轮测量不能证明具体回退原因。

保留 v1.0-SEAL 作为部署基线。独占租约 lease-70136f042ddb 已 released_clean，释放后 npu-smi 显示八卡无进程。后续复测应避开 Track 3C 的占用窗口。

[实测原始结果](validation/verify_r3.json) 含逐 rank 输出哈希、全部 30 对计时和四项检查。以下为构建及验证记录的 SHA-256。

```text
28940dbdab9709532ef4ba5c49f937969af05af366074642892fa0c32de84b63  compile.log
97afea6c56b14d33fed760bb5c00c406f54c3592084b543d0d36b6398128dd6c  build/v_bs2_4m.o
98440022dd49a5c8002726beec8927e350a5e0a6f62b96081e06afcd37e22e9d  build/v_bs3_4m.o
72d1f22479270ce3e22f039ba72e5018f7ad144f75f161bd24f5d984561fa3ce  build/v_bs4_4m.o
1ef9ed313b4f040b7bf5f3881e4d55e2300b59e11b4c630d4b772be103099845  launch.sh
377f91f58a4c69dbcc2c76eb9641d932e84027d108322c0da1a6b7917a21c49c  paired.py
3a04459f29f4812f944023d94581124a5a542d540d39cf7094f29960911f6e57  result.json
28e59deb8e619415a837e4eb323afe9368045980bf24c6b5746854ba39837987  run.log
f053e77ea558c200b706a1c3eabe3049404a688f40cada7bd359047a55a67f06  run.sh
```

## 释放八卡后的离线复编

专属容器的发布环境为 CANN 9.3.0.P253 与 clang-5c68a1cb1231。使用发布脚本指定的 base_inc_compat 和 Python 包 DeepGEMM 头文件，在独立目录复编原件。三桶 ELF 均与发布 SHA-256 完全一致。宿主 9.2 与容器 9.3 的代码生成存在差异，首轮同机对照包含工具链差异，不能单独归因给源码。

用默认阈值编译 R3 时，9.3 的 BS=3 和 BS=4 分别达到 16412 和 16488 B。新增显式构建选项，保持默认阈值可复现 473abad 的 9.2 设备构建。加载容器 CANN 环境后，在工作副本中执行以下命令，输出目录须为新目录。

~~~sh
export BASE_INC=/work/line2_bs4_m24/base_inc_compat
export DG_INC=/usr/local/python3.12.13/lib/python3.12/site-packages/deep_gemm/include
bash ascendc/build_verify.sh --cann-9.3 build-r3-native
~~~

| BS | unroll | mix_aic B | mix_aiv B | 只读数据 |
|---|---:|---:|---:|---|
| 2 | 35 | 16308 | 21524 | ZERO_RODATA_OK |
| 3 | 35 | 15752 | 23024 | ZERO_RODATA_OK |
| 4 | 44 | 16232 | 22800 | ZERO_RODATA_OK |

R3-03 一键复编与单桶试编产物的 SHA-256 三桶一致，编译租约 lease_compile_08bd83f1915f 已释放。下列原生候选仅通过编译门禁。再次使用八卡时须重新检查全部 rank 的精度、隔离与配对时延。

~~~text
bb7e49b07ee60f557419c636342da3ff0be08d3cea32025ccb0089eb6022c191  v_bs2_4m.o
e28d93f9cb255b1669e0ca556a842b5e0a8b4c196e6e265b1d4457f9f45b9a2e  v_bs3_4m.o
72e5f12e6639fb9cedc27bd3127234e880601b0b47b26eb981ad2b7fc614d4c7  v_bs4_4m.o
~~~

## Draft v4 边界

发布清单 19/19 核对通过。发布对象 dec36a32069ed5ad7757c245776a85101da9d56cb622f146cdd639381b9ed27c，仅替换 BS=4、M=20、1M SWA。BS=1..3 仍走 Golden。复用 632 字节启动 ABI 和 8 MiB DirectUB，保留 Draft 的 BF16 Owner 输出和 [8290304, 8300544) 就绪标志。Verify 的 FP32 输出约定不能直接复用。按前置门禁暂不接入 Draft 生产入口。

离线准备稿已核对启动字段名与顺序（ResidentArgs 52、HeadArgs 24、BS4Extra 12，以及 DescCol 36 列）。C++17 编译检查 160 个分片的地址和交错排列。广播结果占每个 256 KiB 页内的 [204800, 230400) 字节。CPU 测试不覆盖 SIMD、跨卡同步和设备端读写。

下一步按发布源码的实际依赖拆分。入口先生成种子，三层循环跨层保存 FFN 与 epoch，S4 向 S5 传递本地专家数量和 ID。S5 的 W2 保留八槽中四槽的前瞻，最后保持 head join 与 Markov 调用顺序。BS=4 切换对象时八个 rank 须使用同一版本并重新捕图。

## 仓库盘点

检查原工作区和重构工作树根目录，文件系统与 Git 未跟踪列表均无 tmp_*.py，删除 0 项。保留原工作区的 tmp_build_oracle.sh。

两棵树的 src/dsv41_kernels 均无 w11、w33、r57 文件名或 Python 源码命中。下表按重构工作树 69 份 .py 忽略大小写统计，包含注释和 docstring。当前只列迁移清单，避免改变公共导入和持久化编译键。

| 实际标识 | 文件数 / 出现次数 | 建议名称与处理 |
|---|---:|---|
| w4a | 10 / 207 | fused_layer/attention_epilogue.py，区分 WO 投影、Push-32 归约与 mHC 输出 |
| w4b | 10 / 112 | fused_layer/moe_epilogue.py，保留 Push-40、BF16 和 MXFP8 模式 |
| r21 | 6 / 44 | attention/qkv_swa_mla.py，按投影、SWA 写入和 MLA 消费顺序命名 |
| r19 | 1 / 8 | w4b.py 内的 residual_inputs 和 exchange_residual，对照 DOWN fence 的首个消费者 |
| r22 | 5 / 8 | rejection_sampler.py 的 local_winners 和 finish_greedy，其他按注释实际含义改写 |
| r17a、r27d | 各 1 / 1 | dspark_glue.py 的短解码与 markov.py 的高位 epoch 说明 |

迁移时先检查 _internal/sync_contract.py、comm/config.py、fused_layer 的导入及编译缓存键，再按调用链一起改名。把历史导出兼容性、张量规格、跨 rank 的 epoch 与 fence 顺序列入测试。W1、W2、W13 是权重名，不按实验代号批量替换。
