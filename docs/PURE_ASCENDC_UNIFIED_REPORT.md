# Pure AscendC 统一库终验

在 `feat/pure-ascendc-unified` 的六路合流 `41eb6d0` 上依次合入单层核 `3cc7c9a`、Track F `7cddded`。基线为 `91ca706`。八条来源分支保留，所有实卡复核均在 .57 的 `rsi_dsv41_pod57` 内执行。

## 源码账单

| 范围 | 基线 | 现有手写 AscendC | 压缩比 |
| --- | ---: | ---: | ---: |
| 156 份生成核 → 17 个 AOT 编译单元及 59 个头 | 760,035 行 | 19,955 行 | 38.09× |
| 68 个 Triton JIT 函数 → 21 个 vector 编译单元及 14 个头 | 2,349 行 | 3,524 行 | — |
| 统一库实现合计 | 762,384 行 | **23,479 行** | **32.47×** |

按 Git 中的物理行统计，包含注释和空行。基线 Triton 用 Python AST，从每个带 `@triton.jit` 的函数首个装饰器算至函数末行。若仅用 760,035 行作分子，对统一库实现为 32.37×。全仓 `.asc/.hpp/.h` 共 39,162 行，其中另有独立驻留核及其头文件 10,007 行、未变更的公共 ABI 头 5,676 行。两者不计入本次替换范围。

`ascendc/generated` 已移除。构建只使用 `aot` 和 `vector` 的手写核，推测解码的流包装在 build 目录内生成。`git grep -E "import triton|from triton|@triton" src/` 为 0 命中。包保留兼容模块名和能力查询字段。旧 DSL 导出工具默认写入 `build/legacy`，不参与构建。

## 构建与 ABI

两轮分别执行 `make -C ascendc clean` 和 `make -C ascendc -j14 check-vector install`，每轮保存库再用 `cmp` 比较。两份文件及包内安装副本的 SHA-256 均为
`88f3da88cbe339a601d7f5ee6e0a26d1c547b77f2ee92cd38fe81c5a9e3bbd9e`。

| 检查 | 结果 |
| --- | --- |
| 动态符号 | 195 个 launch 和 195 个 ABI，清单逐项一致，无重复、缺失或 cannbot 符号及动态依赖 |
| ABI | 195 个 JSON 全部可解析。原 156 个返回值与基线动态库直接比较，逐字节一致。新增 Attention 14、推测解码 16、Engram/MoE 9 |
| 防回归 | `make check` 校验从基线源码提取的 156 项原始字节 SHA-256。临时副本篡改首项指纹后准确拒绝 `dsv41_draft_fc_context_aic28_v1` |
| 设备 ELF | 38 个对象及整库内嵌的 76 个设备 ELF 全部通过 `ZERO_RODATA_OK`。另查 9 个向量设备对象的 SIMD/SIMT 入口 |
| CPU / ABI | `CXX=clang++ python -m pytest --ignore=tests/npu` 通过 265 项，模拟 NPU 随机种子警告 25 条。相对基线新增或修改的 54 个 Python 文件通过 Ruff |
| 独立运行 | `tests/npu/aot_only.py` 屏蔽 triton 与 cannbotdsl，QLI、Track F 绑定及 LMHead 实卡冒烟通过。另在导入 torch 前拦截 Triton，195/195 绑定成功 |

## TP8 合流复核

基线库 SHA-256 为 `e7a530847b48303dd51530857aa64794d0d11761c53cb5e2e190db598e738d8b`。6 个单层核和 7 个 Track F 变体的被测输出均为 0 字节差异。36 AIC 变体仅核对编译和 ABI。下表为设备事件配对中位差，单位 µs，负值代表统一库更快。

| Track F | 4 对 × 10 次 | 20 对 × 80 次 |
| --- | ---: | ---: |
| Head 32 | −0.771 | +12.867 |
| Head 28 | −17.711 | −13.599 |
| Tail 32 | +2.821 | −20.859 |
| Tail 28 | −18.843 | −18.114 |
| Draft 32 | −2.970 | −3.608 |
| Draft 28 | −20.985 | −30.983 |
| M1 20 层 32 | −99.424 | −74.788 |

单层核使用 split 布局、8 对 × 20 次，六项配对中位差为 −8.332 至 −4.037 µs。Track F 两轮精度均通过，Head 32 和 Tail 32 的差值方向随轮次变化。本轮支持合流精度结论，未复现所有变体同时零退化。

```sh
export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH"
NEW="$PWD/src/dsv41_kernels/libdsv41_ascendc_aot.so"
python tests/npu/aot_only.py
torchrun --standalone --nproc-per-node=8 tests/npu/b3b_tp8.py "$GOLD" "$NEW" /tmp/layers.json --pairs 8 --repeats 20
TASK_QUEUE_ENABLE=0 torchrun --standalone --nproc-per-node=8 tests/npu/aot_track_f.py \
  --interleave --gold-library "$GOLD" --grids 32 28 --device-events --samples 20 --replays 80
```

## vLLM TP8

PR #27451 的 `ec69c4bf0` 隔离副本与 Git 归档核对，Python 源码仅 `low_latency/fused_layer.py:377` 有以下差异。原版捕图时全局延迟 LMHead 标志会让中间层提前折叠，后续 Engram 需要三维输入却收到二维。隔离补丁仅使用逐层标志，四组布尔组合均通过，原 PR 工作树未改。

```diff
-        if getattr(state, "defer_tail_lmhead", False) or getattr(state, "fuse_tail_post_collapse", False):
+        if getattr(state, "fuse_tail_post_collapse", False):
```

vLLM `4cc0dd4`，DeepSeek-V4.1-Flash-1214，TP8，`decode_backend=latency_specialized`，DSpark 5 候选，FULL_DECODE_ONLY，同步调度，最大批量 1，上下文 4096，预填充分块 128，显存利用率 0.82。显式指定 `deepseek_v4_fp8`，设置 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:False`。服务仅监听回环地址。八个 worker 的进程映射均指向本轮安装的库。

| 请求 | 解码上界 | 八个 rank | HTTP |
| --- | ---: | --- | --- |
| 507 输入 token | 513 | 主图，`use_short=False` | 200，生成 2 个 token |
| 506 输入 token | 512 | 短图，`use_short=True` | 200，生成 2 个 token |
| 聊天询问 2 + 3 | 24 | 短图上界返回 24 | 200，答案 `5` |

目标 6 行、草稿 5 行均已观测。复用上轮缓存副本后，健康检查耗时 561.23 秒，其中捕图 334–335 秒。运行期间 DSL 缓存新增 9 份动态库，vLLM 框架仍加载 Triton。统一库的独立运行结论不涵盖框架和所有未覆盖规格。同步调度的独立请求也未验证上轮默认调度连续跨图时在 519 停滞的问题。

服务日志 0 条 ERROR，退出码 0。保留可选 torchcodec 缺失、Event 无法序列化导致部分编译缓存保存失败、退出时 Python 资源跟踪器报告信号量和共享内存清理的警告。停服后 `npu-smi info` 确认 8 卡均无进程，租约 `lease-005f435a21ed` 已释放。原始日志、启动参数、逐 rank 记录及补丁存放在本机 `%TEMP%/astra_final8_41eb_evidence.tgz`，未入库。
