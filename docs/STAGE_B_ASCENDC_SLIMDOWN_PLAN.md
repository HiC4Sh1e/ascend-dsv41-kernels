# 阶段 B · AscendC 模板归并蓝图

基线为 `91ca706616d5821f5e687f65ed3c41473d396600`。阶段 B 只规划替换 `generated/`，A3 新增的 9 对导出独立计账。**零退化与压减 90% 是验收条件，尚未取得设备实测结果。**

## 基线与预算

按 Git blob 的 `splitlines()` 统计，`ascendc/generated/*.asc` 有 156 份、760,035 行、39,493,670 字节。`ascendc/` 整树有 225 个跟踪文件、776,818 行、40,184,889 字节。任务中 775,601 行的口径在这个提交上未复现。复核可在仓库根目录运行

```python
from pathlib import PurePosixPath
from subprocess import check_output

base = "91ca706"
paths = check_output(["git", "ls-tree", "-r", "--name-only", base, "ascendc"], text=True).splitlines()
blobs = {p: check_output(["git", "show", f"{base}:{p}"]) for p in paths}
for group in (paths, [p for p in paths if PurePosixPath(p).match("ascendc/generated/*.asc")]):
    print(len(group), sum(len(blobs[p].splitlines()) for p in group), sum(len(blobs[p]) for p in group))
```

整树双上限为 **77,681 行、4,018,488 字节**。保留旧非生成代码的 16,783 行、691,219 字节，新增和替换合计最多 60,898 行、3,327,269 字节，包含 A3、清单、导出胶水、工具和头文件。给设备实现 48,000 行、2.6 MB，ABI 与构建 6,000 行、0.35 MB，A3 与余量 6,898 行、0.377 MB。每波按整树实数重算，禁止移动副本到别处、压行或打包源码冲抵。目标只约束源码体积，实例化后的机器码单独审计。

## 逐族清单

每行给出文件 stem 的穷举展开。`A` 为 `aic{28,32,36}`，`I` 为 `{i32,i64}`，`S` 为 `{s6,s32}`，`T` 为 `{t5,t6}`，`B` 为 `{b56,b64,b72}`，`ε` 为空串，花括号取笛卡尔积。ABI 列按该族 `_abi` 返回的 JSON 原文去重。Grid 为实读的 `<<<blocks` 集合，禁止由 AIC 后缀推断。右侧数量指实现模板数，所有入口单独保留。

| 波次 | stem | 文件 → 模板 | 行 | ABI | Grid | 实现与特化轴 |
|---|---|---:|---:|---:|---|---|
| 1 | `markov_{local,sharded}_I_A` | 12 → 1 | 23,234 | 4 | 28/32/36 | Markov，分片、索引宽度、配额 |
| 1 | `verify_fused_I_{plain,staged}_{ring,tagged}_A` | 24 → 1 | 73,076 | 4 | 56/64/72 | Verify，缓存阶段、同步协议、索引、配额 |
| 1 | `verify_resolve_t6` | 1 → 1 | 2,140 | 1 | 16 | Resolve，独立尾处理 |
| 1 | `swa_ctx3_I` | 2 → 1 | 2,095 | 2 | 18 | SwaContext，索引宽度 |
| 2 | `mix_{t5,t6,t6_aux,t6_aux_greedy,t6_greedy}_A` | 15 → 1 | 41,302 | 5 | 28/32/36 | LMHead，合法的五种输出策略 |
| 2 | `hc_boot_{t5_m2,t6_m1,t6_m3}_I`, `hc_gate_{nopost,post}_A`, `hc_pre_T` | 14 → 3 | 22,353 | 9 | 43/56/64/72 | Boot、Gate、Pre |
| 2 | `draft_{fc,m10}_context_A` | 6 → 1 | 6,855 | 2 | 24/32 | DraftContext，投影策略 |
| 2 | `dspark_{m9_tail,tail_post}_T` | 4 → 1 | 3,508 | 4 | 50/60 | DraftTail，尾处理策略和行数 |
| 2 | `engram_{m10_quant,m10_wkv_nd,post_mx,wkv}` | 4 → 2 | 2,938 | 3 | 25/36/60 | Quant、Wkv，布局与 post |
| 2 | `mxfp8_lin_{15360,5120}_A` | 6 → 1 | 4,340 | 2 | 24/32/60 | Linear，宽度、配额 |
| 3 | `prefill_{cube_down,cube_up,vec_gate,vec_x}_A` | 12 → 2 | 18,879 | 4 | 28/32/36/56/64/72 | PrefillCube、PrefillVector |
| 3 | `local_fp4_{draft,target}_A` | 6 → 1 | 38,994 | 2 | 28/32/36 | LocalFp4，路由、切片策略 |
| 3 | `ubmem_{all_gather,all_reduce}`, `ubmem_{large,r18,zb}_ag_2d_B`, `ubmem_opt62_{12x768,6x3200,6x640,6x768}` | 15 → 2 | 14,290 | 6 | 40/48/56/64/72 | Gather、Reduce，拓扑和搬运粒度 |
| 3 | `opt65_ag` | 1 → 1 | 683 | 1 | 8 | 独立小网格 Gather，先保留同步边界 |
| 4 | `qli_cp8_{c1,c2}_A` | 6 → 1 | 35,356 | 2 | 28/32/36 | Qli，C1/C2 所有权 |
| 4 | `qkv_prelude_idx_S` | 2 → 1 | 4,558 | 2 | 32 | QkvPrelude，序列桶 |
| 4 | `src_cache_{c1_folded,c2_plain,c2_reidx}_S`, `src_consumer_c1_S_aic32`, `src_l20_short_S` | 10 → 3 | 39,840 | 10 | 32 | Cache、Consumer、L20 |
| 5 | `layer_{c1_short,l0_swa_bnd,l1_swa_s32,l1_swa_s6,mla_only_bnd,mla_only_cont}` | 6 → 1 | 158,145 | 4 | 32 | Layer，窗口、边界、注意力阶段 |
| 5 | `track_f_{draft,head,tail}{ε,_aic28,_aic36}`, `track_f_m1_20l` | 10 → 2 | 267,449 | 3 | 28/32/36 | TrackGroup、Track20，组合 Layer stages |

先用波 1 校准索引、同步和特化方法。波 2 验证跨算子复用，波 3 隔离集体通信与专家切片，波 4 冻结缓存所有权，再上波 5。最后 16 份占 425,594 行，约 56.0%，应从第一波起做只读指令与同步盘点。只有前四波的共用部件验过才切换这 16 个入口。

## 从符号反向建模

1. 冻结基线库、`dsv41_ascendc_aot.h` 和 156 条 manifest。每条记录源 stem、精确 C 符号、`_abi` 字节串、完整有序 C 参数、动态 size/stride 展平位置、NZ、grid、AIC/AIV 模式、同步站点和测试向量。`track_f_{draft,head,tail}` 与 `track_f_m1_20l` 的无后缀 stem 都导出带 `_aic32` 的名称。以源声明及 `nm -D` 双向比对，捕获这四个例外。
2. 先抽重复序言、张量描述和 DMA 原语。按数据依赖切出 Load、Compute、Epilogue、Collective，保留搬运顺序、事件编号、环形缓冲生命周期和 BF16 截断点。`memory/` 按 `Policy` 推导 UB、L1、Direct-UB 地址，用 `static_assert` 验容量、对齐与重叠。`stages/` 只接收命名视图和调度参数。`kernels/` 只选择合法 preset、入口 grid 与 stream。
3. 每个合法组合仅在一个翻译单元中显式实例化，其他单元使用 `extern template`。模板与设备实现隐藏可见性。ABI 生成器只发出薄 C 包装和固定 JSON，不生成设备算法。示意中的 `Args` 为包装层按原扁平 ABI 装配的设备参数，外部调用仍传原参数列表。

```cpp
using V32 = VerifyPolicy<int32_t, Staged, Tagged, 32>;
template<class P>
struct Verify {
    static constexpr int blocks = 2 * P::aic;
    __aicore__ static inline void run(Args args) {
        auto tile = Layout<P>::bind(args);
        if constexpr (P::staged) StageInputs<P>::run(tile);
        VerifyRows<P>::run(tile);
        P::Sync::publish(tile);
    }
};
template struct Verify<V32>;
template<class P>
__vector__ __global__ __aicore__ void verify_entry(Args args) {
    Verify<P>::run(args);
}
```

   该组合的 C 包装用 `verify_entry<V32><<<64, 0, stream>>>`，保留 `dsv41_verify_fused_i32_staged_tagged_aic32_v1` 和对应 `_abi`。模板参数在编译期消除路径，不在热循环读运行时开关。不同 ABI 用各自 typed packer，禁止靠 reinterpret 共用不兼容布局。

4. 构建从“一个文件一对符号”迁到“每条 manifest 一对符号”。`Makefile`、`standalone.public_header`、`audit.py`、`tests/test_ascendc.py` 同波迁移。每次从 legacy 源列表移除已接管的条目再链接，重复、缺失、额外导出均失败。旧 312 个函数与新增 A3 18 个函数分集合校验。相同数量不能证明兼容。

## 每波放行与退回

- 对固定 CANN 9.3、dav-3510、编译参数和配额，双库独立加载。逐符号比 JSON 原文、C 头原型、stream 转发、shape/stride/NZ 拒绝行为和图回放。对 28/32/36 配额分别核对实际 grid。检查 `readelf -d` 与 `nm -D` 无 cannbot，设备 ELF 无非空 rodata，MIX AIC 正文 ≤16,384 B，保留反汇编、寄存器、spill、同步站点差异。
- 同输入比较输出、原地写回、scratch 边界和通信结果。阶段 B 要求逐位相同。覆盖重复专家、尾组、空请求、跨卡分片边界、各合法桶、全图 capture/replay。通信与 Track 组合必须在八卡验收。每次用卡先查 `npu-smi` 八卡空闲，结束释放。
- 每个入口、桶和端到端路径分别预热，交替 AB/BA，记录每对 event 原始时长、配对差的中位数与 p95。每档中位差 ≤0 µs 且尾延迟不升才放行，噪声无法区分时追加配对，不能拿跨桶平均抵消退化。保留基线库与 commit，失败按 manifest 单项切回旧实现，禁止双注册。所有 156 项通过后才移除最后的旧源并重算预算。
