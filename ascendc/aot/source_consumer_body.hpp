// SPDX-License-Identifier: Apache-2.0
#include "detail/qkv.hpp"
#include "detail/source_cache.hpp"
#include "detail/source_consumer.hpp"

namespace dsv41::attention::detail {
struct ShortPlan {
    __gm__ void *positions, *used, *indices, *lengths, *blocks, *counts, *plan;
};

__simd_vf__ inline void clearPlan(__ubuf__ int* dst) {
    vector_int32_t zero;
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(zero, 0, all);
    asc_storealign(dst, zero, all);
    asc_storealign(dst + 64, zero, all);
}

// L20 has a host-proven short prefix. Six workers publish token IDs,
// four more per row publish candidate blocks, and eight clear the plan.
__aicore__ inline void publishShort(const ShortPlan& p) {
    using namespace consumer;
    constexpr int chunks = Candidates / Top;
    constexpr int firstPlan = Rows * (chunks + 1);
    constexpr int planWords = 1024;
    constexpr int stripe = 128;
    int worker = block_idx * 2 + asc_get_sub_block_id();
    if (worker < firstPlan) {
        int row = worker < Rows ? worker : (worker - Rows) / chunks;
        int visible = positive(global(p.used)[0] - Rows + row + 1);
        int count = ceilDiv(visible, TokensPerBlock);
        if (worker < Rows) {
            int limit = positive(smaller(visible, int(global<int64_t>(p.positions)[row] + 1)));
            publishSequence(p.indices, row, 0, limit);
            asc_store_dev(global(p.lengths) + row, limit);
            asc_store_dev(global(p.counts) + row, count);
        } else {
            int chunk = worker - Rows;
            publishSequence(p.blocks, chunk, chunk % chunks * Top, count);
        }
    } else if (worker < firstPlan + planWords / stripe) {
        auto zeros = local<int>(0);
        clearPlan(zeros);
        fence<PIPE_V, PIPE_MTE3>();
        write(global(p.plan) + (worker - firstPlan) * stripe, zeros, stripe * sizeof(int));
    }
    asc_sync_pipe(PIPE_MTE3);
}

template<int Stride>
__global__ __aicore__ __schedmode__(1) void l20Short(Qkv q, CacheArgs cacheArgs, ShortPlan plan) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    init();
    project<Stride, true>(q);
    publishCache<1, false>(cacheArgs);
    if ASCEND_IS_AIV { publishShort(plan); }
}

template<int Stride>
__global__ __aicore__ __schedmode__(1) void sourceConsumer(Qkv q, Reindex index) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    init();
    if (*consumer::global(index.used) <= consumer::Top) {
        // The whole prefix fits, so no index projection or ranking is needed.
        project<Stride, false>(q);
        asc_sync();
    } else {
        project<Stride, true>(q);
        gridBarrier();
    }
    reindex<1>(index);
}
}  // namespace dsv41::attention::detail

using namespace dsv41::attention::detail;
