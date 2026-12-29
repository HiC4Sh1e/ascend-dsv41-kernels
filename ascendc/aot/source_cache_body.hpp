// SPDX-License-Identifier: Apache-2.0
#include "detail/qkv.hpp"
#include "detail/source_cache.hpp"
#include "detail/source_consumer.hpp"

namespace dsv41::attention::source {
using namespace detail;

template<int Stride, int Ratio, bool Reorder>
__global__ __aicore__ __schedmode__(1)
void projectAndPublish(Qkv q, CacheArgs a, Reindex index) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    init();
    project<Stride, true>(q);
    publishCache<Ratio>(a);
    if constexpr (Reorder) {
        static_assert(Ratio == 2);
        gridBarrier();
        reindex<Ratio>(index);
    }
}

template<int Stride, int Ratio, bool Reorder = false>
inline void launch(void* stream, Qkv q, CacheArgs a, Reindex index = {}) noexcept {
    projectAndPublish<Stride, Ratio, Reorder><<<32, 0, static_cast<aclrtStream>(stream)>>>(q, a, index);
}
}  // namespace dsv41::attention::source

using dsv41::attention::source::launch;
