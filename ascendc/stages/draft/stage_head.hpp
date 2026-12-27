#pragma once

#include "layer.hpp"
#include "detail/head.hpp"

namespace dsv41::draft {

// Join both pipelines before projecting the final twenty rows to the local vocabulary shard.
__aicore__ __forceinline__ void Run::head() {
    head_join();
    project_logits(x_q, reinterpret_cast<__gm__ int16_t *>(x_sf), reinterpret_cast<__gm__ uint8_t *>(ext.head_q),
                   reinterpret_cast<__gm__ int16_t *>(ext.head_sf), reinterpret_cast<__gm__ int32_t *>(ext.tokens), M);
}

} // namespace dsv41::draft
