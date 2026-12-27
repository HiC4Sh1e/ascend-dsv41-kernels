#pragma once

#include "kernel_config.hpp"

namespace dsv41::config {

// Draft v4 is a BS=4, 1M SWA overlay. Smaller buckets use their existing objects.
struct Draft {
    using Shape = PresetBS4Draft32C;
    static constexpr unsigned layers = 3;
    static constexpr unsigned topk = 3;
    static constexpr unsigned experts = 128;
    static constexpr unsigned history = 128;
    static constexpr unsigned max_position = 1064955;
    // Each TP rank gets four or five 64-column tiles according to expert
    // parity. Reserve the larger pitch for each expert before shared work.
    static constexpr unsigned tile_columns = 64;
    static constexpr unsigned max_rank_tiles = 5;
    static constexpr unsigned routed_pitch = max_rank_tiles * tile_columns;
    static constexpr unsigned ca_mode = 0x795c8802;
    static constexpr bool packed_rope = ca_mode & (1u << 11);
    static constexpr bool fast_gate = ca_mode & (1u << 17);
    static constexpr bool nz_weights = ca_mode & (1u << 24);
    static constexpr bool nz_bf16 = ca_mode & (1u << 27);
    static constexpr bool no_allocate = ca_mode & (1u << 28);
    static constexpr bool routed_no_allocate = ca_mode & (1u << 29);
    static constexpr bool emit_fp8 = ca_mode & (1u << 30);
    static_assert(packed_rope && !fast_gate && nz_weights && nz_bf16);
    static_assert(no_allocate && routed_no_allocate && emit_fp8);
    static_assert(Shape::rows == 20 && Shape::max_active == topk * Shape::rows);
    static_assert(Shape::bm == 32 && Shape::cores == 32 && Shape::ranks == 8);
};

}  // namespace dsv41::config
