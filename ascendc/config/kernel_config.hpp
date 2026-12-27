#pragma once

#include <cstdint>

namespace dsv41 {

namespace config {

// Only fields consumed by the TP8 Verify schedule are decoded here.
// The packed word also carries options for other topologies.
struct VerifyMode {
    static constexpr uint32_t word = 0x7fdcc811;
    static constexpr bool bypass_qkv = word & (1u << 2);
    static constexpr bool per_layer = word & (1u << 4);
    static constexpr unsigned routed_inter = (word & (1u << 8)) ? 1152 : 2304;
    static constexpr bool fast_gate = word & (1u << 17);
    static constexpr bool prev_s6_gather = word & (1u << 23);
    static constexpr bool nz_weights = word & (1u << 24);
    static constexpr bool fast_mla = word & (1u << 25);
    static constexpr bool nz_bf16 = word & (1u << 27);
    static constexpr bool dense_no_allocate = word & (1u << 28);
    static constexpr bool routed_no_allocate = word & (1u << 29);
    static constexpr bool emit_final_fp8 = word & (1u << 30);
    static_assert(per_layer && !bypass_qkv && nz_weights && emit_final_fp8);
};

}  // namespace config

enum class Pass { Verify, Draft };

inline constexpr unsigned kHiddenSize = 5120;
inline constexpr unsigned kVerifyRowsPerSeq = 6;
inline constexpr unsigned kDraftRowsPerSeq = 5;

// Only the multi-request TP8 presets have a matching wire contract here.
template <unsigned BS, unsigned Cores, Pass Mode = Pass::Verify>
struct KernelPolicy {
    static_assert(BS >= 2 && BS <= 4, "multi-request bucket must be 2..4");
    static_assert(Cores == 32, "only 32-core schedules audited");
    static constexpr unsigned batch = BS;
    static constexpr unsigned cores = Cores;
    static constexpr unsigned ranks = 8;
    static constexpr bool verify = Mode == Pass::Verify;
    static constexpr unsigned rows_per_request = verify ? kVerifyRowsPerSeq : kDraftRowsPerSeq;
    static constexpr unsigned rows = BS * rows_per_request;

    // Live rows only. For two requests the slot is a single boundary comparison.
    static constexpr unsigned request_for_row(unsigned row) {
        if constexpr (verify && BS == 2) return row >= rows_per_request;
        return row / rows_per_request;
    }
    static constexpr unsigned row_stride = 32;
    static constexpr bool wide_mask = BS >= 3;
    // Verify v1.0 packed CA control word consumed by the resident kernel.
    static constexpr int ca_mode = config::VerifyMode::word;
    static constexpr unsigned bm = rows <= 16 ? 16 : 32;
    // Manifest max_act is three experts per Draft row. The legacy host
    // allocation reserves four per row; preserve both meanings.
    static constexpr unsigned expert_capacity = rows * (verify ? 6 : 4);
    static constexpr unsigned max_active = rows * (verify ? 6 : 3);
    static_assert(max_active <= expert_capacity);
    static constexpr unsigned stripe_columns = 128;
    static_assert(kHiddenSize % stripe_columns == 0);
    static constexpr unsigned stripes = kHiddenSize / stripe_columns;
    static constexpr unsigned stripe_bytes = rows * stripe_columns * sizeof(uint16_t);
    // Both passes reserve the Verify wire packet: E4M3 payload + eight FP32 scales.
    static constexpr unsigned kFp8ElementsPerSeq = kVerifyRowsPerSeq * stripe_columns;
    static constexpr unsigned kFp8ScalesPerSeq = 8;
    static constexpr unsigned kFp8PacketBytes = kFp8ElementsPerSeq + kFp8ScalesPerSeq * sizeof(float);
    static constexpr unsigned kFp8SlotBytes = 1024;
    static constexpr unsigned fp8_stripe_bytes = BS * kFp8PacketBytes;
    static constexpr unsigned fp8_peer_stride = BS * kFp8SlotBytes;
    static constexpr bool owner_reduce_scatter = verify && BS >= 3;
    static constexpr bool prefetch_ca_qk = verify && BS == 4;
    static constexpr unsigned phases = 9;
    static constexpr unsigned layers = 40;
    // First two layers have no CA. Three six-layer groups precede five four-layer groups.
    static constexpr unsigned phase_start(unsigned phase) {
        return phase == 0 ? 0 : phase < 4 ? 2 + (phase - 1) * 6 : 20 + (phase - 4) * 4;
    }
    // Positions and slot validity are immutable during a launch. Only
    // layer 20 changes the CA stride. Wider buckets refresh at every phase.
    static constexpr unsigned unit_stride_layer = phase_start(4);
    static constexpr int position_stride(unsigned layer) {
        return layer < unit_stride_layer ? 2 : 1;
    }
    static constexpr bool refresh_linear_slots(unsigned first_layer) {
        return !verify || BS != 2 || first_layer == 0 || first_layer == unit_stride_layer;
    }

    static constexpr bool stage_kv = false;  // The released TP8 path loads KV in MLA.
    static constexpr unsigned qkv_a_panels = verify && bm == 32 ? 2 : 5;
};

using PresetBS4Verify32C = KernelPolicy<4, 32>;
using PresetBS4Draft32C = KernelPolicy<4, 32, Pass::Draft>;

}  // namespace dsv41
