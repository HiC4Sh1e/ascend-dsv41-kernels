#pragma once

#include <cstddef>
#include <cstdint>

namespace dsv41::abi {

// Resident TP8 only. Fused-group descriptors have different strides.
enum class DescCol : unsigned {
    WQKVA_Q = 0,
    WQKVA_SF = 1,
    Q_NORM_W = 2,
    KV_NORM_W = 3,
    WQB_Q = 4,
    WQB_SF = 5,
    ATTN_SINK = 6,
    KV_SWA = 7,
    WOA_Q = 8,
    WOA_SF = 9,
    WOB_Q = 10,
    WOB_SF = 11,
    ATTN_FN_PACK = 12,
    ATTN_HC_SCALE = 13,
    ATTN_HC_BASE = 14,
    FFN_NORM_W = 15,
    W_GATE_Q = 16,
    W_GATE_SF = 17,
    GATE_BIAS = 18,
    W13_Q = 19,
    W13_SF = 20,
    W2_Q = 21,
    W2_SF = 22,
    WS13_Q = 23,
    WS13_SF = 24,
    WS2_Q = 25,
    WS2_SF = 26,
    FFN_FN_PACK = 27,
    FFN_HC_SCALE = 28,
    FFN_HC_BASE = 29,
    NEXT_NORM_W = 30,
    KV_CA_PACKED = 31,
    KV_CA_SRC = 32,
    CA_IDX_PTR = 33,
    LAYER_FLAGS = 34,
    AUX_DESC_PTR = 35,
    COUNT
};

enum class RequestCol : unsigned {
    RINGS = 0,
    CA_PLANE = 1,  // four addresses
    CA_INDEX = 5,  // eight addresses
    CA_ADDRESS = 13,
    CURSOR = 14,
    SEED = 15,
    COUNT
};

template <typename Column>
struct Descriptor {
    uint64_t words[static_cast<unsigned>(Column::COUNT)];
    constexpr uint64_t& operator[](Column col) { return words[static_cast<unsigned>(col)]; }
    constexpr uint64_t operator[](Column col) const { return words[static_cast<unsigned>(col)]; }
};

using LayerDesc = Descriptor<DescCol>;
using RequestDesc = Descriptor<RequestCol>;
inline constexpr uint64_t ring_stride_bytes = 43ull * 134 * 512 * sizeof(uint16_t);

// Serialize GM addresses as 64-bit words, independent of host pointer types.
struct ResidentArgs {
    uint64_t peer_ptrs;
    uint64_t local_base;
    uint64_t slot_wo_base;
    uint64_t slot_moe_base;
    uint64_t descs;
    uint64_t x_q;
    uint64_t x_sf;
    uint64_t res_gm;
    uint64_t coeff_a;
    uint64_t coeff_b;
    uint64_t cos_int;
    uint64_t sin_int;
    uint64_t positions;
    uint64_t cos_sin_half;
    uint64_t qkv_sq;
    uint64_t qkv_mid_q;
    uint64_t qkv_mid_sf;
    uint64_t kv_out;
    uint64_t q_out;
    uint64_t mla_p_stage;
    uint64_t mla_part_o;
    uint64_t mla_part_ml;
    uint64_t mla_out_q;
    uint64_t mla_out_sf;
    uint64_t wo_mid_q;
    uint64_t wo_mid_sf;
    uint64_t gate_logits;
    uint64_t topk_ids;
    uint64_t topk_w;
    uint64_t act_ids;
    uint64_t act_weights;
    uint64_t act_count;
    uint64_t moe_mid_q;
    uint64_t moe_mid_sf;
    uint64_t r_packed;
    uint64_t scratch_fn_a;
    uint64_t scratch_fn_b;
    uint64_t scratch_sq_a;
    uint64_t scratch_sq_b;
    uint64_t first_kv_ca;
    uint64_t first_ca_idx;
    int32_t n_layers;
    int32_t M;
    int32_t ca_mode;
    int32_t E;
    int32_t topk;
    int32_t e_start;
    int32_t e_end;
    int32_t max_act;
    int32_t shared_inter;
    int32_t my_rank;
    int32_t num_ranks;
};

struct HeadArgs {
    uint64_t head_q, head_sf, head_slot;
    uint64_t head_pv, head_pi, head_ag;
    uint64_t taps, main_q, main_sf, main_x, main_xsf, main_ag;
    uint64_t mk_slot, embed, mk_head, seed, mk_pv, mk_pi, scratch, tokens;
    int32_t vocab_start, valid, vocab, reserved;
};

struct BS4Extra {
    uint64_t bs4_req_desc_ptr;
    uint64_t seq_ring_stride_b;
    uint64_t ca_packets_bs;
    uint64_t eng_packets_bs;
    uint64_t slot_valid_ptr;
    uint64_t seq_confirmed_ptr;
    uint64_t seq_draft_first_ptr;
    uint64_t seq_positions_ptr;
    int32_t  bs_max;
    int32_t  active_bs;
    uint32_t bs4_flags;
    int32_t  reserved;
};

struct LaunchDesc {
    ResidentArgs resident;
    HeadArgs head;
    BS4Extra bs4;
};

static_assert(sizeof(LayerDesc) == 288 && alignof(LayerDesc) == 8);
static_assert(sizeof(RequestDesc) == 128 && alignof(RequestDesc) == 8);
static_assert(static_cast<unsigned>(DescCol::KV_CA_PACKED) == 31);
static_assert(sizeof(ResidentArgs) == 376 && offsetof(ResidentArgs, n_layers) == 328);
static_assert(sizeof(HeadArgs) == 176 && offsetof(HeadArgs, vocab_start) == 160);
static_assert(sizeof(BS4Extra) == 80 && offsetof(BS4Extra, bs_max) == 64);
static_assert(offsetof(BS4Extra, bs4_flags) == 72);
static_assert(offsetof(LaunchDesc, head) == 376 && offsetof(LaunchDesc, bs4) == 552);
static_assert(sizeof(LaunchDesc) == 632 && alignof(LaunchDesc) == 8);

}  // namespace dsv41::abi
