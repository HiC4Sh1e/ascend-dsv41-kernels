#pragma once

#include "device.hpp"
#include "route.hpp"

namespace dsv41::draft {

// Run spans the full launch. Layer binds only the current descriptor and its derived views.
static constexpr int32_t M = Shape::rows, E = Policy::experts, topk = Policy::topk, max_act = Shape::max_active,
                         n_layers = Policy::layers;
static constexpr bool nz_weights = Policy::nz_weights, nz_bf16 = Policy::nz_bf16;
constexpr uint32_t n_gate_blocks = static_cast<uint32_t>(E) / 32u; // 4 for MTP E=128
struct Run {
    const abi::ResidentArgs &args;
    const abi::HeadArgs &ext;
    const abi::BS4Extra &bs4;
    const uint32_t bid;
    int32_t bs_valid[Shape::batch];
    int32_t bs_first_prop[Shape::batch];
    uint64_t bs_rings_base[Shape::batch];
    __gm__ bfloat16_t *prev_ffn_fn_pack = nullptr;
    __gm__ float *prev_ffn_scale = nullptr;
    __gm__ float *prev_ffn_base = nullptr;
    int32_t reg_local_epoch = 0;
    static constexpr uint32_t history = Policy::history;
    static constexpr uint32_t visible = history + kDraftRowsPerSeq;
    __gm__ const uint64_t *peer_ptrs = reinterpret_cast<__gm__ const uint64_t *>(args.peer_ptrs);
    uint64_t local_base = args.local_base;
    uint64_t slot_wo_base = args.slot_wo_base;
    uint64_t slot_moe_base = args.slot_moe_base;
    __gm__ LayerDesc *descs = reinterpret_cast<__gm__ LayerDesc *>(args.descs);
    __gm__ uint8_t *x_q = reinterpret_cast<__gm__ uint8_t *>(args.x_q);
    __gm__ uint16_t *x_sf = reinterpret_cast<__gm__ uint16_t *>(args.x_sf);
    __gm__ bfloat16_t *res_gm = reinterpret_cast<__gm__ bfloat16_t *>(args.res_gm);
    __gm__ float *coeff_a = reinterpret_cast<__gm__ float *>(args.coeff_a);
    __gm__ float *coeff_b = reinterpret_cast<__gm__ float *>(args.coeff_b);
    __gm__ float *cos_int = reinterpret_cast<__gm__ float *>(args.cos_int);
    __gm__ float *sin_int = reinterpret_cast<__gm__ float *>(args.sin_int);
    __gm__ int32_t *positions = reinterpret_cast<__gm__ int32_t *>(args.positions);
    __gm__ float *cos_sin_half = reinterpret_cast<__gm__ float *>(args.cos_sin_half);
    __gm__ float *qkv_sq = reinterpret_cast<__gm__ float *>(args.qkv_sq);
    __gm__ uint8_t *qkv_mid_q = reinterpret_cast<__gm__ uint8_t *>(args.qkv_mid_q);
    __gm__ int16_t *qkv_mid_sf = reinterpret_cast<__gm__ int16_t *>(args.qkv_mid_sf);
    __gm__ bfloat16_t *q_out = reinterpret_cast<__gm__ bfloat16_t *>(args.q_out);
    __gm__ float *mla_part_o = reinterpret_cast<__gm__ float *>(args.mla_part_o);
    __gm__ float *mla_part_ml = reinterpret_cast<__gm__ float *>(args.mla_part_ml);
    __gm__ uint8_t *mla_out_q = reinterpret_cast<__gm__ uint8_t *>(args.mla_out_q);
    __gm__ int16_t *mla_out_sf = reinterpret_cast<__gm__ int16_t *>(args.mla_out_sf);
    __gm__ uint8_t *wo_mid_q = reinterpret_cast<__gm__ uint8_t *>(args.wo_mid_q);
    __gm__ int16_t *wo_mid_sf = reinterpret_cast<__gm__ int16_t *>(args.wo_mid_sf);
    __gm__ float *gate_logits = reinterpret_cast<__gm__ float *>(args.gate_logits);
    __gm__ int32_t *topk_ids = reinterpret_cast<__gm__ int32_t *>(args.topk_ids);
    __gm__ float *topk_w = reinterpret_cast<__gm__ float *>(args.topk_w);
    __gm__ int32_t *act_count = reinterpret_cast<__gm__ int32_t *>(args.act_count);
    __gm__ uint8_t *moe_mid_q = reinterpret_cast<__gm__ uint8_t *>(args.moe_mid_q);
    __gm__ int16_t *moe_mid_sf = reinterpret_cast<__gm__ int16_t *>(args.moe_mid_sf);
    __gm__ bfloat16_t *r_packed = reinterpret_cast<__gm__ bfloat16_t *>(args.r_packed);
    __gm__ float *scratch_fn_a = reinterpret_cast<__gm__ float *>(args.scratch_fn_a);
    __gm__ float *scratch_fn_b = reinterpret_cast<__gm__ float *>(args.scratch_fn_b);
    __gm__ float *scratch_sq_a = reinterpret_cast<__gm__ float *>(args.scratch_sq_a);
    __gm__ float *scratch_sq_b = reinterpret_cast<__gm__ float *>(args.scratch_sq_b);
    int32_t shared_inter = args.shared_inter;
    int32_t my_rank = args.my_rank;
    const uint32_t n_shared_tiles = static_cast<uint32_t>(shared_inter) / 64u;
    const uint32_t my_shared_tiles = (bid >= kFirstSharedBlock && (bid - kFirstSharedBlock) < n_shared_tiles)
                                         ? (1u + ((bid - kFirstSharedBlock + 4u < n_shared_tiles) ? 1u : 0u))
                                         : 0u;
    const int32_t has_shared = (shared_inter > 0) ? 1 : 0;
    const uint64_t mid_q_routed_bytes = static_cast<uint64_t>(max_act) * M * Policy::routed_pitch;
    const uint64_t mid_sf_routed_elems = static_cast<uint64_t>(max_act) * Policy::max_rank_tiles * Shape::bm;
    __aicore__ __forceinline__ void seed();
    __aicore__ __forceinline__ void head();
};

struct Layer {
    Run &run;
    int32_t li;
    const __gm__ LayerDesc &d = run.descs[li];
    __gm__ uint8_t *wqkva_q = reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(DescCol::WQKVA_Q)]);
    __gm__ int16_t *wqkva_sf = reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(DescCol::WQKVA_SF)]);
    __gm__ bfloat16_t *q_norm_w =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(DescCol::Q_NORM_W)]);
    __gm__ bfloat16_t *kv_norm_w =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(DescCol::KV_NORM_W)]);
    __gm__ uint8_t *wqb_q = reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(DescCol::WQB_Q)]);
    __gm__ int16_t *wqb_sf = reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(DescCol::WQB_SF)]);
    __gm__ float *attn_sink = reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(DescCol::ATTN_SINK)]);
    __gm__ bfloat16_t *kv_swa = reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(DescCol::KV_SWA)]);
    __gm__ bfloat16_t *kv_out = kv_swa + 128u * 512u;
    __gm__ uint8_t *woa_q = reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(DescCol::WOA_Q)]);
    __gm__ int16_t *woa_sf = reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(DescCol::WOA_SF)]);
    __gm__ uint8_t *wob_q = reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(DescCol::WOB_Q)]);
    __gm__ int16_t *wob_sf = reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(DescCol::WOB_SF)]);
    __gm__ bfloat16_t *attn_fn_pack =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(DescCol::ATTN_FN_PACK)]);
    __gm__ float *attn_hc_scale =
        reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(DescCol::ATTN_HC_SCALE)]);
    __gm__ float *attn_hc_base =
        reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(DescCol::ATTN_HC_BASE)]);
    __gm__ bfloat16_t *ffn_norm_w =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(DescCol::FFN_NORM_W)]);
    __gm__ uint8_t *w_gate_q = reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(DescCol::W_GATE_Q)]);
    __gm__ int16_t *w_gate_sf = reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(DescCol::W_GATE_SF)]);
    __gm__ float *gate_bias = reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(DescCol::GATE_BIAS)]);
    __gm__ uint8_t *w13_q = reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(DescCol::W13_Q)]);
    __gm__ int16_t *w13_sf = reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(DescCol::W13_SF)]);
    __gm__ uint8_t *w2_q = reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(DescCol::W2_Q)]);
    __gm__ int16_t *w2_sf = reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(DescCol::W2_SF)]);
    __gm__ uint8_t *ws13_q = reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(DescCol::WS13_Q)]);
    __gm__ int16_t *ws13_sf = reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(DescCol::WS13_SF)]);
    __gm__ uint8_t *ws2_q = reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(DescCol::WS2_Q)]);
    __gm__ int16_t *ws2_sf = reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(DescCol::WS2_SF)]);
    __gm__ bfloat16_t *ffn_fn_pack =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(DescCol::FFN_FN_PACK)]);
    __gm__ float *ffn_hc_scale =
        reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(DescCol::FFN_HC_SCALE)]);
    __gm__ float *ffn_hc_base = reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(DescCol::FFN_HC_BASE)]);
    __gm__ bfloat16_t *next_norm_w =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(DescCol::NEXT_NORM_W)]);
    const uint32_t n_mla_blocks = static_cast<uint32_t>(M) * 2u;
    const uint64_t page = li & 1;
    const uint64_t wo_slot = run.slot_wo_base + page * Arena::slot;
    const uint64_t moe_slot = run.slot_moe_base + page * Arena::slot;
    __gm__ bfloat16_t *wo_slot_ptr = reinterpret_cast<__gm__ bfloat16_t *>(run.local_base + wo_slot);
    __gm__ bfloat16_t *moe_slot_ptr = reinterpret_cast<__gm__ bfloat16_t *>(run.local_base + moe_slot);
    __gm__ int32_t *route_mail =
        reinterpret_cast<__gm__ int32_t *>(run.local_base + Arena::route.offset + run.bid * Arena::route_stride);
    __aicore__ __forceinline__ void qkv_cube();
    __aicore__ __forceinline__ void qkv_vector();
    __aicore__ __forceinline__ void mla_cube();
    __aicore__ __forceinline__ void mla_vector();
    __aicore__ __forceinline__ void wo_mhc_cube();
    __aicore__ __forceinline__ void wo_mhc_vector();
    __aicore__ __forceinline__ void gate_route_cube();
    __aicore__ __forceinline__ void gate_route_vector(Route &route);
    __aicore__ __forceinline__ void moe_cube();
    __aicore__ __forceinline__ void moe_vector(const Route &route);
    __aicore__ __forceinline__ void post_cube();
    __aicore__ __forceinline__ void post_vector();
};

} // namespace dsv41::draft
