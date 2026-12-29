// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "arguments.hpp"
#include "abi.hpp"
#include "../../dsv41_ascendc_aot.h"

// Flat C argument order is fixed by dsv41_ascendc_aot.h. Only the two
// optional tensor groups vary. All grid sizes use the same signature.
#define TRACK_F_COMMON                                                                                \
    void* o_gm, void* cos_gm, void* sin_gm, void* xf, void* xs, void* mid, void* mf, void* ms,        \
    void* win, int64_t rank, void* pre, void* post, void* comb, void* mhc_scr, void* nres,            \
    void* npre, void* npost, void* ncomb, void* ybf, void* yfp8, void* ysf, float neps, float heps,   \
    void* n1_img, float n1_mult, void* n1_logits, void* n1_ids, void* n1_prob, void* n1_meta,         \
    void* n1_xfp4, void* n1_sxfp4, void* n1_gu_s, void* gu4, void* q4, void* sf4, void* part24,       \
    void* q_s, void* sf_s, void* shared, void* moe_out, void* next_y, void* px, void* px_sf,          \
    float neps2, float heps2, void* head_query, int64_t head_query_shape0, void* ori_proto,           \
    int64_t ori_proto_shape0, int64_t ori_proto_shape1, int64_t ori_proto_stride0, void* ori_idx,     \
    int64_t ori_idx_shape0, int64_t ori_idx_shape2, int64_t ori_idx_stride0,                          \
    int64_t ori_idx_stride1, void* ori_table, int64_t ori_table_shape0, int64_t ori_table_shape1,     \
    int64_t ori_table_stride0, void* ori_lengths, int64_t ori_lengths_shape0, void* cu,               \
    int64_t cu_shape0, void* metadata, void* workspace, int64_t workspace_shape0,

#define TRACK_F_COMPRESSED                                                                            \
    void* cmp, int64_t cmp_shape0, int64_t cmp_shape1, int64_t cmp_stride0, void* cmp_idx,            \
    int64_t cmp_idx_shape0, int64_t cmp_idx_shape2, int64_t cmp_idx_stride0,                          \
    int64_t cmp_idx_stride1, void* cmp_table, int64_t cmp_table_shape0, int64_t cmp_table_shape1,     \
    int64_t cmp_table_stride0, void* cmp_lengths, int64_t cmp_lengths_shape0,

#define TRACK_F_FRONT                                                                                 \
    float attn_scale, int32_t attn_batch, void* address, int64_t address_shape0, void* p_cos,         \
    void* p_sin, void* p_slots, void* p_cache_proto, int64_t p_cache_proto_shape0, void* p_combined,  \
    void* p_scale_staging, void* p_q_quant, void* p_q_scale, void* p_q_norm, void* p_query,           \
    int64_t p_gap, float p_q_eps, float p_kv_eps, void* desc_gm, int64_t desc_gm_shape0,              \
    int64_t n_layers, int64_t head_res_in_ptr, int64_t res_ping_ptr, int64_t res_pong_ptr,            \
    int64_t out_res_ptr, int64_t head_query_ptr, int64_t p_query_ptr,

#define TRACK_F_CONSUMER                                                                              \
    void* c1_w_part, void* c1_iq_out, void* c1_is_out, void* c1_iw_out, void* c1_k,                   \
    int64_t c1_k_shape0, void* c1_ks, int64_t c1_ks_shape0, void* c1_table, int64_t c1_table_shape1,  \
    int64_t c1_table_stride0, void* c1_pos, void* c1_used, void* c1_cand, void* c1_counts,            \
    void* c1_scores, void* c1_gather, void* c1_qk_gm,


namespace dsv41::aot::track_f {
inline Address addr(void* pointer) { return reinterpret_cast<uintptr_t>(pointer); }

#define TRACK_F_TARGET_ARGS TRACK_F_COMMON TRACK_F_COMPRESSED TRACK_F_FRONT
#define TRACK_F_DRAFT_ARGS TRACK_F_COMMON TRACK_F_FRONT
#define TRACK_F_M1_ARGS TRACK_F_TARGET_ARGS TRACK_F_CONSUMER

#define TRACK_F_KV Compressed{addr(cmp), addr(cmp_idx), addr(cmp_table), addr(cmp_lengths), \
                              cmp_stride0, cmp_table_stride0, cmp_shape1, cmp_table_shape1}
#define TRACK_F_C1 Consumer{addr(c1_w_part), addr(c1_iq_out), addr(c1_is_out), addr(c1_iw_out), \
                            addr(c1_k), addr(c1_ks), addr(c1_table), c1_table_stride0, \
                            addr(c1_pos), addr(c1_used), addr(c1_cand), addr(c1_counts), \
                            addr(c1_scores), addr(c1_gather), addr(c1_qk_gm)}

// Prototype tensors describe layout. The live per-layer cache, slots and
// block table come from the descriptor, including its physical page stride.
#define TRACK_F_EXPORT(Name, Mode, Grid, Schema, Signature, Cache, Index) \
    extern "C" __attribute__((visibility("default"))) const char* Name##_abi() noexcept { \
        return Schema; \
    } \
    extern "C" __attribute__((visibility("default"))) void Name(Signature void* stream) noexcept { \
        Arguments args{ \
            {addr(o_gm), addr(cos_gm), addr(sin_gm), addr(xf), addr(xs), addr(mid), addr(mf), addr(ms)}, \
            {addr(win), rank, addr(pre), addr(post), addr(comb), addr(mhc_scr), addr(nres), \
             addr(npre), addr(npost), addr(ncomb), addr(ybf), addr(yfp8), addr(ysf), neps, heps}, \
            {addr(n1_img), n1_mult, addr(n1_logits), addr(n1_ids), addr(n1_prob), addr(n1_meta), \
             addr(n1_xfp4), addr(n1_sxfp4), addr(n1_gu_s), addr(gu4), addr(q4), addr(sf4), \
             addr(part24), addr(q_s), addr(sf_s), addr(shared), addr(moe_out)}, \
            {addr(next_y), addr(px), addr(px_sf), neps2, heps2, addr(p_cos), addr(p_sin), \
             addr(p_combined), addr(p_scale_staging), addr(p_q_quant), addr(p_q_scale), \
             addr(p_q_norm), addr(p_query), p_q_eps, p_kv_eps}, \
            {addr(ori_idx), addr(ori_lengths), addr(cu), addr(metadata), addr(workspace), \
             addr(address), ori_idx_shape2, ori_table_stride0, ori_proto_shape1, ori_table_shape1, \
             workspace_shape0, attn_scale, attn_batch}, \
            Cache, Index, addr(desc_gm), \
            {n_layers, head_res_in_ptr, res_ping_ptr, res_pong_ptr, out_res_ptr, head_query_ptr, p_query_ptr} \
        }; \
        launch<Schedule<Variant::Mode, Grid>>(args, stream); \
    }

#define TRACK_F_GRID(Grid) \
    TRACK_F_EXPORT(dsv41_track_f_head_aic##Grid##_v1, Head, Grid, TargetAbi, TRACK_F_TARGET_ARGS, TRACK_F_KV, {}) \
    TRACK_F_EXPORT(dsv41_track_f_tail_aic##Grid##_v1, Tail, Grid, TargetAbi, TRACK_F_TARGET_ARGS, TRACK_F_KV, {}) \
    TRACK_F_EXPORT(dsv41_track_f_draft_aic##Grid##_v1, Draft, Grid, DraftAbi, TRACK_F_DRAFT_ARGS, {}, {}) \
    TRACK_F_EXPORT(dsv41_track_f_draft7_aic##Grid##_v1, Draft7, Grid, Draft7Abi, TRACK_F_DRAFT_ARGS, {}, {})

#ifdef DSV41_TRACK_F_DRAFT_W4A8
TRACK_F_EXPORT(dsv41_track_f_draft_w4a8_aic32_v1, DraftW4A8, 32, DraftAbi, TRACK_F_DRAFT_ARGS, {}, {})
TRACK_F_EXPORT(dsv41_track_f_draft7_w4a8_aic32_v1, Draft7W4A8, 32, Draft7Abi, TRACK_F_DRAFT_ARGS, {}, {})
#else
TRACK_F_GRID(28)
TRACK_F_GRID(32)
TRACK_F_GRID(36)
TRACK_F_EXPORT(dsv41_track_f_m1_20l_aic32_v1, M1, 32, ConsumerAbi, TRACK_F_M1_ARGS, TRACK_F_KV, TRACK_F_C1)
#endif
} // namespace dsv41::aot::track_f
