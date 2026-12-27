#pragma once

#include "detail/device.hpp"
#include "detail/quantize.hpp"
#include "detail/barriers.hpp"
#include "detail/projection.hpp"
#include "detail/attention.hpp"
#include "detail/experts.hpp"
#include "detail/residual.hpp"
#include "detail/gate.hpp"
#include "detail/hyperconnection.hpp"
#include "detail/gather.hpp"
#include "detail/requests.hpp"
#include "detail/engram.hpp"
#include "memory/collectives_owner_rsag.hpp"

using Owner = dsv41::memory::OwnerReduceScatter<Cfg>;

constexpr int32_t M = static_cast<int32_t>(Cfg::rows), E = 384, topk = 6;
constexpr auto dense_l2 =
    Ca::dense_no_allocate ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
constexpr auto routed_l2 =
    Ca::routed_no_allocate ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
constexpr auto kv_l2 = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
constexpr bool ub2l1_hc = true;
constexpr uint32_t routed_tiles = Ca::routed_inter / 64u;
constexpr uint32_t n_gate_blocks = static_cast<uint32_t>(E) / 32u;

constexpr uint32_t kv_hi = L1Map::kv.offset;
static_assert(kv_hi + 128u * 512u * 2u <= L1Map::bank.bytes);
constexpr l1_ptr<float8_e4m3_t, Major::K> qb_b(128, 1280, L1Map::qb_b.offset);
constexpr l1_ptr<int16_t> qb_sf(128, 20, qb_b.offset(1));
static_assert(qb_sf.offset(1) == L1Map::qb_sf.end());
constexpr l1_ptr<float8_e4m3_t, Major::K> oa_b_lo(64, 1024, L1Map::oa_b_lo.offset); //  16..144 KiB (2 panels)
constexpr l1_ptr<float8_e4m3_t, Major::K> oa_b_hi(64, 1024, L1Map::oa_b_hi.offset); // 160..288 KiB (2 panels)
constexpr l1_ptr<int16_t> oa_sf(64, 64, L1Map::oa_sf.offset);                       // 288..296 KiB
static_assert(oa_b_lo.offset(2) == L1Map::mla_p.offset && oa_b_hi.offset(2) == L1Map::oa_sf.offset &&
              oa_sf.offset(1) <= kv_hi);

// Engram only runs at two phase boundaries. Keep both request loops out
// of the resident instruction stream and finish all exchanges before projection.
__aicore__ __attribute__((noinline)) void run_engram_phase(
    int32_t phase, uint32_t bid, int32_t my_rank, uint64_t local_base, __gm__ const uint64_t *peer_ptrs,
    __gm__ uint64_t *bs4_req_desc, __gm__ int32_t *first_ca_idx, uint32_t valid_slots) {
    if (phase == 0) {
        for (uint32_t req = 0u; req < Cfg::batch; ++req) {
            if (!(valid_slots & (1u << req))) continue;
            const auto *table = bs4_req_ca_addr_ptr(bs4_req_desc, first_ca_idx, req);
            if (!table) continue;
            if ASCEND_IS_AIV {
                engram_backend::exchange(peer_ptrs, local_base, my_rank, bid * 2u + asc_get_sub_block_id(), table + 104);
            }
            join_head_pipelines();
        }
    }
    for (uint32_t req = 0u; req < Cfg::batch; ++req) {
        if (!(valid_slots & (1u << req))) continue;
        const auto *table = bs4_req_ca_addr_ptr(bs4_req_desc, first_ca_idx, req);
        if (!table) continue;
        if ASCEND_IS_AIC {
            engram_backend::project(table + (phase == 0 ? 104 : 108), local_base, bid);
        }
        join_head_pipelines();
        if ASCEND_IS_AIV {
            auto *dst = reinterpret_cast<__gm__ bfloat16_t *>(table[phase == 0 ? 120 : 122]);
            engram_backend::gather(peer_ptrs, local_base, my_rank, bid * 2u + asc_get_sub_block_id(), dst);
        }
        join_head_pipelines();
    }
}

// Mutable counters and delayed FFN inputs survive all layers within one chunk.
struct VerifyRun {
    const dsv41::abi::ResidentArgs &args;
    const dsv41::abi::HeadArgs &ext;
    const dsv41::abi::BS4Extra &bs4;
    __gm__ uint64_t *bs4_req_desc =
        (bs4.bs4_req_desc_ptr != 0ull) ? reinterpret_cast<__gm__ uint64_t *>(bs4.bs4_req_desc_ptr) : nullptr;
    const uint64_t seq_ring_stride_b =
        (bs4.seq_ring_stride_b != 0ull) ? bs4.seq_ring_stride_b : dsv41::abi::ring_stride_bytes;
    uint32_t valid_slots = 0;
    __aicore__ __forceinline__ bool req_valid(uint32_t req) const {
        return valid_slots & (1u << req);
    }

    uint32_t linear_slots;
    bool all_valid_linear;

    __aicore__ __forceinline__ void classify_requests() {
        linear_slots = 0;
        constexpr uint32_t rows = dsv41::kVerifyRowsPerSeq;
        const int32_t stride = Cfg::position_stride(base_layer);
#pragma unroll
        for (uint32_t r = 0; r < Cfg::batch; ++r) {
            const int32_t last = asc_load_dev(positions + (r + 1) * rows - 1);
            if ((last + 1) / stride <= 512)
                linear_slots |= 1u << r;
        }
        all_valid_linear = (valid_slots & ~linear_slots) == 0;
    }

    const bool ca_enabled = (bs4.bs4_flags & 1u) != 0u;
    const bool bs4_do_eng = (bs4.bs4_flags & 2u) != 0u;
    const bool bs4_do_eng_gate = (bs4.bs4_flags & 6u) != 0u;
    __gm__ const uint64_t *peer_ptrs = reinterpret_cast<__gm__ const uint64_t *>(args.peer_ptrs);
    const uint64_t local_base = args.local_base;
    const uint64_t slot_wo_base = (args.slot_wo_base >= Arena::arena.offset) ? args.slot_wo_base : Arena::wo.offset;
    const uint64_t slot_moe_base = (args.slot_moe_base >= Arena::arena.offset) ? args.slot_moe_base : Arena::moe.offset;
    __gm__ dsv41::abi::LayerDesc *descs = reinterpret_cast<__gm__ dsv41::abi::LayerDesc *>(args.descs);
    __gm__ uint8_t *x_q = reinterpret_cast<__gm__ uint8_t *>(args.x_q);
    __gm__ uint16_t *x_sf = reinterpret_cast<__gm__ uint16_t *>(args.x_sf);
    __gm__ bfloat16_t *res_gm = reinterpret_cast<__gm__ bfloat16_t *>(args.res_gm);
    __gm__ float *coeff_a = reinterpret_cast<__gm__ float *>(args.coeff_a);
    __gm__ float *coeff_b = reinterpret_cast<__gm__ float *>(args.coeff_b);

    __gm__ int32_t *positions = reinterpret_cast<__gm__ int32_t *>(args.positions);

    __gm__ float *qkv_sq = reinterpret_cast<__gm__ float *>(args.qkv_sq);
    __gm__ uint8_t *qkv_mid_q = reinterpret_cast<__gm__ uint8_t *>(args.qkv_mid_q);
    __gm__ int16_t *qkv_mid_sf = reinterpret_cast<__gm__ int16_t *>(args.qkv_mid_sf);

    __gm__ bfloat16_t *q_out = reinterpret_cast<__gm__ bfloat16_t *>(args.q_out);
    __gm__ bfloat16_t *mla_p_stage = reinterpret_cast<__gm__ bfloat16_t *>(args.mla_p_stage);
    __gm__ float *mla_part_o = reinterpret_cast<__gm__ float *>(args.mla_part_o);
    __gm__ float *mla_part_ml = reinterpret_cast<__gm__ float *>(args.mla_part_ml);
    __gm__ uint8_t *mla_out_q = reinterpret_cast<__gm__ uint8_t *>(args.mla_out_q);
    __gm__ int16_t *mla_out_sf = reinterpret_cast<__gm__ int16_t *>(args.mla_out_sf);
    __gm__ uint8_t *wo_mid_q = reinterpret_cast<__gm__ uint8_t *>(args.wo_mid_q);
    __gm__ int16_t *wo_mid_sf = reinterpret_cast<__gm__ int16_t *>(args.wo_mid_sf);
    __gm__ float *gate_logits = reinterpret_cast<__gm__ float *>(args.gate_logits);
    __gm__ int32_t *topk_ids = reinterpret_cast<__gm__ int32_t *>(args.topk_ids);
    __gm__ float *topk_w = reinterpret_cast<__gm__ float *>(args.topk_w);
    __gm__ int32_t *act_ids = reinterpret_cast<__gm__ int32_t *>(args.act_ids);
    __gm__ float *act_weights = reinterpret_cast<__gm__ float *>(args.act_weights);
    __gm__ int32_t *act_count = reinterpret_cast<__gm__ int32_t *>(args.act_count);
    __gm__ uint8_t *moe_mid_q = reinterpret_cast<__gm__ uint8_t *>(args.moe_mid_q);
    __gm__ int16_t *moe_mid_sf = reinterpret_cast<__gm__ int16_t *>(args.moe_mid_sf);
    __gm__ bfloat16_t *r_packed = reinterpret_cast<__gm__ bfloat16_t *>(args.r_packed);
    __gm__ float *scratch_fn_a = reinterpret_cast<__gm__ float *>(args.scratch_fn_a);
    __gm__ float *scratch_fn_b = reinterpret_cast<__gm__ float *>(args.scratch_fn_b);
    __gm__ float *scratch_sq_a = reinterpret_cast<__gm__ float *>(args.scratch_sq_a);
    __gm__ float *scratch_sq_b = reinterpret_cast<__gm__ float *>(args.scratch_sq_b);
    // S6 writes the BF16 input for the next phase even with per-layer CA descriptors.
    __gm__ bfloat16_t *first_kv_ca = reinterpret_cast<__gm__ bfloat16_t *>(args.first_kv_ca);
    __gm__ int32_t *first_ca_idx = reinterpret_cast<__gm__ int32_t *>(args.first_ca_idx);
    const int32_t max_act = args.max_act;
    const int32_t my_rank = args.my_rank;
    const int32_t e_start = args.e_start;
    const int32_t e_end = args.e_end;
    const int32_t shared_inter = args.shared_inter;
    const uint32_t bid = get_block_idx();
    const uint32_t n_shared_tiles = static_cast<uint32_t>(shared_inter) / 64u;
    const uint32_t eff_sh_b0 =
        (n_shared_tiles > 4u && n_shared_tiles <= Cfg::cores) ? (Cfg::cores - n_shared_tiles) : kSharedBegin;
    const uint32_t my_shared_tiles = (bid >= eff_sh_b0 && (bid - eff_sh_b0) < n_shared_tiles) ? 1u : 0u;
    const int32_t has_shared = (shared_inter > 0) ? 1 : 0;
    const uint64_t mid_q_routed_bytes = static_cast<uint64_t>(max_act) * M * (Ca::routed_inter / 2u);
    const uint64_t mid_sf_routed_elems = static_cast<uint64_t>(max_act) * routed_tiles * kResMidSfStr;
    int32_t phase, base_layer, stop_layer, n_layers;
    int32_t reg_local_epoch, reg_owner_epoch;
    __gm__ bfloat16_t *prev_ffn_fn_pack;
    __gm__ float *prev_ffn_scale;
    __gm__ float *prev_ffn_base;
    __aicore__ __forceinline__ void begin_phase(__ubuf__ uint8_t *shared_ca) {
        base_layer = Cfg::phase_start(phase);
        if (phase != 0 && ca_enabled) {
            for (uint32_t req = 0u; req < Cfg::batch; ++req) {
                if (!req_valid(req)) continue;
                const auto *req_tbl = bs4_req_ca_addr_ptr(bs4_req_desc, first_ca_idx, req);
                if (!req_tbl) continue;
                const auto *packet = req_tbl + 128 * (phase - 1);
                run_ca_packet(phase, shared_ca, packet);
                pipe_barrier(PIPE_ALL);
                join_head_pipelines();
            }
        }
        asc_init();
        if ASCEND_IS_AIC {
            res_init_nz_copy();
        }
        if (bs4_do_eng && (phase == 0 || phase == 2)) {
            run_engram_phase(phase, bid, my_rank, local_base, peer_ptrs, bs4_req_desc, first_ca_idx, valid_slots);
        }
        stop_layer = Cfg::phase_start(phase + 1);
        n_layers = stop_layer - base_layer;
        if (Cfg::refresh_linear_slots(base_layer)) classify_requests();
        // Blocks 0..7, sub-block 0, retain the Direct-UB epochs across the phase.
        reg_local_epoch = reg_owner_epoch = 0;
        if ASCEND_IS_AIV {
            reg_local_epoch = asc_load_dev(reinterpret_cast<__gm__ int32_t *>(local_base + kResLocalEpoch));
            reg_owner_epoch = asc_load_dev(reinterpret_cast<__gm__ int32_t *>(local_base + Arena::owner_epoch.offset));
        }
        prev_ffn_fn_pack = nullptr;
        prev_ffn_scale = prev_ffn_base = nullptr;
    }
};

// The current layer owns descriptor views. Only the launch carries state forward.
struct VerifyLayer {
    VerifyRun &run;
    int32_t li;
    const __gm__ dsv41::abi::LayerDesc &d = run.descs[run.base_layer + li];
    __gm__ uint8_t *wqkva_q =
        reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WQKVA_Q)]);
    __gm__ int16_t *wqkva_sf =
        reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WQKVA_SF)]);
    __gm__ bfloat16_t *q_norm_w =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::Q_NORM_W)]);
    __gm__ bfloat16_t *kv_norm_w =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::KV_NORM_W)]);
    __gm__ uint8_t *wqb_q =
        reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WQB_Q)]);
    __gm__ int16_t *wqb_sf =
        reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WQB_SF)]);
    __gm__ float *attn_sink =
        reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::ATTN_SINK)]);
    __gm__ float *cos_int = reinterpret_cast<__gm__ float *>(run.args.cos_int) +
                            (run.base_layer + li >= 2 ? static_cast<int64_t>(M) * 64 : 0);
    __gm__ float *sin_int = reinterpret_cast<__gm__ float *>(run.args.sin_int) +
                            (run.base_layer + li >= 2 ? static_cast<int64_t>(M) * 64 : 0);
    __gm__ float *cos_sin_half = reinterpret_cast<__gm__ float *>(run.args.cos_sin_half) +
                                 (run.base_layer + li >= 2 ? static_cast<int64_t>(M) * 64 : 0);
    __gm__ bfloat16_t *kv_swa =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::KV_SWA)]);
    __gm__ bfloat16_t *kv_out = reinterpret_cast<__gm__ bfloat16_t *>(run.args.kv_out);
    __gm__ uint8_t *woa_q =
        reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WOA_Q)]);
    __gm__ int16_t *woa_sf =
        reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WOA_SF)]);
    __gm__ uint8_t *wob_q =
        reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WOB_Q)]);
    __gm__ int16_t *wob_sf =
        reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WOB_SF)]);
    __gm__ bfloat16_t *attn_fn_pack =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::ATTN_FN_PACK)]);
    __gm__ float *attn_hc_scale =
        reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::ATTN_HC_SCALE)]);
    __gm__ float *attn_hc_base =
        reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::ATTN_HC_BASE)]);
    __gm__ bfloat16_t *ffn_norm_w =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::FFN_NORM_W)]);
    __gm__ uint8_t *w_gate_q =
        reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::W_GATE_Q)]);
    __gm__ int16_t *w_gate_sf =
        reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::W_GATE_SF)]);
    __gm__ float *gate_bias =
        reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::GATE_BIAS)]);
    __gm__ uint8_t *w13_q =
        reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::W13_Q)]);
    __gm__ int16_t *w13_sf =
        reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::W13_SF)]);
    __gm__ uint8_t *w2_q =
        reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::W2_Q)]);
    __gm__ int16_t *w2_sf =
        reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::W2_SF)]);
    __gm__ uint8_t *ws13_q =
        reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WS13_Q)]);
    __gm__ int16_t *ws13_sf =
        reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WS13_SF)]);
    __gm__ uint8_t *ws2_q =
        reinterpret_cast<__gm__ uint8_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WS2_Q)]);
    __gm__ int16_t *ws2_sf =
        reinterpret_cast<__gm__ int16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::WS2_SF)]);
    __gm__ bfloat16_t *ffn_fn_pack =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::FFN_FN_PACK)]);
    __gm__ float *ffn_hc_scale =
        reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::FFN_HC_SCALE)]);
    __gm__ float *ffn_hc_base =
        reinterpret_cast<__gm__ float *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::FFN_HC_BASE)]);
    __gm__ bfloat16_t *next_norm_w =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::NEXT_NORM_W)]);
    __gm__ bfloat16_t *kv_ca_packed =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::KV_CA_PACKED)]);
    const uint64_t layer_flags = d.words[static_cast<unsigned>(dsv41::abi::DescCol::LAYER_FLAGS)];
    const int32_t li_ca_mode = static_cast<int32_t>(layer_flags & 3u);
    const bool li_gather_ca = (layer_flags & 4u) != 0;
    __gm__ bfloat16_t *li_kv_ca_src =
        reinterpret_cast<__gm__ bfloat16_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::KV_CA_SRC)]);
    __gm__ int32_t *li_ca_idx =
        reinterpret_cast<__gm__ int32_t *>(d.words[static_cast<unsigned>(dsv41::abi::DescCol::CA_IDX_PTR)]);

    bool linear_attention;
    const int32_t n_splits = (li_ca_mode == 2) ? 1 : 5;
    const uint32_t n_mla_blocks = static_cast<uint32_t>(M * n_splits);

    const uint64_t page = li & 1;
    const uint64_t wo_slot = run.slot_wo_base + page * kResSlotStride;
    const uint64_t moe_slot = run.slot_moe_base + page * kResSlotStride;
    __gm__ bfloat16_t *wo_slot_ptr = reinterpret_cast<__gm__ bfloat16_t *>(run.local_base + wo_slot);
    __gm__ bfloat16_t *moe_slot_ptr = reinterpret_cast<__gm__ bfloat16_t *>(run.local_base + moe_slot);

    // [61440,63744) in the current 64 KiB WO slot is outside all 40 BF16 stripes.
    __gm__ int32_t *route_mail = reinterpret_cast<__gm__ int32_t *>(
        run.local_base + Arena::route.offset + static_cast<uint64_t>(run.bid) * Arena::route_stride);

    const int32_t prefetch_token = (run.bid < n_mla_blocks) ? (static_cast<int32_t>(run.bid) / n_splits) : 0;
    const int32_t prefetch_split =
        (run.bid < n_mla_blocks) ? (static_cast<int32_t>(run.bid) - prefetch_token * n_splits) : 0;
    __aicore__ __forceinline__ bool req_linear(uint32_t req) const {
        return li_ca_mode != 2 && (run.linear_slots & (1u << req));
    }
    bool prefetch_ca;
    uint32_t sub;
    int32_t active_experts = 0;
    __aicore__ __forceinline__ void prepare() {
        linear_attention = li_ca_mode != 2 && run.all_valid_linear;
        prefetch_ca = (run.bid < n_mla_blocks) && (prefetch_split != 0) &&
                      (req_linear(static_cast<uint32_t>(prefetch_token) / 6u) || !li_gather_ca ||
                       (Ca::prev_s6_gather && li > 0));
    }

    __aicore__ __forceinline__ void project_qkv();
    __aicore__ __forceinline__ void project_query();
    __aicore__ __forceinline__ void normalize_qkv();
    __aicore__ __forceinline__ void gather_and_rotate();
    __aicore__ __forceinline__ void attention_tiles();
    __aicore__ __forceinline__ void softmax_tiles();
    __aicore__ __forceinline__ void merge_attention();
    __aicore__ __forceinline__ void project_wo_a(bool early_wo);
    __aicore__ __forceinline__ void project_wo_b(bool early_wo);
    __aicore__ __forceinline__ void quantize_wo();
    __aicore__ __forceinline__ void publish_wo();
    __aicore__ __forceinline__ void reduce_wo();
    __aicore__ __forceinline__ void route_experts();
    __aicore__ __forceinline__ void routed_w13(int32_t &tp8_U, uint16_t *tp8_eids);
    __aicore__ __forceinline__ void activate_experts();
    __aicore__ __forceinline__ void attention_sinkhorn();
    __aicore__ __forceinline__ void publish_w2();
    __aicore__ __forceinline__ void publish_moe();
    __aicore__ __forceinline__ void gather_next_ca();
    __aicore__ __forceinline__ void complete_post_ca(bool early_sq);
    __aicore__ __forceinline__ void flush_epochs();

    __aicore__ __forceinline__ void qkv_cube();
    __aicore__ __forceinline__ void qkv_vector();
    __aicore__ __forceinline__ void mla_cube();
    __aicore__ __forceinline__ void mla_vector();
    __aicore__ __forceinline__ void wo_mhc_cube();
    __aicore__ __forceinline__ void wo_mhc_vector();
    __aicore__ __forceinline__ void gate_route_cube();
    __aicore__ __forceinline__ void gate_route_vector();
    __aicore__ __forceinline__ void moe_cube();
    __aicore__ __forceinline__ void moe_vector();
    __aicore__ __forceinline__ void post_ca_cube();
    __aicore__ __forceinline__ void post_ca_vector();
};
