#pragma once

#include <initializer_list>

#include "../config/kernel_config.hpp"

namespace dsv41::memory {

inline constexpr unsigned KiB = 1024;
inline constexpr unsigned MiB = 1024 * KiB;

// Half-open byte intervals. Keep simultaneous allocations in address order.
// A separate check represents a separate lifetime, e.g. HC versus KV staging.
struct Region {
    unsigned offset;
    unsigned bytes;
    constexpr unsigned end() const { return offset + bytes; }
    // Align only where the sealed producer/consumer map has padding.
    constexpr Region next(unsigned size, unsigned alignment = 1) const {
        return {(end() + alignment - 1) / alignment * alignment, size};
    }
};

template <typename... Regions>
constexpr bool fits(Region arena, Regions... allocations) {
    unsigned cursor = arena.offset;
    for (Region r : {allocations...}) {
        if (r.offset % 32 || r.offset < cursor || r.offset > arena.end() ||
            !r.bytes || r.bytes > arena.end() - r.offset) {
            return false;
        }
        cursor = r.end();
    }
    return true;
}

template <class Cfg, bool Verify = Cfg::verify>
struct UbLayout;

// S3/S6 share a fixed map across buckets. The padding below reproduces the
// v1.0 producer/consumer ABI, not hardware-mandated alignments. Keep residual
// live across stages at its independent ABI address. The high-water mark is
// the largest live stripe there, not the physical size of the UB.
template <class Cfg>
struct UbLayout<Cfg, true> {
    using Max = PresetBS4Verify32C;
    static constexpr unsigned stripe = Max::stripe_bytes;
    static constexpr unsigned residual_base = 192 * KiB;
    static constexpr Region arena{0, residual_base + 4 * stripe};
    static constexpr Region peers{0, Cfg::ranks * stripe};
    static constexpr Region y = peers.next(2 * stripe);
    static constexpr Region all_sq = y.next(Cfg::stripes * 64 * sizeof(float));
    static constexpr Region norm = all_sq.next(256);
    static constexpr Region sq = norm.next(256);
    static constexpr Region coeff = sq.next(Max::rows * Max::row_stride * sizeof(float), 4 * KiB);
    static constexpr Region bf16 = coeff.next(stripe, 4 * KiB);
    static constexpr Region q8 = bf16.next(stripe / 2);
    static constexpr Region sf8 = q8.next(256);
    static constexpr Region yq = sf8.next(stripe / 4, KiB);
    static constexpr Region sf = yq.next(256);
    static constexpr Region dense_hc = sf.next(4 * stripe, 16 * KiB);
    static constexpr Region tap_mean = dense_hc.next(stripe);
    static constexpr Region residual{residual_base, 4 * Cfg::stripe_bytes};
    // Routing reuses all_sq after post-normalization.
    static constexpr Region route_ids{all_sq.offset, KiB};
    static constexpr Region route_probs = route_ids.next(KiB);
    static constexpr Region experts{route_probs.end() + KiB, KiB};
    static constexpr Region weights = experts.next((Cfg::max_active + 1) * Cfg::row_stride * sizeof(float));
    static_assert(fits({0, residual.offset}, route_ids, route_probs, experts, weights));
    static_assert(Cfg::rows * 8 * sizeof(float) <= route_probs.bytes);

    // Owner reduction uses compact peer slots even when Y is at a fixed address.
    static constexpr Region owner_in{0, Cfg::ranks * Cfg::stripe_bytes};
    static constexpr Region owner_out = owner_in.next(2 * Cfg::stripe_bytes);
    static_assert(fits({0, residual.offset}, owner_in, owner_out));
    static_assert(Cfg::stripe_bytes <= stripe);
    static_assert(fits(arena, peers, y, all_sq, norm, sq, coeff, bf16,
                       q8, sf8, yq, sf, dense_hc, tap_mean, residual));
};

template <class Cfg>
struct UbLayout<Cfg, false> {
    // Draft fixes Y and the live residual independently. Norm follows the
    // worst-case Y reservation, regardless of the number of active rows.
    using Max = PresetBS4Draft32C;
    static constexpr unsigned residual_base = 96 * KiB;
    static constexpr Region arena{0, residual_base + 4 * Max::stripe_bytes};
    static constexpr unsigned peer_elements = (Cfg::rows * Cfg::stripe_columns + 255) / 256 * 256;
    static constexpr Region peers{0, Cfg::ranks * peer_elements * sizeof(uint16_t)};
    static constexpr Region y{44 * KiB, 2 * Cfg::stripe_bytes};
    static constexpr Region y_slots{y.offset, 2 * Max::stripe_bytes};
    static constexpr Region norm = y_slots.next(KiB, 4 * KiB);
    static constexpr Region yq = norm.next(3 * KiB);
    static constexpr Region sq = yq.next(256);
    static constexpr Region all_sq = sq.next(Cfg::stripes * Cfg::row_stride * sizeof(float));
    static constexpr Region sf = all_sq.next(256, 512);
    static constexpr Region coeff = sf.next(Cfg::rows * Cfg::row_stride * sizeof(float));
    static constexpr Region weights = coeff.next((Cfg::max_active + 1) * 64 * sizeof(float), 8 * KiB);
    static constexpr Region residual{residual_base, 4 * Cfg::stripe_bytes};
    static constexpr Region route_ids{10 * KiB, Cfg::rows * 8 * sizeof(int32_t)};
    static constexpr Region route_probs = route_ids.next(Cfg::rows * 8 * sizeof(float), KiB);
    static_assert(fits({0, residual.offset}, route_ids, route_probs, weights));
    static_assert(fits(arena, peers, y, norm, yq, sq, all_sq, sf, coeff, weights, residual));

    // Markov head runs after the last residual consumer.
    static constexpr unsigned shift = Cfg::bm == 32 ? 32 * KiB : 0;
    static constexpr Region bias{0, 32 * KiB};
    static constexpr Region logits = bias.next(32 * KiB + shift);
    static constexpr Region cache = logits.next(16 * KiB);
    static constexpr Region values{cache.end() + 512, 256};
    static constexpr Region indices = values.next(256);
    static constexpr Region partial = indices.next(256);
    static constexpr Region tmp_values = partial.next(256);
    static constexpr Region tmp_indices = tmp_values.next(256);
    static constexpr Region all_values = tmp_indices.next(4 * KiB, 4 * KiB);
    static constexpr Region all_indices = all_values.next(4 * KiB);
    static_assert(fits({0, 128 * KiB}, bias, logits, cache, values, indices, partial,
                       tmp_values, tmp_indices, all_values, all_indices));
};

template <class Cfg>
struct L1Layout {
    // 512 KiB is the dav-3510 L1 capacity. Panel placement is a scheduling
    // contract shared by prefetch and compute, not a fixed hardware address.
    static constexpr Region bank{0, 512 * KiB};
    static constexpr unsigned panel = 64 * KiB;
    static constexpr unsigned a_bytes = Cfg::bm * KiB * Cfg::qkv_a_panels;
    static constexpr unsigned b_bytes = (Cfg::verify ? 4 : 5) * panel;
    static constexpr Region qkv_a{Cfg::verify ? b_bytes : 0, a_bytes};
    static constexpr Region qkv_b{Cfg::verify ? 0 : a_bytes, b_bytes};
    static constexpr unsigned scale_pair = 80 * sizeof(uint16_t);
    static constexpr unsigned scales = a_bytes + b_bytes;
    static constexpr Region sfa{scales + (Cfg::verify ? 64 * scale_pair : 0), Cfg::bm * scale_pair};
    static constexpr Region sfb{scales + (Cfg::verify ? 0 : sfa.bytes), 64 * scale_pair};

    // Q_b prefetch starts in the second panel, leaving the first for A/scales.
    static constexpr Region qb_a{0, Cfg::bm * 1280};
    static constexpr Region qb_sfa = qb_a.next(Cfg::bm * 20 * sizeof(uint16_t));
    static constexpr Region qb_b = qb_sfa.next(128 * 1280, panel);
    static constexpr Region qb_sf = qb_b.next(128 * 20 * sizeof(uint16_t));
    static constexpr Region kv{bank.end() - 2 * panel, 2 * panel};
    static_assert(fits(bank, qb_a, qb_sfa, qb_b, qb_sf, kv));

    // MLA and WO_a share B lookahead. Reclaim KV only after MLA drains.
    static constexpr Region mla_q{0, 16 * 512 * sizeof(uint16_t)};
    static constexpr Region oa_b_lo = mla_q.next(2 * panel);
    static constexpr Region mla_p = oa_b_lo.next(16 * 128 * sizeof(uint16_t));
    static constexpr Region oa_b_hi = mla_p.next(2 * panel, mla_q.bytes);
    static constexpr Region oa_sf = oa_b_hi.next(64 * 64 * sizeof(uint16_t));
    static constexpr Region oa_a = oa_sf.next(4 * Cfg::bm * KiB);
    static constexpr Region wob_a{0, Cfg::bm * KiB};
    static constexpr Region wob_b = wob_a.next(256 * KiB);
    static constexpr Region wob_sfa = wob_b.next(Cfg::bm * 16 * sizeof(uint16_t));
    static constexpr Region wob_sfb = wob_sfa.next(256 * 16 * sizeof(uint16_t));
    static_assert(fits(bank, wob_a, wob_b, wob_sfa, wob_sfb));
    static constexpr Region oa_sfa = oa_a.next(Cfg::bm * 64 * sizeof(uint16_t));
    static_assert(fits(bank, mla_q, oa_b_lo, mla_p, oa_b_hi, oa_sf, kv));
    static_assert(fits(bank, oa_b_lo, oa_b_hi, oa_sf, oa_a, oa_sfa));

    // Verify reserves one BM=16 HC panel immediately before KV. Draft
    // places both operands at the top of L1.
    static constexpr unsigned hc_half = 16 * KiB * sizeof(uint16_t);
    static constexpr unsigned hc_bytes = Cfg::bm * KiB * sizeof(uint16_t);
    static constexpr Region hc_a{Cfg::verify ? kv.offset - hc_half : bank.end() - panel - hc_bytes, hc_bytes};
    static constexpr Region hc_prefetch{hc_a.offset + hc_half, panel};
    static constexpr Region hc_b{Cfg::verify ? 2 * panel : hc_a.end(), panel};
    static constexpr Region ffn_hc_b{4 * panel, panel};
    // Local BF16 gate uses three wide or five narrow A slots.
    static constexpr unsigned gate_a_slots = Cfg::bm == 32 ? 3 : 5;
    static constexpr Region gate_a{0, gate_a_slots * hc_bytes};
    static constexpr Region gate_b = gate_a.next(32 * kHiddenSize * sizeof(uint16_t));
    static_assert(fits(bank, gate_a, gate_b));

    // Shared W13. At BM=32 the two low A slots rotate, so scale A
    // takes the high slot occupied by the fifth A panel at BM=16.
    static constexpr Region sh_b0{0, 2 * panel};
    static constexpr Region sh_a_lo = sh_b0.next(panel);
    static constexpr Region sh_b1 = sh_a_lo.next(2 * panel);
    static constexpr Region sh_sfb = sh_b1.next(128 * scale_pair);
    static constexpr Region sh_a_hi = sh_sfb.next(Cfg::bm * KiB, 16 * KiB);
    static constexpr Region sh_sfa{Cfg::bm == 32 ? sh_a_hi.offset : sh_a_hi.end(), Cfg::bm * scale_pair};
    static constexpr Region sh_b2{bank.end() - 2 * panel, 2 * panel};
    static_assert(fits(bank, sh_b0, sh_a_lo, sh_b1, sh_sfb, sh_sfa, sh_b2));
    static_assert(Cfg::bm == 32 || fits(bank, sh_sfb, sh_a_hi, sh_sfa));
    static_assert(!Cfg::verify || fits(bank, ffn_hc_b, sh_sfb, hc_a));
    static_assert(fits(bank, hc_prefetch));

    // W2 ring8 schedule; Draft BM=32 always uses four larger slots.
    static constexpr unsigned slots = Cfg::verify || Cfg::bm == 16 ? 8 : 4;
    static constexpr Region w2_a{0, slots * Cfg::bm * (Cfg::verify ? 256 : 320)};
    static constexpr Region w2_b = w2_a.next(slots * (Cfg::verify ? 32 : 50) * KiB);
    static constexpr Region w2_sfa = w2_b.next(slots * (Cfg::verify ? 512 : Cfg::bm * 32));
    static constexpr Region w2_sfb = w2_sfa.next(slots * 2 * KiB);
    static constexpr Region shared_b{bank.end() - panel, 160 * 320};
    static constexpr Region shared_sfb = shared_b.next(2 * KiB);
    static constexpr Region shared_a = shared_sfb.next(32 * 320);
    static constexpr Region shared_sfa = shared_a.next(2 * KiB);
    static_assert(fits(bank, w2_a, w2_b, w2_sfa, w2_sfb));
    static_assert(!Cfg::verify || fits(bank, w2_sfb, shared_b, shared_sfb, shared_a, shared_sfa));

    // Packed FP4 W13: five A/B panels, one A and two B scale tables.
    static constexpr Region w13_a{0, 5 * Cfg::bm * KiB / 2};
    static constexpr Region w13_b = w13_a.next(5 * panel);
    static constexpr Region w13_sfa = w13_b.next(Cfg::bm * scale_pair);
    static constexpr Region w13_sfb = w13_sfa.next(2 * 128 * scale_pair);
    static_assert(!Cfg::verify || fits({0, shared_b.offset}, w13_a, w13_b, w13_sfa, w13_sfb));

    // At BM=32 HC A extends into KV. Draft QKV also reuses HC at BM=32.
    // These are phase boundaries, never a promise of simultaneous residency.
    static_assert(!Cfg::verify || fits(bank, qkv_b, qkv_a, sfb, sfa, kv));
    static_assert(!Cfg::verify || fits(bank, hc_b, ffn_hc_b, hc_a));
    static_assert(Cfg::verify || fits(bank, qkv_a, qkv_b, sfa, sfb));
    static_assert(Cfg::verify || fits(bank, hc_a, hc_b));
    static_assert(Cfg::bm == 32 || (Cfg::verify ? hc_a.end() <= kv.offset : sfb.end() <= hc_a.offset));
    static_assert(!Cfg::verify || sfa.end() <= hc_a.offset);
};

// The upper half of the 8 MiB context is shared by sequential launches.
// Offsets here are absolute from local_base, including nested regions.
template <class Cfg>
struct DirectUbArena {
    static constexpr unsigned page = 64 * KiB;
    static constexpr unsigned slot = 4 * page;
    static constexpr unsigned route_stride = 256;
    // DirectUB wire ABI: BS=1 owns the frozen lower half. New multi-request
    // allocations must fit wholly inside the upper half.
    static constexpr Region kLower4MiB{0, 4 * MiB};
    static constexpr Region kUpper4MiB = kLower4MiB.next(4 * MiB);
    static constexpr Region arena = kUpper4MiB;
    static_assert(fits({0, 8 * MiB}, kLower4MiB, kUpper4MiB));
    static constexpr Region wo{arena.offset, 2 * slot};
    static constexpr Region moe = wo.next(2 * slot);
    static constexpr Region x_bf16 = moe.next(slot);
    static constexpr Region gate = x_bf16.next(3 * page);
    static constexpr Region x_fp8 = gate.next(slot);
    static constexpr Region moe_mid = x_fp8.next(page);
    static constexpr unsigned small_replica = 8 * KiB;
    static constexpr unsigned large_replica = 2 * small_replica;
    static constexpr unsigned topk_weights = KiB;
    static constexpr Region route = moe_mid.next(16 * KiB);
    static constexpr Region sq_s3 = route.next(48 * KiB);
    static constexpr Region sq_s6 = sq_s3.next(48 * KiB);
    static constexpr Region topk = sq_s6.next(24 * KiB);
    static constexpr Region qkv_sq = topk.next(24 * KiB);
    static constexpr Region ml = qkv_sq.next(page);
    static constexpr Region tail = ml.next(slot, slot);
    static constexpr Region engram = tail.next(slot);
    static_assert(fits(arena, wo, moe, x_bf16, gate, x_fp8, moe_mid, route,
                       sq_s3, sq_s6, topk, qkv_sq, ml, tail, engram));
    static_assert(Cfg::stripes * Cfg::stripe_bytes <= slot);
    static_assert(Cfg::cores * route_stride <= route.bytes);
    static_assert(Cfg::expert_capacity <= 21 * 7);  // seven 9-bit IDs per word
    static_assert(Cfg::fp8_stripe_bytes <= Cfg::fp8_peer_stride);

    static constexpr Region x_quant{x_fp8.offset, Cfg::rows * kHiddenSize};
    static constexpr Region x_scale{x_fp8.offset + 2 * page, 80 * Cfg::bm * sizeof(uint16_t)};
    static constexpr Region shared_q = x_scale.next(Cfg::rows * 320, 16 * KiB);
    static constexpr Region shared_sf = shared_q.next(4 * KiB, 16 * KiB);
    static_assert(fits(x_fp8, x_quant, x_scale, shared_q, shared_sf));
    static_assert(3 * 16 * KiB <= ml.bytes && 3 * 8 * KiB <= topk.bytes);

    // Historical conditional replica addresses are below the arena.
    // Account for these separately; do not redirect them on a live graph.
    struct LegacyReplicas {
        static constexpr Region sq3{42 * page, 3 * 8 * KiB};
        static constexpr Region sq6{43 * page, 3 * 8 * KiB};
        static constexpr Region verify_topk{44 * page, 3 * 8 * KiB};
        static constexpr Region verify_weights = verify_topk.next(3 * 8 * KiB);
        static constexpr Region draft_ml{45 * page, 3 * 8 * KiB};
        static constexpr Region draft_qkv{46 * page, 3 * 8 * KiB};
        static constexpr Region draft_weights = draft_qkv.next(3 * 512);
        static constexpr Region draft_topk{46 * page + 32 * KiB, 3 * 512};
    };
    using Old = LegacyReplicas;
    static_assert(fits(kLower4MiB, Old::sq3, Old::sq6, Old::verify_topk,
                       Old::verify_weights, Old::draft_ml, Old::draft_qkv,
                       Old::draft_weights, Old::draft_topk));

    // Verify staging and publication. Draft reuses the gate and tail slots.
    static constexpr Region verify_stage{engram.end() + page, 2 * slot};
    static constexpr Region stage = Cfg::verify ? verify_stage : moe.next(2 * slot);
    static_assert(Cfg::verify || fits(arena, wo, moe, stage, route));
    static constexpr Region local = verify_stage.next(4 * KiB);
    static constexpr Region gate_sync = local.next(8 * KiB);
    static constexpr Region stripe_sync = gate_sync.next(2 * slot + page);
    static constexpr Region owner_s3 = stripe_sync.next(2 * page, 8 * KiB);
    static constexpr Region owner_s6 = owner_s3.next(2 * page);
    static constexpr Region owner_sync = owner_s6.next(16 * KiB);
    static_assert(fits(arena, engram, verify_stage, local, gate_sync, stripe_sync,
                       owner_s3, owner_s6, owner_sync));

    static constexpr unsigned line = 64;
    // Draft's actual signal() uses local_base + 2048, outside the upper arena.
    // Describe the legacy wire address without granting a new allocation there.
    static constexpr Region draft_control{2 * KiB, 2 * KiB};
    static constexpr Region control = Cfg::verify ? local : draft_control;
    static constexpr Region local_flags{control.offset, Cfg::ranks * line};
    static constexpr Region partner_flag = local_flags.next(line);
    static constexpr Region local_epoch = partner_flag.next(line);
    static constexpr Region partner_epoch = local_epoch.next(line);
    static constexpr Region node_flags = partner_epoch.next(Cfg::ranks * line, 4 * line);
    static_assert(fits(control, local_flags, partner_flag, local_epoch, partner_epoch, node_flags));

    static constexpr Region gate_flags{Cfg::verify ? gate_sync.offset : tail.offset + 32 * KiB, KiB};
    static constexpr Region hc_flags = gate_flags.next(KiB);
    static constexpr Region gate_seq = hc_flags.next(line, 4 * KiB);
    static constexpr Region pair_scratch{Cfg::verify ? 22 * page : tail.offset + page,
                                         36 * (Cfg::verify ? 128u : 256u)};
    static constexpr Region pair_flags = pair_scratch.next(36 * line);
    static_assert(!Cfg::verify || fits({22 * page, page}, pair_scratch, pair_flags));
    static_assert(Cfg::verify ? fits(gate_sync, gate_flags, hc_flags, gate_seq)
                              : fits(tail, gate_flags, hc_flags, gate_seq, pair_scratch, pair_flags));

    static constexpr Region stripe_flags{Cfg::verify ? stripe_sync.offset : gate.offset,
                                         Cfg::verify ? 2 * slot : 184 * KiB};
    static constexpr Region stripe_seq = stripe_flags.next(line);
    static_assert(fits(Cfg::verify ? stripe_sync : gate, stripe_flags, stripe_seq));

    static constexpr unsigned stripes_per_rank = Cfg::stripes / Cfg::ranks;
    static constexpr unsigned quarters = 4;
    static constexpr Region owner_flags{owner_sync.offset, Cfg::stripes * quarters * line};
    static constexpr Region owner_epoch = owner_flags.next(line, 4 * KiB);
    static_assert(Cfg::stripes % Cfg::ranks == 0);
    static_assert(stripes_per_rank * Cfg::rows * Cfg::stripe_columns * sizeof(float) <= page);
    static_assert(fits(owner_sync, owner_flags, owner_epoch));
};

}  // namespace dsv41::memory
