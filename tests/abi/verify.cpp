#include "config/verify.hpp"

// Each valid request owns six consecutive rows. Padding has no owner.
constexpr bool route_masks() {
    for (unsigned slots = 0; slots < (1u << Cfg::batch); ++slots) {
        unsigned active = 0;
        for (unsigned row = 0; row < Cfg::rows; ++row) {
            const unsigned req = Cfg::request_for_row(row);
            if (slots & (1u << req)) active |= 1u << row;
        }
        unsigned expected = 0;
        for (unsigned req = 0; req < Cfg::batch; ++req)
            if (slots & (1u << req)) expected |= 0x3fu << (6 * req);
        if (active != expected) return false;
    }
    return true;
}
static_assert(route_masks());

// Check all CA boundaries against the release schedule, including the sentinel.
constexpr bool covers_layers() {
    constexpr unsigned starts[] = {0, 2, 8, 14, 20, 24, 28, 32, 36, 40};
    static_assert(Cfg::phases + 1 == sizeof(starts) / sizeof(starts[0]));
    for (unsigned i = 0; i <= Cfg::phases; ++i)
        if (Cfg::phase_start(i) != starts[i]) return false;
    return Cfg::layers == starts[Cfg::phases];
}

// Recompute from the R4 formula at every layer, independently of the policy.
constexpr bool classification_schedule() {
    unsigned reads = 0;
    for (unsigned phase = 0; phase < Cfg::phases; ++phase) {
        const unsigned first = Cfg::phase_start(phase);
        const bool refresh = Cfg::refresh_linear_slots(first);
        if (refresh) reads += Cfg::batch;
        if (refresh != (Cfg::batch != 2 || phase == 0 || phase == 4)) return false;
        for (unsigned layer = first; layer < Cfg::phase_start(phase + 1); ++layer)
            if (Cfg::position_stride(first) != (layer < 20 ? 2u : 1u)) return false;
    }
    return reads == (Cfg::batch == 2 ? 4u : 9u * Cfg::batch);
}

static_assert(classification_schedule());

// v1.0 TP8 mode decoded independently of the packed-word layout.
static_assert(Ca::word == 0x7fdcc811 && Cfg::ca_mode == Ca::word);
static_assert(Ca::per_layer && !Ca::bypass_qkv && Ca::prev_s6_gather);
static_assert(Ca::routed_inter == 2304 && !Ca::fast_gate && Ca::fast_mla);
static_assert(Ca::nz_weights && Ca::nz_bf16 && Ca::emit_final_fp8);
static_assert(Ca::dense_no_allocate && Ca::routed_no_allocate);

static_assert(covers_layers());
static_assert(Cfg::batch == DSV41_VERIFY_BATCH);
static_assert(Cfg::owner_reduce_scatter == (Cfg::batch >= 3));
static_assert(!Cfg::stage_kv && Cfg::prefetch_ca_qk == (Cfg::batch == 4));
static_assert(Scratch::ca.bytes == 143520 && Scratch::ca.offset == 0);
static_assert(Scratch::Gather::rows.offset == 18432);
static_assert(Scratch::Engram::stats.offset == 51200);
static_assert(L1Map::qb_sf.end() == 229 * 1024);
static_assert(Arena::kLower4MiB.end() == 4194304);
static_assert(Arena::kUpper4MiB.end() == 8388608);

// Literal release addresses keep these checks independent of Region::next.
static_assert(Scratch::Qa::tile.offset == 0);
static_assert(Scratch::Qa::squares.offset == 8192);
static_assert(Scratch::Qa::partials.offset == 8448);
static_assert(Scratch::Qa::inverse.offset == 11264);
static_assert(Scratch::Qa::norm.offset == 11520);
static_assert(Scratch::Qa::quant.offset == 11776);
static_assert(Scratch::Qa::exponents.offset == 15360);
static_assert(Scratch::Qa::scales.offset == 16384);
static_assert(Scratch::Qa::cosine.offset == 16640);
static_assert(Scratch::Qa::sine.offset == 22784);
static_assert(Scratch::Qa::bf16.offset == 28928);
static_assert(Scratch::Qb::tile.offset == 0);
static_assert(Scratch::Qb::bf16.offset == 16384);
static_assert(Scratch::Qb::cosine.offset == 24576);
static_assert(Scratch::Qb::sine.offset == 32768);
static_assert(Scratch::Mla::exchange.offset == 32768);
static_assert(Scratch::Mla::scores.offset == 0);
static_assert(Scratch::Mla::probabilities.offset == 8192);
static_assert(Scratch::Mla::stats.offset == 10240);
static_assert(Scratch::Mla::output.offset == 0);
static_assert(Scratch::Mla::partials.offset == 16384);
static_assert(Scratch::Mla::trig.offset == 20480);
static_assert(Scratch::Mla::quant.offset == 24576);
static_assert(Scratch::Mla::scales.offset == 28672);
static_assert(Scratch::Mla::packed.offset == 29696);
static_assert(Scratch::Wo::tile.offset == 0);
static_assert(Scratch::Wo::quant.offset == 8192);
static_assert(Scratch::Wo::scales.offset == 12288);
static_assert(Scratch::Gate::logits.offset == 0);
static_assert(Scratch::Gate::bias.offset == 2048);
static_assert(Scratch::Gate::ids.offset == 9728);
static_assert(Scratch::Gate::weights.offset == 9984);
static_assert(Ub::route_ids.offset == 61440);
static_assert(Ub::route_probs.offset == 62464);
static_assert(Ub::experts.offset == 64512);
static_assert(Scratch::W13::common.offset == 65536);
static_assert(Scratch::W13::tile.offset == 0);
static_assert(Scratch::W13::quant.offset == 32768);
static_assert(Scratch::W13::exponents.offset == 40960);
static_assert(Scratch::W13::scales.offset == 45056);
static_assert(Scratch::W13::current.offset == 65792);
static_assert(Scratch::W2::tile.offset == 0);
static_assert(Scratch::W2::accumulator.offset == 20480);
static_assert(Scratch::W2::bf16.offset == 32768);
static_assert(Ub::peers.offset == 0);
static_assert(Scratch::cross_node.offset == 12288);
