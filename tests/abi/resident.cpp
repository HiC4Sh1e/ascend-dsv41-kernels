#include "abi/launch.hpp"
#include "memory/layout.hpp"

using namespace dsv41;
using namespace dsv41::memory;

constexpr bool wire_round_trip() {
    abi::LayerDesc layer{};
    abi::RequestDesc request{};
    layer[abi::DescCol::KV_CA_PACKED] = 0x123456789abcdef0ULL;
    request[abi::RequestCol::SEED] = layer[abi::DescCol::KV_CA_PACKED];
    return request.words[15] == 0x123456789abcdef0ULL && layer.words[30] == 0;
}
static_assert(wire_round_trip());
static_assert(Region{0, 64}.next(32, 64).offset == 64);
static_assert(Region{0, 96}.next(32, 64).offset == 128);
static_assert(!fits({0, 128}, Region{0, 96}, Region{64, 32}));
static_assert(!fits({64, 128}, Region{32, 64}));
static_assert(!fits({0, 128}, Region{96, 64}));
static_assert(!fits({0, 128}, Region{1, 32}));

template <class Cfg>
constexpr bool bucket(unsigned rows, unsigned bm, unsigned experts, bool owner, bool prefetch) {
    using Ub = UbLayout<Cfg>;
    using L1 = L1Layout<Cfg>;
    using D = DirectUbArena<Cfg>;
    static_assert(Cfg::stripes == 40 && Cfg::row_stride == 32);
    static_assert(Cfg::wide_mask == (Cfg::batch >= 3));
    static_assert(Cfg::fp8_stripe_bytes == Cfg::batch * 800);
    static_assert(Cfg::fp8_peer_stride == Cfg::batch * 1024);
    static_assert(D::kLower4MiB.offset == 0 && D::kLower4MiB.end() == 4194304);
    static_assert(D::kUpper4MiB.offset == 4194304 && D::kUpper4MiB.end() == 8388608);
    static_assert(D::wo.offset == 4194304 && D::slot == 262144);
    static_assert(D::moe.offset == 4718592 && D::route.offset == 6029312);
    static_assert(D::owner_epoch.offset == 8286208);
    static_assert(L1::shared_b.offset == 458752 && L1::shared_sfa.offset == 522240);
    static_assert(D::shared_q.offset - D::x_fp8.offset == 147456);
    static_assert(D::shared_sf.offset - D::x_fp8.offset == 163840);
    if constexpr (Cfg::verify) {
        static_assert(Cfg::ca_mode == 0x7fdcc811);
        static_assert(Ub::norm.offset == 71680 && Ub::sq.offset == 71936);
        static_assert(Ub::coeff.offset == 73728 && Ub::bf16.offset == 77824);
        static_assert(Ub::q8.offset == 83968 && Ub::sf8.offset == 87040);
        static_assert(Ub::yq.offset == 88064 && Ub::sf.offset == 89600);
        static_assert(Ub::tap_mean.offset == 122880 && Ub::arena.end() == 221184);
        static_assert(Ub::route_ids.offset == 61440 && Ub::weights.offset == 65536);
        static_assert(Ub::y.offset == 49152 && Ub::all_sq.offset == 61440);
        static_assert(Ub::dense_hc.offset == 98304 && Ub::residual.offset == 196608);
        static_assert(L1::qb_b.offset == 65536 && L1::qb_sf.end() == 234496);
        static_assert(L1::oa_b_lo.offset == 16384 && L1::mla_p.offset == 147456);
        static_assert(L1::oa_b_hi.offset == 163840 && L1::oa_sf.offset == 294912);
        static_assert(L1::oa_a.offset == 303104 && L1::sh_sfb.offset == 327680);
        static_assert(L1::hc_prefetch.offset == 393216);
        static_assert(L1::gate_b.offset == (Cfg::batch == 2 ? 163840 : 196608));
        static_assert(L1::sh_b1.offset == 196608 && L1::sh_b2.offset == 393216);
        static_assert(L1::sh_a_lo.offset == 131072 && L1::sh_a_hi.offset == 360448);
        static_assert(L1::sh_sfa.offset == (Cfg::batch == 2 ? 376832 : 360448));
        static_assert(L1::hc_a.offset == 360448 && L1::kv.offset == 393216);
        static_assert(D::stripe_seq.offset == 7942144);
        static_assert(D::local_flags.offset == 7405568);
        static_assert(D::stage.offset == 6881280);
        static_assert(L1::w2_sfb.end() == (Cfg::batch == 2 ? 308 : 340) * KiB);
    } else {
        static_assert(Ub::y.offset == 45056 && Ub::all_sq.offset == 61696);
        static_assert(Ub::sf.offset == 67072 && Ub::coeff.offset == 67328);
        static_assert(Ub::weights.offset == 73728 && Ub::residual.offset == 98304);
        static_assert(L1::hc_a.offset == (Cfg::batch == 4 ? 393216 : 425984));
        static_assert(D::stripe_seq.offset == 5693440);
        static_assert(D::local_flags.offset == 2048 && D::local_epoch.offset == 2624);
        static_assert(D::stage.offset == D::moe.offset + 524288);
        static_assert(Ub::values.offset == (Cfg::batch == 4 ? 115200 : 82432));
    }
    return Cfg::rows == rows && Cfg::bm == bm && Cfg::max_active == experts &&
           Cfg::owner_reduce_scatter == owner && Cfg::prefetch_ca_qk == prefetch;
}

static_assert(bucket<KernelPolicy<2, 32>>(12, 16, 72, false, false));
static_assert(bucket<KernelPolicy<3, 32>>(18, 32, 108, true, false));
static_assert(bucket<PresetBS4Verify32C>(24, 32, 144, true, true));
static_assert(bucket<KernelPolicy<2, 32, Pass::Draft>>(10, 16, 30, false, false));
static_assert(bucket<KernelPolicy<3, 32, Pass::Draft>>(15, 16, 45, false, false));
static_assert(bucket<PresetBS4Draft32C>(20, 32, 60, false, false));
