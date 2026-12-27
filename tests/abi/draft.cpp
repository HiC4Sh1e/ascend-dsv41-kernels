#include "stages/draft/scratch.hpp"
#include "stages/draft/route.hpp"
#include "abi/launch.hpp"
#include "memory/draft_owner.hpp"

using dsv41::memory::DraftOwner;
using Arena = DraftOwner::Arena;
using Shape = DraftOwner::Shape;

// Independent coordinates from the released BS4 SRAM and Direct-UB maps.
static_assert(sizeof(dsv41::abi::LaunchDesc) == 632);
static_assert(DraftOwner::ready.offset == 8290304 && DraftOwner::ready.end() == 8300544);
static_assert(DraftOwner::inputs.bytes == 204800 && DraftOwner::reduced.end() == 230400);
static_assert(DraftOwner::output.offset == 40960 && DraftOwner::output.bytes == 1280);
static_assert(dsv41::config::Draft::routed_pitch == 320);
static_assert(DraftOwner::rows == 5 && DraftOwner::workers == 20);
static_assert(Arena::slot == 262144 && Arena::wo.offset == 4194304 && Arena::moe.offset == 4718592);
static_assert(Arena::local_flags.offset == 2048 && Arena::local_epoch.offset == 2624);
static_assert(Arena::route.offset == 6029312 && Arena::route_stride == 256);
static_assert(dsv41::memory::L1Layout<Shape>::hc_a.offset == 393216);

// Include partial groups and a nonzero tail to catch reads past count.
constexpr bool mailbox_contract() {
    dsv41::draft::Route route{};
    for (int i = 0; i < 60; ++i) route.ids[i] = 68 + i;
    for (int count = 0; count <= 60; ++count) {
        route.count = count;
        for (int word = 0; word < (count + 3) / 4; ++word) {
            const auto packed = route.packed_ids(word);
            for (int lane = 0; lane < 4; ++lane) {
                const int index = word * 4 + lane;
                const unsigned id = index < count ? 68 + index : 0;
                if (((packed >> (lane * 8)) & 255u) != id) return false;
            }
        }
    }
    return true;
}
static_assert(mailbox_contract());

// Validate every producer and the two independent round-robin orders.
constexpr bool all_quarters() {
    unsigned global_offset = 0;
    for (unsigned rank = 0; rank < 8; ++rank) {
        unsigned local_offset = 204800;
        for (unsigned worker = 0; worker < 20; ++worker) {
            const unsigned stripe = rank * 5 + worker / 4;
            const unsigned q = worker % 4;
            const unsigned first = (q * Shape::rows) / 4;
            const unsigned row_bytes = DraftOwner::row_bytes;
            const unsigned source = (stripe * Shape::rows + first) * row_bytes;
            const unsigned target = DraftOwner::reduced.offset + ((stripe % 5) * Shape::rows + first) * row_bytes;
            const unsigned flag = DraftOwner::ready.offset + (stripe * 4 + q) * Arena::line;
            if (source != global_offset || target != local_offset) return false;
            if (flag != 8290304 + (rank * 20 + worker) * 64) return false;
            unsigned pulls = 0, publishes = 0;
            for (unsigned t = 0; t < 8; ++t) {
                const unsigned slot = (rank + t + ((source >> 8) & 3)) & 7;
                pulls |= 1u << ((stripe + slot) & 7);
                publishes |= 1u << ((rank + t + worker) & 7);
            }
            if (pulls != 255 || publishes != 255) return false;
            global_offset += DraftOwner::bytes;
            local_offset += DraftOwner::bytes;
        }
        if (local_offset != DraftOwner::reduced.end()) return false;
    }
    return global_offset == DraftOwner::inputs.end();
}

static_assert(all_quarters());

// Original v4 workspace base addresses, independent of the layout formulas.
namespace dsv41::draft {
static_assert(Seed::embedding.offset == 0);
static_assert(Seed::quant.offset == 12288);
static_assert(Seed::coeff.offset == 18432);
static_assert(Seed::scales.offset == 20480);
static_assert(Seed::tile.offset == 22528);
static_assert(Qa::tile.offset == 0);
static_assert(Qa::squares.offset == 6144);
static_assert(Qa::partials.offset == 6400);
static_assert(Qa::inverse.offset == 9216);
static_assert(Qa::norm.offset == 9472);
static_assert(Qa::quant.offset == 9728);
static_assert(Qa::scales.offset == 12800);
static_assert(Qa::cosine.offset == 13056);
static_assert(Qa::sine.offset == 18432);
static_assert(Qa::bf16.offset == 24576);
static_assert(Qb::tile.offset == 0);
static_assert(Qb::bf16.offset == 10240);
static_assert(Qb::cosine.offset == 16384);
static_assert(Qb::sine.offset == 22528);
static_assert(Softmax::scores.offset == 0);
static_assert(Softmax::probabilities.offset == 8192);
static_assert(Softmax::stats.offset == 10240);
static_assert(Merge::output.offset == 0);
static_assert(Merge::trig.offset == 18432);
static_assert(Merge::stats.offset == 24576);
static_assert(Merge::quant.offset == 28672);
static_assert(Merge::scales.offset == 36864);
static_assert(Wo::tile.offset == 0);
static_assert(Wo::quant.offset == 6144);
static_assert(Wo::scales.offset == 9216);
static_assert(Gate::logits.offset == 0);
static_assert(Gate::bias.offset == 2048);
static_assert(Gate::ids.offset == 9728);
static_assert(Gate::weights.offset == 9984);
static_assert(W13::tile.offset == 0);
static_assert(W13::quant.offset == 32768);
static_assert(W13::scales.offset == 40960);
static_assert(W13::weights.offset == 45056);
static_assert(W2::tile.offset == 0);
static_assert(W2::accumulator.offset == 10240);
static_assert(W2::bf16.offset == 17408);
static_assert(W2::sinkhorn.offset == 32768);
static_assert(Sinkhorn::partials.offset == 0 && Sinkhorn::squares.offset == 2560);
static_assert(Sinkhorn::scale.offset == 7680 && Sinkhorn::base.offset == 7936);
static_assert(Sinkhorn::params.offset == 8960 && Sinkhorn::output.offset == 9216);
static_assert(RoutedL1::b.offset == 81920 && RoutedL1::sa.offset == 491520);
static_assert(RoutedL1::sb.offset == 499712 && RoutedL1::sb.end() == 516096);
}  // namespace dsv41::draft
