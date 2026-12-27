#pragma once
#include "memory/draft_owner.hpp"

namespace dsv41::draft {

using memory::fits;
using memory::KiB;
using memory::Region;
using Ub = memory::DraftOwner::Ub;

// Regions reserve producer padding as well as data. Only regions in the
// same fits() call are simultaneously live. The residual survives S1..S6.
constexpr Region transient{0, Ub::residual.offset};
constexpr unsigned lanes = 64 * sizeof(float);

struct Seed {
    static constexpr Region embedding{0, 12 * KiB};
    static constexpr Region quant = embedding.next(6 * KiB);
    static constexpr Region coeff = quant.next(2 * KiB);
    static constexpr Region scales = coeff.next(2 * KiB);
    static constexpr Region tile = scales.next(1 * KiB);
    static_assert(fits(transient, embedding, quant, coeff, scales, tile));
};

struct Qa {
    static constexpr Region tile{0, 6 * KiB};
    static constexpr Region squares = tile.next(lanes);
    static constexpr Region partials = squares.next(11 * lanes);
    static constexpr Region inverse = partials.next(lanes);
    static constexpr Region norm = inverse.next(lanes);
    static constexpr Region quant = norm.next(3 * KiB);
    static constexpr Region scales = quant.next(lanes);
    static constexpr Region cosine = scales.next(21 * lanes);
    static constexpr Region sine = cosine.next(6 * KiB);
    static constexpr Region bf16 = sine.next(6 * KiB);
    static_assert(fits(transient, tile, squares, partials, inverse, norm, quant, scales, cosine, sine, bf16));
};

struct Qb {
    static constexpr Region tile{0, 10 * KiB};
    static constexpr Region bf16 = tile.next(6 * KiB);
    static constexpr Region cosine = bf16.next(6 * KiB);
    static constexpr Region sine = cosine.next(6 * KiB);
    static_assert(fits(transient, tile, bf16, cosine, sine));
};

struct Softmax {
    static constexpr Region scores{0, 8 * KiB};
    static constexpr Region probabilities = scores.next(2 * KiB);
    static constexpr Region stats = probabilities.next(lanes);
    static_assert(fits(transient, scores, probabilities, stats));
};

struct Merge {
    static constexpr Region output{0, 18 * KiB};
    static constexpr Region trig = output.next(6 * KiB);
    static constexpr Region stats = trig.next(4 * KiB);
    static constexpr Region quant = stats.next(8 * KiB);
    static constexpr Region scales = quant.next(lanes);
    static_assert(fits(transient, output, trig, stats, quant, scales));
};

struct Wo {
    static constexpr Region tile{0, 6 * KiB};
    static constexpr Region quant = tile.next(3 * KiB);
    static constexpr Region scales = quant.next(lanes);
    static_assert(fits(transient, tile, quant, scales));
};

struct Gate {
    static constexpr Region logits{0, 2 * KiB};
    static constexpr Region bias = logits.next(30 * lanes);
    static constexpr Region ids = bias.next(lanes);
    static constexpr Region weights = ids.next(lanes);
    static_assert(fits(transient, logits, bias, ids, weights));
};

struct W13 {
    static constexpr Region tile{0, 32 * KiB};
    static constexpr Region quant = tile.next(8 * KiB);
    static constexpr Region scales = quant.next(4 * KiB);
    static constexpr Region weights = scales.next(lanes);
    static_assert(fits(transient, tile, quant, scales, weights));
};

struct W2 {
    static constexpr Region tile{0, 10 * KiB};
    static constexpr Region accumulator = tile.next(7 * KiB);
    static constexpr Region bf16 = accumulator.next(15 * KiB);
    static constexpr Region sinkhorn = bf16.next(37 * lanes);
    static_assert(fits(transient, tile, accumulator, bf16, sinkhorn));
};

// During MLA the reduction starts at zero. During W2 it shares the same
// relative layout but must start above the live BF16 accumulator.
struct Sinkhorn {
    static constexpr Region partials{0, 20 * 32 * sizeof(float)};
    static constexpr Region squares = partials.next(40 * 32 * sizeof(float));
    static constexpr Region scale = squares.next(lanes);
    static constexpr Region base = scale.next(KiB);
    static constexpr Region params = base.next(lanes);
    static constexpr Region output = params.next(lanes);
    static_assert(fits({0, W2::sinkhorn.bytes}, partials, squares, scale, base, params, output));
};

// Eight cyclic slots, four B panels prefetched. Each panel has independent
// A, B and scale positions, consumed in identical order on each rank.
struct RoutedL1 {
    static constexpr unsigned slots = 8;
    static constexpr unsigned ahead = 4;
    static constexpr unsigned a_stride = 10 * KiB;
    static constexpr unsigned b_stride = 50 * KiB;
    static constexpr unsigned sa_stride = KiB;
    static constexpr unsigned sb_stride = 2 * KiB;
    static constexpr Region a{0, slots * a_stride};
    static constexpr Region b = a.next(slots * b_stride);
    static constexpr Region sa = b.next(slots * sa_stride);
    static constexpr Region sb = sa.next(slots * sb_stride);
    static_assert(fits(memory::L1Layout<config::Draft::Shape>::bank, a, b, sa, sb));
};

} // namespace dsv41::draft
