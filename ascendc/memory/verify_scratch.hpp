#pragma once

#include "layout.hpp"

namespace dsv41::memory {

// Each map describes one live set below the persistent residual. Sizes include
// reserved padding. Cube stores and vector consumers must use the same bases.
template <class Cfg>
struct VerifyScratch {
    static_assert(Cfg::verify && Cfg::ranks == 8);
    using Shared = UbLayout<Cfg>;
    using Max = PresetBS4Verify32C;
    static constexpr Region transient{0, Shared::residual.offset};
    static constexpr unsigned lanes = 64 * sizeof(float);
    static constexpr unsigned trig_bytes = Max::rows * lanes;

    struct Qa {
        static constexpr Region tile{0, Max::bm * lanes};
        static constexpr Region squares = tile.next(lanes);
        static constexpr Region partials = squares.next(20 * Cfg::row_stride * sizeof(float));
        static constexpr Region inverse = partials.next(lanes, KiB);
        static constexpr Region norm = inverse.next(lanes);
        static constexpr Region quant = norm.next(14 * lanes);
        static constexpr Region exponents = quant.next(KiB);
        static constexpr Region scales = exponents.next(lanes);
        static constexpr Region cosine = scales.next(trig_bytes);
        static constexpr Region sine = cosine.next(trig_bytes);
        static constexpr Region bf16 = sine.next(Max::stripe_bytes);
        static_assert(fits(transient, tile, squares, partials, inverse, norm, quant,
                           exponents, scales, cosine, sine, bf16));
    };

    struct Qb {
        static constexpr Region tile{0, Max::bm * Max::stripe_columns * sizeof(float)};
        static constexpr Region bf16 = tile.next(tile.bytes / 2);
        static constexpr Region cosine = bf16.next(trig_bytes, KiB);
        static constexpr Region sine = cosine.next(trig_bytes, 8 * KiB);
        static_assert(fits(transient, tile, bf16, cosine, sine));
    };

    struct Mla {
        static constexpr Region scores{0, 16 * 128 * sizeof(float)};
        static constexpr Region probabilities = scores.next(8 * 128 * sizeof(uint16_t));
        static constexpr Region stats = probabilities.next(lanes);
        // Optional index exchange; its buffer survives until the copy drains.
        static constexpr Region exchange{32 * KiB, 6 * KiB};
        static_assert(fits(transient, scores, probabilities, stats, exchange));

        // Two request slots alternate during the merge.
        static constexpr Region output{0, 2 * 4096 * sizeof(uint16_t)};
        static constexpr Region partials = output.next(2 * 512 * sizeof(float));
        static constexpr Region trig = partials.next(partials.bytes);
        static constexpr Region quant = trig.next(2 * 2048);
        static constexpr Region scales = quant.next(2 * 128 * sizeof(uint16_t));
        static constexpr Region packed = scales.next(2 * Cfg::bm * sizeof(uint16_t), KiB);
        static_assert(fits(transient, output, partials, trig, quant, scales, packed, exchange));
    };

    struct Wo {
        static constexpr Region tile{0, Max::bm * lanes};
        static constexpr Region quant = tile.next(4 * KiB);
        static constexpr Region scales = quant.next(lanes);
        static_assert(fits(transient, tile, quant, scales));
    };

    struct Gate {
        static constexpr Region logits{0, 2 * KiB};
        static constexpr Region bias = logits.next(2 * KiB);
        // Fixed top-k result slots consumed by the gate SIMD helper.
        static constexpr Region ids{38 * lanes, lanes};
        static constexpr Region weights = ids.next(lanes);
        static_assert(fits(transient, logits, bias, ids, weights));
    };

    struct W13 {
        static constexpr Region tile{0, 2 * Max::bm * 128 * sizeof(float)};
        static constexpr Region quant = tile.next(2 * 4096);
        static constexpr Region exponents = quant.next(4 * KiB);
        static constexpr Region scales = exponents.next(2 * 128 * sizeof(uint16_t));
        // Gate IDs and probabilities remain live through weight extraction.
        static constexpr Region common{Shared::weights.offset, lanes};
        static constexpr Region current = common.next(lanes);
        static_assert(fits(Shared::weights, common, current));
        static_assert(fits(transient, tile, quant, exponents, scales, Shared::route_ids,
                           Shared::route_probs, Shared::experts, common, current));
    };

    struct W2 {
        static constexpr Region tile{0, 2 * Max::bm * 80 * sizeof(float)};
        // SIMD accumulates padded 128-column rows, while Cube emits 80.
        static constexpr Region accumulator = tile.next(Max::rows * Max::stripe_columns * sizeof(float));
        static constexpr Region bf16 = accumulator.next(Max::stripe_bytes, 4 * KiB);
        static_assert(fits(transient, tile, accumulator, bf16));
    };

    struct Engram {
        static constexpr unsigned row = kHiddenSize * sizeof(uint16_t);
        static constexpr Region hidden{0, row};
        static constexpr Region key = hidden.next(row);
        static constexpr Region value = key.next(row);
        static constexpr Region weights = value.next(kHiddenSize * sizeof(float));
        static constexpr Region stats = weights.next(lanes);
        static_assert(fits(transient, hidden, key, value, weights, stats));
    };

    struct Gather {
        static constexpr Region indices{16 * KiB, 512 * sizeof(int32_t)};
        static constexpr Region rows = indices.next(2 * 16 * 512 * sizeof(uint16_t));
        static_assert(fits(transient, indices, rows));
    };

    // Sinkhorn alternates with the W2 accumulator. Both callers share this map.
    struct Sinkhorn {
        static constexpr Region partials{0, 20 * Cfg::row_stride * sizeof(float)};
        static constexpr Region squares = partials.next(Cfg::stripes * lanes);
        static constexpr Region scale = squares.next(lanes);
        static constexpr Region base = scale.next(KiB);
        static constexpr Region parameters = base.next(lanes);
        static constexpr Region output = parameters.next(Cfg::row_stride * sizeof(float));
        static constexpr unsigned alternate = W2::accumulator.end();
        static_assert(fits({0, alternate}, partials, squares, scale, base, parameters, output));
        static_assert(alternate + output.end() <= transient.end());
    };

    // Generated CA kernels share this exact byte allocation at phase boundaries.
    static constexpr Region ca{0, 143520};
    static_assert(fits(transient, ca));

    // Legacy two-node exchange overlays peer data. TP8 never enters it.
    static constexpr Region cross_node{12 * KiB, 2 * Cfg::fp8_peer_stride};
    static_assert(fits(Shared::peers, cross_node));
};

}  // namespace dsv41::memory
