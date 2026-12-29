// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace dsv41::aot::track_f {
enum class Variant { Head, Tail, Draft, Draft7, M1, DraftW4A8, Draft7W4A8 };
enum class Front : int64_t { Project, Consumer, ExternalQuery };

// The descriptor is populated by build_fused_group_descriptor. The first
// 34 words are common to all layers. Only M1 allocates the trailing four.
struct Layer {
    int64_t qkv, qkvScale, queryGamma, keyGamma, queryB, queryBScale;
    int64_t localCache, sinks;
    int64_t outputA, outputAScale, outputB, outputBScale;
    int64_t attentionProjection, attentionScale, attentionBias, attentionGamma;
    int64_t gate, textBias, visualBias, sharedUp, sharedUpScale;
    int64_t routedUp, routedUpScale, routedDown, routedDownScale;
    int64_t sharedDown, sharedDownScale;
    int64_t expertProjection, expertScale, expertBias, expertGamma;
    int64_t pageStride, blockTable, slots;
};
struct ConsumerLayer {
    Layer layer;
    Front front;
    int64_t indexQuery, indexScale, indexWeight;
};
static_assert(sizeof(Layer) == 34 * sizeof(int64_t));
static_assert(sizeof(ConsumerLayer) == 38 * sizeof(int64_t));

struct Chain {
    int64_t layers;
    int64_t initial, ping, pong, output;
    int64_t initialQuery, projectedQuery;
};
struct Step {
    int64_t input, output, query;
    Front front;
    bool boundary;
};

template<Variant Mode, int Cubes>
struct Schedule {
    static constexpr bool w4a8 = Mode == Variant::DraftW4A8 || Mode == Variant::Draft7W4A8;
    static constexpr bool draft = Mode == Variant::Draft || Mode == Variant::Draft7 || w4a8;
    static constexpr bool consumer = Mode == Variant::M1;
    static constexpr bool boundary = Mode != Variant::Head;
    static constexpr int rows = (Mode == Variant::Draft || Mode == Variant::DraftW4A8) ? 5 : (Mode == Variant::Draft7 || Mode == Variant::Draft7W4A8) ? 7 : 6;
    static constexpr int experts = draft ? 128 : 384;
    static constexpr int routes = draft ? rows * 3 : 36;
    static constexpr int cubes = Cubes;
    static constexpr int vectors = Cubes * 2;
    static_assert(Cubes == 28 || Cubes == 32 || Cubes == 36);
    static_assert(!consumer || Cubes == 32);

    // The final layer of a boundary group produces the expert result only.
    // Its predecessor must write the externally visible residual directly.
    __aicore__ static constexpr Step step(const Chain& chain, int64_t index, Front kind) {
        const bool first = index == 0;
        const bool last = index + 1 == chain.layers;
        const bool odd = index & 1;
        const bool external = first && !draft;
        const int64_t input = first ? chain.initial : boundary && last ? chain.output
                                                                    : odd ? chain.ping : chain.pong;
        const bool publish = index + 1 + int(boundary) >= chain.layers;
        const int64_t output = publish ? chain.output : odd ? chain.pong : chain.ping;
        return {input, output, external ? chain.initialQuery : chain.projectedQuery,
                consumer ? kind : external ? Front::ExternalQuery : Front::Project, boundary && last};
    }
};
} // namespace dsv41::aot::track_f
