#pragma once

#include "../config/draft.hpp"
#include "layout.hpp"

namespace dsv41::memory {

// BF16 quarters stay in the producing page. A consumer can pull a quarter
// as soon as its flag arrives, independently of its three neighbours.
struct DraftOwner {
    using Shape = config::Draft::Shape;
    using Arena = DirectUbArena<Shape>;
    using Ub = UbLayout<Shape>;
    static constexpr unsigned workers = Arena::stripes_per_rank * Arena::quarters;
    static constexpr unsigned rows = Shape::rows / Arena::quarters;
    static constexpr unsigned row_bytes = Shape::stripe_columns * sizeof(uint16_t);
    static constexpr unsigned bytes = rows * row_bytes;

    // Relative to each WO or MoE page. The flags follow Verify's control region.
    static constexpr Region inputs{0, Shape::stripes * Shape::stripe_bytes};
    static constexpr Region reduced = inputs.next(Arena::stripes_per_rank * Shape::stripe_bytes);
    static constexpr Region ready = Arena::owner_sync.next(Shape::ranks * workers * Arena::line);
    static constexpr Region output = Ub::peers.next(bytes);
    static_assert(Shape::rows % Arena::quarters == 0 && workers == 20);
    static_assert(fits({0, Arena::slot}, inputs, reduced));
    static_assert(fits(Arena::kUpper4MiB, Arena::owner_sync, ready));
    static_assert(fits(Ub::arena, Ub::peers, output, Ub::y));
};

}  // namespace dsv41::memory
