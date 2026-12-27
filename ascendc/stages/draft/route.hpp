#pragma once

#include "config/draft.hpp"

namespace dsv41::draft {

// Stage 4 publishes four expert IDs per mailbox word. Stage 5 reads the
// same sorted prefix directly. Never read past count in the final word.
struct Route {
    static_assert(config::Draft::experts <= 256);
    int32_t count = 0;
    int32_t ids[config::Draft::Shape::max_active];

    constexpr uint32_t packed_ids(int32_t group) const {
        const int32_t first = group * 4;
        return id_or_zero(first) | (id_or_zero(first + 1) << 8) |
               (id_or_zero(first + 2) << 16) | (id_or_zero(first + 3) << 24);
    }

private:
    constexpr uint32_t id_or_zero(int32_t index) const {
        return index < count ? static_cast<uint32_t>(ids[index]) : 0u;
    }
};

}  // namespace dsv41::draft
