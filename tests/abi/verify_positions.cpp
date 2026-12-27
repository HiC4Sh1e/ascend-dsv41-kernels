#define DSV41_VERIFY_BATCH 2
#include "config/verify.hpp"

// The last row determines whether the request can use linear CA. Exercise
// both sides of the two thresholds, including masked requests and 1M SWA.
constexpr bool matches_layer_reference(int pos0, int pos1, unsigned valid) {
    const int last[] = {pos0, pos1};
    unsigned slots = 0;
    for (unsigned phase = 0; phase < Cfg::phases; ++phase) {
        const unsigned first = Cfg::phase_start(phase);
        if (Cfg::refresh_linear_slots(first)) {
            slots = 0;
            for (unsigned r = 0; r < Cfg::batch; ++r)
                if ((last[r] + 1) / Cfg::position_stride(first) <= 512) slots |= 1u << r;
        }
        for (unsigned layer = first; layer < Cfg::phase_start(phase + 1); ++layer) {
            const int stride = layer < 20 ? 2 : 1;
            const unsigned expected = ((pos0 + 1) / stride <= 512 ? 1u : 0u)
                                    | ((pos1 + 1) / stride <= 512 ? 2u : 0u);
            if (slots != expected) return false;
            for (unsigned mode = 0; mode < 4; ++mode) {
                const bool linear = mode != 2 && (valid & ~slots) == 0;
                const bool reference = mode != 2 && (valid & expected) == valid;
                if (linear != reference) return false;
            }
        }
    }
    return true;
}

constexpr bool all_masks() {
    constexpr int positions[] = {0, 510, 511, 512, 1023, 1024, 1025, 1048499};
    for (int a : positions)
        for (int b : positions)
            for (unsigned valid = 0; valid < 4; ++valid)
                if (!matches_layer_reference(a, b, valid)) return false;
    return true;
}

static_assert(Cfg::batch == 2 && Cfg::bm == 16);
static_assert(all_masks());
