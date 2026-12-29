#pragma once
#include <cstdint>

// Appended at byte 376 only for a fused entry point. All GM addresses
// are retained by the host object for the lifetime of its graph.
struct R6Extra {
    uint64_t head_q, head_sf, head_slot;
    uint64_t head_pv, head_pi, head_ag;
    uint64_t taps, main_q, main_sf, main_x, main_xsf, main_ag;
    uint64_t mk_slot, embed, mk_head, seed, mk_pv, mk_pi, scratch, tokens;
    int32_t vocab_start, valid, vocab, reserved;
};
static_assert(sizeof(R6Extra) == 176);
