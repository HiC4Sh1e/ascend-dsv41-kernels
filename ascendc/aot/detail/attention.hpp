// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "c_api/asc_simd.h"
#include "c_api/scalar_compute/scalar_compute.h"
#include "acl/acl_rt.h"
#include <cstdint>

namespace dsv41::attention::detail {
#ifdef DSV41_VERIFY_EIGHT_ROWS
constexpr int ProjectionRows = 8;
#else
constexpr int ProjectionRows = 6;
#endif
__aicore__ inline void init() {
    asc_init();
    if ASCEND_IS_AIV {
        asc_set_gm2ub_loop_size(1, 1);
        asc_set_ub2gm_loop_size(1, 1);
    }
    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();
        asc_set_gm2l1_loop_size(1, 1);
        asc_set_l0c2gm_config(0, 0, false);
    }
}

template<pipe_t From, pipe_t To, event_t Id = EVENT_ID0>
__aicore__ inline void fence() {
    set_flag(From, To, Id);
    wait_flag(From, To, Id);
}

// Burst lengths and both row pitches are in bytes, including packed FP4.
__aicore__ inline void read(__ubuf__ void* dst, __gm__ void* src, int bytes, int policy = 0,
                            int rows = 1, int gmPitch = 0, int ubPitch = 0) {
    copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t*)dst, (__gm__ uint8_t*)src, 0, rows, bytes,
                             0, 0, false, policy, gmPitch, ubPitch);
}

__aicore__ inline void write(__gm__ void* dst, __ubuf__ void* src, int bytes, int policy = 0,
                             int rows = 1, int gmPitch = 0, int ubPitch = 0) {
    copy_ubuf_to_gm_align_v2(dst, src, 0, rows, bytes, policy, gmPitch, ubPitch);
}
}  // namespace dsv41::attention::detail
