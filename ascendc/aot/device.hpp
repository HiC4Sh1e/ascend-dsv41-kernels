#pragma once
#include "c_api/asc_simd.h"
#include "acl/acl_rt.h"
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace dsv41::aot {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) || defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)

__aicore__ inline bool is_aic() {
    if ASC_IS_AIC {
        return true;
    }
    return false;
}

template <typename T>
__aicore__ inline void copy_gm2ub_align(__ubuf__ T *dst, __gm__ T *src, uint32_t burst_count, uint32_t burst_len,
                                        uint8_t left_padding_num, uint8_t right_padding_num,
                                        bool enable_constant_pad, uint8_t l2_cache_mode, uint64_t src_stride,
                                        uint32_t dst_stride) {
    if ASC_IS_AIV {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
        // npu_arch_9201 asc_copy_gm2ub_align takes asc_load_l2_cache_mode.
        // The uint8_t overload is a declaration without a .vector body.
        asc_copy_gm2ub_align(dst, src, burst_count, burst_len, left_padding_num, right_padding_num,
                             enable_constant_pad, static_cast<asc_load_l2_cache_mode>(l2_cache_mode), src_stride,
                             dst_stride);
#else
        if constexpr (sizeof(T) == 8) {
            copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)dst, (__gm__ uint8_t *)src, 0, burst_count, burst_len,
                                     left_padding_num * 8, right_padding_num * 8, enable_constant_pad,
                                     l2_cache_mode, src_stride, dst_stride);
        } else {
            copy_gm_to_ubuf_align_v2(dst, src, 0, burst_count, burst_len, left_padding_num, right_padding_num,
                                     enable_constant_pad, l2_cache_mode, src_stride, dst_stride);
        }
#endif
    }
}

template <typename T>
__aicore__ inline void copy_ub2gm_align(__gm__ T *dst, __ubuf__ T *src, uint32_t burst_count, uint32_t burst_len,
                                        uint8_t l2_cache_mode, uint64_t dst_stride, uint32_t src_stride) {
    if ASC_IS_AIV {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
        // npu_arch_9201 asc_copy_ub2gm_align takes asc_store_l2_cache_mode and
        // calls the 12-arg copy_ubuf_to_gm_align_v2. The 8-arg A5 intrinsic
        // does not support dav-9201.
        asc_copy_ub2gm_align(dst, src, burst_count, burst_len, static_cast<asc_store_l2_cache_mode>(l2_cache_mode),
                             dst_stride, src_stride);
#else
        copy_ubuf_to_gm_align_v2((__gm__ void *)dst, (__ubuf__ void *)src, 0, burst_count, burst_len, l2_cache_mode,
                                 dst_stride, src_stride);
#endif
    }
}

// FIXPIPE extensions: preserve ND/DN, INT4 and Hybrid support across supported SDKs.
template <typename DstT, typename SrcT>
__aicore__ inline void
asc_copy_l0c2gm(__gm__ DstT *dst, __cc__ SrcT *src, uint16_t n_size, uint16_t m_size, uint32_t dst_stride,
                uint16_t src_stride, uint8_t l2_cache_mode, uint8_t enable_clip_relu_pre, uint8_t unit_flag_mode,
                uint64_t quant_pre_mode, uint8_t relu_pre_mode, bool enable_channel_split, bool enable_nz2nd,
                uint64_t quant_post, uint8_t relu_post, bool clip_relu_post, uint8_t eltwise_op,
                bool eltwise_antq_en, bool c0_pad_en, bool broadcast_en, bool enable_nz2dn) {
    if ASC_IS_AIC {
        if constexpr (__is_same(DstT, int4b_t)) {
            copy_matrix_cc_to_gm_s4((__gm__ void *)dst, src, 0, n_size, m_size, dst_stride, src_stride,
                                    l2_cache_mode, enable_clip_relu_pre, unit_flag_mode,
                                    static_cast<QuantMode_t>(quant_pre_mode), relu_pre_mode, enable_channel_split,
                                    enable_nz2nd, static_cast<QuantMode_post>(quant_post), relu_post,
                                    clip_relu_post, false, eltwise_op, eltwise_antq_en, false, c0_pad_en, false,
                                    broadcast_en, enable_nz2dn);
        } else {
            copy_matrix_cc_to_gm(dst, src, 0, n_size, m_size, dst_stride, src_stride, l2_cache_mode,
                                 enable_clip_relu_pre, unit_flag_mode, static_cast<QuantMode_t>(quant_pre_mode),
                                 relu_pre_mode, enable_channel_split, enable_nz2nd,
                                 static_cast<QuantMode_post>(quant_post), relu_post, clip_relu_post, false,
                                 eltwise_op, eltwise_antq_en, false, c0_pad_en, false, broadcast_en, enable_nz2dn);
        }
    }
}

template <typename DstT, typename SrcT>
__aicore__ inline void
asc_copy_l0c2ub(__ubuf__ DstT *dst, __cc__ SrcT *src, uint16_t n_size, uint16_t m_size, uint32_t dst_stride,
                uint16_t src_stride, uint8_t dual_dst_ctrl, bool sub_blockid, uint8_t enable_clip_relu_pre,
                uint8_t unit_flag_mode, uint64_t quant_pre_mode, uint8_t relu_pre_mode, bool enable_channel_split,
                bool enable_nz2nd, uint64_t quant_post, uint8_t relu_post, bool clip_relu_post, uint8_t eltwise_op,
                bool eltwise_antq_en, bool c0_pad_en, bool broadcast_en, bool enable_nz2dn) {
    if ASC_IS_AIC {
        if constexpr (__is_same(DstT, int4b_t)) {
            copy_matrix_cc_to_ub_s4((__ubuf__ void *)dst, src, 0, n_size, m_size, dst_stride, src_stride,
                                    dual_dst_ctrl, sub_blockid, enable_clip_relu_pre, unit_flag_mode,
                                    static_cast<QuantMode_t>(quant_pre_mode), relu_pre_mode, enable_channel_split,
                                    enable_nz2nd, static_cast<QuantMode_post>(quant_post), relu_post,
                                    clip_relu_post, false, eltwise_op, eltwise_antq_en, false, c0_pad_en, false,
                                    broadcast_en, enable_nz2dn);
        } else {
            copy_matrix_cc_to_ub(dst, src, 0, n_size, m_size, dst_stride, src_stride, dual_dst_ctrl, sub_blockid,
                                 enable_clip_relu_pre, unit_flag_mode, static_cast<QuantMode_t>(quant_pre_mode),
                                 relu_pre_mode, enable_channel_split, enable_nz2nd,
                                 static_cast<QuantMode_post>(quant_post), relu_post, clip_relu_post, false,
                                 eltwise_op, eltwise_antq_en, false, c0_pad_en, false, broadcast_en, enable_nz2dn);
        }
    }
}

#endif
__aicore__ inline uint16_t get_ffts_config(uint16_t flagId, uint16_t mode) {
    constexpr uint16_t SYNC_MODE_SHIFT_VALUE = 4;
    constexpr uint16_t SYNC_FLAG_SHIFT_VALUE = 8;
    return 0x1 + ((mode & 0x3) << SYNC_MODE_SHIFT_VALUE) + ((flagId & 0xf) << SYNC_FLAG_SHIFT_VALUE);
}

__aicore__ inline void reset_pipes() {
    asc_init();
    asc_set_ctrl(0x1000000000000008ULL | (asc_get_ctrl() & (1ULL << 48))); // reset CTRL like AscendC InitSocState
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_gm2ub_loop_size(1, 1);
    asc_set_ub2gm_loop_size(1, 1);
    asc_set_l0c2gm_config(0, 0, false);
    asc_set_l0c2gm_nz2nd(0, 0, 0);
    asc_set_l0c_copy_prequant(0);
    asc_set_l0c2gm_quant_post(0);
    asc_set_l0c2gm_relu_alpha(0);
    float lrelu_alpha = 0.0f;
    asc_set_l0c2gm_lrelu_alpha(lrelu_alpha);
    asc_set_l0c2gm_channel_para(0);
    asc_set_copy_pad_val(static_cast<uint32_t>(0));
    asc_set_ndim_pad_value(static_cast<uint32_t>(0));
    asc_set_gm2l1_pad(static_cast<uint32_t>(0));
    asc_set_l13d_padding(static_cast<uint64_t>(0));
    asc_set_l12l0_padding_val(static_cast<uint64_t>(0));
}
} // namespace dsv41::aot
using namespace dsv41::aot;
