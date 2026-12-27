#pragma once

// Map each request to its own CA plane and layer within that plane.
__aicore__ __forceinline__ int32_t bs4_ca_plane_idx(int32_t abs_layer) {
    return (abs_layer >= 8) + (abs_layer >= 14) + (abs_layer >= 20);
}
__aicore__ __forceinline__ int32_t bs4_ca_layer_idx(int32_t abs_layer) {
    return (abs_layer >= 8) + (abs_layer >= 14) + (abs_layer >= 20) + (abs_layer >= 24) + (abs_layer >= 28) +
           (abs_layer >= 32) + (abs_layer >= 36);
}
__aicore__ __forceinline__ __gm__ bfloat16_t *bs4_req_ring_ptr(__gm__ uint64_t *req_desc,
                                                               __gm__ bfloat16_t *fallback_swa, uint64_t ring_stride_b,
                                                               uint32_t req, int32_t abs_layer) {
    if (req_desc != nullptr) {
        const uint64_t base = asc_load_dev(req_desc + req * static_cast<unsigned>(dsv41::abi::RequestCol::COUNT) +
                                           static_cast<unsigned>(dsv41::abi::RequestCol::RINGS));
        return reinterpret_cast<__gm__ bfloat16_t *>(base + static_cast<uint64_t>(abs_layer) * 134ull * 512ull * 2ull);
    }
    return reinterpret_cast<__gm__ bfloat16_t *>(reinterpret_cast<uint64_t>(fallback_swa) +
                                                 static_cast<uint64_t>(req) * ring_stride_b);
}
__aicore__ __forceinline__ __gm__ bfloat16_t *
bs4_req_ca_kv_ptr(__gm__ uint64_t *req_desc, __gm__ bfloat16_t *fallback_ca_kv, uint32_t req, int32_t abs_layer) {
    if (req_desc != nullptr) {
        const uint64_t p =
            asc_load_dev(req_desc + req * static_cast<unsigned>(dsv41::abi::RequestCol::COUNT) +
                         static_cast<unsigned>(dsv41::abi::RequestCol::CA_PLANE) + bs4_ca_plane_idx(abs_layer));
        if (p != 0ull) return reinterpret_cast<__gm__ bfloat16_t *>(p);
    }
    return fallback_ca_kv;
}
__aicore__ __forceinline__ __gm__ int32_t *
bs4_req_ca_idx_ptr(__gm__ uint64_t *req_desc, __gm__ int32_t *fallback_ca_idx, uint32_t req, int32_t abs_layer) {
    if (req_desc != nullptr) {
        const uint64_t p =
            asc_load_dev(req_desc + req * static_cast<unsigned>(dsv41::abi::RequestCol::COUNT) +
                         static_cast<unsigned>(dsv41::abi::RequestCol::CA_INDEX) + bs4_ca_layer_idx(abs_layer));
        if (p != 0ull) return reinterpret_cast<__gm__ int32_t *>(p);
    }
    return fallback_ca_idx + static_cast<int64_t>(req) * 6 * 512;
}
__aicore__ __forceinline__ const __gm__ uint64_t *
bs4_req_ca_addr_ptr(__gm__ uint64_t *req_desc, __gm__ int32_t *fallback_first_ca_idx, uint32_t req) {
    if (req_desc != nullptr) {
        const uint64_t p = asc_load_dev(req_desc + req * static_cast<unsigned>(dsv41::abi::RequestCol::COUNT) +
                                        static_cast<unsigned>(dsv41::abi::RequestCol::CA_ADDRESS));
        if (p != 0ull) return reinterpret_cast<const __gm__ uint64_t *>(p);
    }
    return reinterpret_cast<const __gm__ uint64_t *>(fallback_first_ca_idx);
}
