#pragma once

// Direct-UB 8-rank barrier (AIV scalar)

__aicore__ __forceinline__ void res_ub_local8_parallel(__gm__ const uint64_t *peer_ptrs, uint64_t local_base,
                                                       int32_t my_rank, int32_t peer_idx, int32_t epoch) {
    const int32_t node_base = my_rank & ~7;
    const int32_t lr = my_rank & 7;
    if (peer_idx == lr) return;
    const uint32_t my_off = kResLocalFlags + static_cast<uint32_t>(lr) * 64u;
    asc_store_dev(reinterpret_cast<__gm__ int32_t *>(peer_ptrs[node_base + peer_idx] + my_off), epoch);
    auto *flag_ptr =
        reinterpret_cast<__gm__ int32_t *>(local_base + kResLocalFlags + static_cast<uint32_t>(peer_idx) * 64u);
    uint64_t start_clk = static_cast<uint64_t>(asc_get_system_cycle());
    while (true) {
        int32_t v = asc_load_dev(flag_ptr);
        if (v >= epoch) break;
        if (static_cast<uint64_t>(asc_get_system_cycle()) - start_clk >= kResTimeoutClk) return;
    }
}
