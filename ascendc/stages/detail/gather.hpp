#pragma once

// Each worker packs its own CA rows. Alternate two 16-row buffers so MTE3 drains before reuse.
__aicore__ __attribute__((noinline)) void res_gather_ca(
    __gm__ int32_t *li_ca_idx, __gm__ bfloat16_t *li_kv_ca_src, __gm__ bfloat16_t *kv_ca_packed, uint32_t worker,
    uint32_t span, asc_load_l2_cache_mode src_l2 = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    const uint32_t first = worker * span;
    const uint32_t end = first + span;
    auto *idx = reinterpret_cast<__ubuf__ int32_t *>(Scratch::Gather::indices.offset);
    auto *rows = reinterpret_cast<__ubuf__ bfloat16_t *>(Scratch::Gather::rows.offset);
    asc_copy_gm2ub_align(idx, li_ca_idx + first, span * 4u);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID4);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID4);
    const uint32_t batches = (end - first + 15u) / 16u;
    for (uint32_t t = 0; t < batches; ++t) {
        event_t ev = static_cast<event_t>(EVENT_ID4 + (t & 1u));
        auto *buf = rows + (t & 1u) * 8192u;
        const uint32_t start = first + t * 16u;
        const uint32_t count = end - start < 16u ? end - start : 16u;
        if (t >= 2u) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev);
        for (uint32_t j = 0; j < count; ++j) {
            int32_t pos = idx[start - first + j];
            if (pos < 0) pos = 0;
            asc_copy_gm2ub_align(buf + j * 512u, li_kv_ca_src + static_cast<int64_t>(pos) * 512, 1u, 1024u, 0, 0, false,
                                 src_l2, 0u, 0u);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev);
        asc_copy_ub2gm_align(kv_ca_packed + start * 512u, buf, count * 1024u);
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev);
    }
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    if (batches > 1u) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
}
