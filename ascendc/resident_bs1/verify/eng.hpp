#pragma once
// Private region in this runner's 8 MiB DirectUbContext. The inherited
// resident protocol and its counters are bounded by the original 4 MiB.
namespace w12eng {
constexpr uint64_t base = 62ull * 65536u;
constexpr uint64_t seq = base + 65536u;
constexpr uint64_t ready = seq + 1024u;
static constexpr uint32_t kEngM = static_cast<uint32_t>(kResM);
static constexpr uint32_t kEngRows2 = 2u * kEngM;
static constexpr uint32_t kEngWireDataB = kEngRows2 * 768u;
static constexpr uint32_t kEngWireTotalB = kEngWireDataB + kEngRows2 * 24u;
static_assert(kEngM * 3200u * 2u < 65536u && base + 98304u + kEngWireTotalB <= 4ull * 1024u * 1024u && ready + 8u*64u < 4ull * 1024u * 1024u);

__aicore__ __forceinline__ void project(const __gm__ uint64_t* packet, uint64_t local, uint32_t id) {
    if (id >= 25u) return;
    constexpr l1_ptr<float8_e4m3_t, Major::K> a(16,1024,0);
    constexpr l1_ptr<float8_e4m3_t, Major::K> b(128,1024,a.offset(6));
    constexpr l1_ptr<int16_t> sa(16,96,b.offset(3));
    constexpr l1_ptr<int16_t> sb(128,96,sa.offset(1));
    static_assert(sb.offset(1) <= 524288u);
    constexpr l0a_ptr<float8_e4m3_t> la(16,256);
    constexpr l0b_ptr<float8_e4m3_t> lb(128,256);
    constexpr l0c_ptr<float> lc(16,128);
    const gm_ptr<float8_e4m3_t, Major::K> x(6144u,packet[0]);
    const gm_ptr<int16_t, Major::K> xs(96u,packet[1]);
    const gm_ptr<float8_e4m3_t, Major::K> w(6144u,packet[2]);
    const gm_ptr<int16_t, Major::MN> ws(3200u,packet[3]);
    constexpr auto mode = asc_load_l2_cache_mode::NOTALLOC_KEEP;
    asc_set_mmad_direction_n();
    res_init_nz_copy();
    copy_gm_to_l1_mx(sa[0],xs.index(0,0),kEngM,96u);
    res_load_sf_b(true,sb[0],ws,id*128u,0,128u,96u,1u,mode);
    for (uint32_t i=0; i<3; ++i) {
        copy_gm_to_l1(a[i],x.index(0,i*1024u),kEngM,1024u);
        res_load_w_b(true,b[i],w,id*128u,i*1024u,128u,1024u,mode);
        asc_sync_notify(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(i));
    }
    set_flags<PIPE_M,PIPE_MTE1,2>();
    auto c = lc.as_mad_aligned(kEngM,128u);
    for (uint32_t i=0; i<6; ++i) {
        const uint32_t t = i%3u;
        const auto ev = static_cast<event_t>(t);
        asc_sync_wait(PIPE_MTE2,PIPE_MTE1,ev);
        #pragma unroll
        for (uint32_t j=0; j<4u; ++j) {
            uint16_t y = static_cast<uint16_t>(16u*i + 4u*j);
            auto av = la[j&1u].as_mad_aligned(kEngM,256u);
            auto bv = lb[j&1u].as_mad_aligned(128u,256u);
            const auto slot = static_cast<event_t>(j&1u);
            asc_sync_wait(PIPE_M,PIPE_MTE1,slot);
            copy_l1_to_l0a(av,a[i],0,j*256u);
            copy_l1_to_l0b(bv,b[t],0,j*256u);
            copy_l1_to_l0a_mx(av,sa[0],0,y,256u);
            copy_l1_to_l0b_mx(bv,sb[0],0,y,256u);
            asc_sync_notify(PIPE_MTE1,PIPE_M,slot);
            asc_sync_wait(PIPE_MTE1,PIPE_M,slot);
            mad(c,av,bv,kEngM,128u,256u,i==5u && j==3u ? asc_unit_flag_mode::ENABLE_UPDATE :
                asc_unit_flag_mode::ENABLE_KEEP,i==0u && j==0u);
            asc_sync_notify(PIPE_M,PIPE_MTE1,slot);
        }
        if (i<3u) {
            asc_sync_notify(PIPE_MTE1,PIPE_MTE2,ev);
            asc_sync_wait(PIPE_MTE1,PIPE_MTE2,ev);
            copy_gm_to_l1(a[i+3u],x.index(0,(i+3u)*1024u),kEngM,1024u);
            res_load_w_b(true,b[t],w,id*128u,(i+3u)*1024u,128u,1024u,mode);
            asc_sync_notify(PIPE_MTE2,PIPE_MTE1,ev);
        }
    }
    copy_l0c_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(local+base) + id*128u,c,kEngM,128u,3200u);
    wait_flags<PIPE_M,PIPE_MTE1,2>();
    pipe_barrier(PIPE_ALL);
}

// Every producer finishes its FIX stores before publishing a rank-specific epoch.
// WO and MoE synchronize all ranks many times before this slot is reused.
__aicore__ __forceinline__ void publish(const __gm__ uint64_t* peers, uint64_t local, uint32_t rank, uint32_t wid) {
    if (wid < 8u) {
        auto* counter = reinterpret_cast<__gm__ int32_t*>(local + seq + wid*64u);
        auto* flag = reinterpret_cast<__gm__ int32_t*>(local + ready + wid*64u);
        const int32_t epoch = asc_load_dev(counter)+1;
        asc_store_dev(counter,epoch);
        asc_store_dev(reinterpret_cast<__gm__ int32_t*>(peers[wid]+ready+rank*64u),epoch);
        const uint64_t begin = asc_get_system_cycle();
        while (asc_load_dev(flag)<epoch) {
            if (static_cast<uint64_t>(asc_get_system_cycle()) - begin >= 5000000000ull) {
                asc_store_dev(reinterpret_cast<__gm__ int32_t*>(local + ready + 1024u + wid*64u), epoch);
                break;
            }
        }
    }
    pipe_barrier(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3,11);
    asc_sync_inter_wait(PIPE_S,11);
}

// Read one peer per AIV. Each MX stream is scattered directly to the
// 12 token/layer rows in final head order. No intermediate gathered tensor.
__aicore__ __forceinline__ void exchange(const __gm__ uint64_t* peers, uint64_t local, uint32_t rank,
                                       uint32_t wid, const __gm__ uint64_t* packet) {
    publish(peers,local,rank,wid);
    if (wid < 16u) {
        uint32_t peer = wid % 8u;
        bool sf = wid >= 8u;
        uint32_t bytes = sf ? 24u : 768u;
        uint32_t pitch = sf ? 32u : 768u;
        auto* src = reinterpret_cast<__gm__ uint8_t*>(peers[peer]+base+98304u) + (sf ? kEngWireDataB : 0u);
        auto* tmp = reinterpret_cast<__ubuf__ uint8_t*>(0);
        auto* dst = reinterpret_cast<__gm__ uint8_t*>(packet[sf ? 1 : 0]) + peer*bytes;
        asc_copy_gm2ub_align(tmp,src,static_cast<uint16_t>(kEngRows2),bytes,0,0,false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP,bytes,pitch);
        asc_sync_notify(PIPE_MTE2,PIPE_MTE3,EVENT_ID5);
        asc_sync_wait(PIPE_MTE2,PIPE_MTE3,EVENT_ID5);
        asc_copy_ub2gm_align(dst,tmp,static_cast<uint16_t>(kEngRows2),bytes,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,bytes*8u,pitch);
        pipe_barrier(PIPE_MTE3);
    }
}

__aicore__ __forceinline__ void gather(const __gm__ uint64_t* peers, uint64_t local, uint32_t rank,
                                     uint32_t wid, __gm__ bfloat16_t* dst) {
    publish(peers,local,rank,wid);
    if (wid < 8u * kEngM) {
        const uint32_t row = wid/8u;
        const uint32_t peer = wid%8u;
        auto* src = reinterpret_cast<__gm__ bfloat16_t*>(peers[peer]+base) + row*3200u;
        // The low part of UB may already receive layer QKV after issuing credits.
        auto* tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(188416u);
        asc_copy_gm2ub_align(tmp,src,6400u);
        asc_sync_notify(PIPE_MTE2,PIPE_MTE3,EVENT_ID5);
        asc_sync_wait(PIPE_MTE2,PIPE_MTE3,EVENT_ID5);
        asc_copy_ub2gm_align(dst+wid*3200u,tmp,6400u);
        pipe_barrier(PIPE_MTE3);
    }
}
} // namespace w12eng
