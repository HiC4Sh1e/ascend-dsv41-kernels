# SPDX-License-Identifier: Apache-2.0
"""Wrap production X encoding, route compaction, W13, W2 and BF16 store in a standalone MIX entry."""

import sys
from pathlib import Path

s = Path(sys.argv[1], "ep8_tp8_verify.asc").read_text()


def part(a, b, start=0):
    i = s.index(a, start)
    return s[i : s.index(b, i + len(a))]


z = (
    s[: s.index("struct R6Launch")]
    + """
struct A { uint64_t base,up,su,down,sd,prob,ids,out,mq,ms,rank; };
extern "C" __global__ __mix__(1,2) void routed(A a) {
    constexpr int32_t M=kResM, topk=6, E=384, max_act=M*6;
    constexpr int32_t shared_inter=0,has_shared=0;
    constexpr uint32_t eff_sh_b0=28,my_shared_tiles=0;
    const uint32_t bid=get_block_idx();
    const auto local_base=a.base;
    const int my_rank=a.rank;
    constexpr auto routed_l2=asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    auto topk_ids=(__gm__ int32_t*)a.ids;
    auto topk_w=(__gm__ float*)a.prob;
    auto w13_q=(__gm__ uint8_t*)a.up;
    auto w13_sf=(__gm__ int16_t*)a.su;
    auto w2_q=(__gm__ uint8_t*)a.down;
    auto w2_sf=(__gm__ int16_t*)a.sd;
    auto moe_mid_q=(__gm__ uint8_t*)a.mq;
    auto moe_mid_sf=(__gm__ int16_t*)a.ms;
    auto moe_slot_ptr=(__gm__ bfloat16_t*)a.out;
    asc_init();
    if ASCEND_IS_AIC {
        res_init_nz_copy();
        asc_set_mmad_direction_n();
        int32_t tp8_U=0;
        uint16_t tp8_eids[kResMaxUnique];
"""
)
z += part(
    "            wait_intra_block(PIPE_S, 0, 11);", "            if (has_shared) {", s.index("// Stage 5: W13 and W2")
)
z += """
        for (uint32_t sub=0; sub<2; ++sub) {
            wait_intra_block(PIPE_FIX,sub,0);
            wait_intra_block(PIPE_FIX,sub,1);
            wait_intra_block(PIPE_FIX,sub,4);
            wait_intra_block(PIPE_FIX,sub,5);
        }
    } else {
        unsigned sub=asc_get_sub_block_id();
        set_intra_block(PIPE_V,sub,0);
        set_intra_block(PIPE_V,sub,1);
        set_intra_block(PIPE_V,sub,4);
        set_intra_block(PIPE_V,sub,5);
        if (bid>=kW6StripeB0) {
            unsigned stripe=(bid-kW6StripeB0)*2+sub;
            asc_copy_gm2ub_align((__ubuf__ uint8_t*)kUbQ8Off,(__gm__ uint8_t*)(local_base+kW7SlotXFp8)+stripe*128,
                M,128,0,0,false,routed_l2,5120,128);
            asc_copy_gm2ub_align((__ubuf__ uint8_t*)kUbSf8Off,
                                    (__gm__ uint8_t*)(local_base+kW7SlotXFp8+kW7XFp8SfOff)+stripe*64,64);
            pipe_barrier(PIPE_ALL);
        }
        constexpr bool do_prof=false;
"""
z += part(
    "            uint64_t t_s3 = do_prof", "            if (bid < kResRowBlocks)", s.index("// Y_READY! Release W4A4")
)
z += part(
    "            pipe_barrier(PIPE_MTE3);",
    "                static_assert(14336u+",
    s.index("constexpr uint64_t kTopkRep4Slot"),
)
z += part(
    "                if (bid < 32u) {",
    "            asc_sync_inter_arrive(PIPE_MTE3, 8);",
    s.index("res_run_sinkhorn_aiv<32768u>(row"),
)
z += """
    }
    pipe_barrier(PIPE_ALL);
}
"""
Path(sys.argv[2]).write_text(z)
