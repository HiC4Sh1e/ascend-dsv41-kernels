// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "c_api/asc_simd.h"
#include "c_api/scalar_compute/scalar_compute.h"
#include "acl/acl_rt.h"
#include <cstdint>

namespace dsv41::aot::ubmem {
using Global = __gm__ uint8_t*;
using Local = __ubuf__ uint8_t*;
constexpr int Ranks = 8;
constexpr int Line = 64;
constexpr int Slots = 8;
constexpr int FlagRow = Ranks * Line;
constexpr int Payload = 65536;
constexpr int SlotBytes = Ranks * Payload;
constexpr int Arrive = 512;
constexpr int Done = Arrive + Slots * FlagRow;
constexpr int Data = Done + Slots * FlagRow;
constexpr int Bf16 = sizeof(bfloat16_t);
constexpr int PeerBytes = Ranks * sizeof(uint64_t);
constexpr int Bypass = 4;
static_assert(Data + Slots * SlotBytes == 4203008);
static_assert(PeerBytes == Line);

template<pipe_t From, pipe_t To>
__aicore__ inline void fence() {
    set_flag(From, To, EVENT_ID0);
    wait_flag(From, To, EVENT_ID0);
}

__aicore__ inline void rendezvous() {
    constexpr int flag = 1;
    asc_sync();
    ffts_cross_core_sync(PIPE_MTE3, 1 | (flag << 8));
    asc_sync_block_wait(PIPE_S, flag);
}

__aicore__ inline void read(Local dst, Global src, int bytes, int policy = 0, int rows = 1, int pitch = 0) {
    copy_gm_to_ubuf_align_v2(dst, src, 0, rows, bytes, 0, 0, false, policy, pitch, bytes);
}

__aicore__ inline void write(Global dst, Local src, int bytes, int policy = 0, int rows = 1, int pitch = 0) {
    copy_ubuf_to_gm_align_v2(dst, src, 0, rows, bytes, policy, pitch, bytes);
}

__aicore__ inline uint64_t acquire(Global addr) {
    return asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(addr));
}

__aicore__ inline void signal(Global addr, uint64_t value) {
    asc_store_dev(reinterpret_cast<__gm__ uint64_t*>(addr), value);
}

__aicore__ inline void init() {
    asc_init();
    asc_set_gm2ub_loop_size(1, 1);
    asc_set_ub2gm_loop_size(1, 1);
}

// Device wire contract from comm/config.py. The peer table occupies UB line
// zero throughout a ring operation.
struct Ring {
    Global window;
    int rank;
    uint64_t epoch;
    int slot;

    __aicore__ inline void begin(Global base, int self) {
        window = base;
        rank = self;
        read((Local)0, window, PeerBytes);
        epoch = acquire(window + Line);
        slot = epoch % Slots;
    }
    __aicore__ inline Global peer(int id) const {
        return (Global)((__ubuf__ uint64_t*)0)[id];
    }
    __aicore__ inline int data() const { return Data + slot * SlotBytes; }
    __aicore__ inline int released() const { return Done + (slot + 1) % Slots * FlagRow; }
    __aicore__ inline uint64_t previous() const {
        return epoch >= Slots ? epoch - (Slots - 1) : 0;
    }
    __aicore__ inline void advance() const {
        signal(window + Line, epoch + 1);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    }
    // One owner per remote rank. Publish and wait in parallel instead of
    // serializing seven sends and a full two-row poll on a single worker.
    __aicore__ inline void exchange() const {
        rendezvous();
        int id = block_idx;
        if (id < Ranks && id != rank) {
            const int inbox = Arrive + slot * FlagRow;
            signal(peer(id) + inbox + rank * Line, epoch);
            asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
            while (acquire(window + inbox + id * Line) < epoch) {}
        } else if (id >= Ranks && id < 2 * Ranks && id - Ranks != rank) {
            // The next slot is reused only after its previous reader retires.
            while (acquire(window + released() + (id - Ranks) * Line) < previous()) {}
        }
        rendezvous();
    }
    __aicore__ inline void finish() const {
        rendezvous();
        int id = block_idx;
        if (id < Ranks && id != rank) {
            signal(peer(id) + Done + slot * FlagRow + rank * Line, epoch);
            asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        }
        if (id == 0) advance();
    }
};

struct Span {
    int start, size;
};
template<int Workers, int Unit>
__aicore__ inline Span partition(int elements, int worker) {
    int chunks = elements / Unit;
    int start = chunks * worker / Workers;
    return {start * Unit, ((worker + 1) * chunks / Workers - start) * Unit};
}

__aicore__ inline void stage(Global src, Global dst, Span slice) {
    if (slice.size == 0) return;
    auto buf = (Local)PeerBytes;
    read(buf, src + slice.start * Bf16, slice.size * Bf16);
    fence<PIPE_MTE2, PIPE_MTE3>();
    write(dst + slice.start * Bf16, buf, slice.size * Bf16, Bypass);
}
}  // namespace dsv41::aot::ubmem
