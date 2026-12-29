// SPDX-License-Identifier: Apache-2.0

constexpr int Ranks = 8;
constexpr int Draft = Rows - 1;
constexpr int Shard = 16160;
constexpr int Vocabulary = Ranks * Shard;
constexpr int StatsTile = 2048;
constexpr int RaceTile = 1024;
constexpr int Stripes = 8;
constexpr int Racers = 16;
constexpr int Lanes = 64;
constexpr int Width = 5120;
constexpr int AuxLayers = 3;
constexpr int StatsFields = 6;
constexpr int SummaryWords = 8;
constexpr int SummarySize = 64;
constexpr int Accept = 0, LogP = 1, LogQ = 2, Residual = 3, Prefix = 4, Token = 5;
constexpr int LogU = Stripes * StatsFields;
constexpr int RandomPrefix = LogU + 1, Valid = LogU + 2, Proposal = LogU + 3;
constexpr int NegInfBits = -8388608;
static_assert(StatsTile * Stripes == RaceTile * Racers && RaceTile * (Racers - 1) < Shard);

// Public ring and private inbox mirror comm/config.py. Every offset is in bytes.
struct Wire {
    static constexpr int Line = 64, FlagRow = Line * Ranks, Slots = 8;
    static constexpr int Counter = Line, Arrive = 512, Done = Arrive + Slots * FlagRow;
    static constexpr int Data = Done + Slots * FlagRow, SlotBytes = 512 * 1024;
    static constexpr int Inbox = 2752512, Bank = Rows == 8 ? 8192 : 4096;
    static constexpr int RowBytes = Lanes * sizeof(float);
    static constexpr int TaggedBytes = 2 * RowBytes;
    static constexpr int RingWinners = 2048;
    static constexpr int TaggedWinners = Rows * TaggedBytes;
    static constexpr int NoCache = 4;
};
static_assert(Wire::TaggedWinners + Wire::TaggedBytes <= Wire::Bank);
static_assert(Wire::RingWinners >= Rows * Wire::RowBytes);

struct Inputs {
    uint64_t logits, cache, batchStride, rowStride, scratch, out, sizes, window, rank;
    uint64_t requests, ids, order, positions, offsets, prefill, sequence, seeds, table, cu, counts;
};

struct Stage {
    int64_t computed, last, bins, history, total, nextPrefill, temp, blocks;
    int64_t aux0, aux1, aux2, queryIds, queryPos, queryStart, queryLens, querySlots, padding;
    int64_t contextPos, contextSlots, sampleIdx, samplePos, sampleReq, outTemp, outSeeds, staging;
    int64_t maskId, pageSize, stride, pages, maxLen, historyStride, binWidth;
};

template<class T = int32_t>
__aicore__ inline __gm__ T* gm(uint64_t address) {
    return reinterpret_cast<__gm__ T*>(address);
}

// Per-core UB. Stage constants, auxiliary rows and logits occupy disjoint phases.
struct Storage {
    static constexpr int Logits = 0;
    static constexpr int DraftLogits = Logits + StatsTile * sizeof(bfloat16_t);
    static constexpr int PeerTable = DraftLogits + StatsTile * sizeof(bfloat16_t);
    static constexpr int Payload = PeerTable + Ranks * sizeof(uint64_t);
    static constexpr int Encoded = Payload + Ranks * Wire::RowBytes;
    static constexpr int Status = Encoded + Ranks * Wire::TaggedBytes;
    static constexpr int Summary = Status + Wire::Line;
    static constexpr int Result = Summary + SummarySize * sizeof(int32_t);
    static constexpr int Auxiliary = Result + Wire::RowBytes;
    static constexpr int End = Auxiliary + Width * sizeof(bfloat16_t);
};
static_assert(Storage::End <= 192 * 1024);
static_assert(2 * Wire::FlagRow <= Ranks * Wire::TaggedBytes);

template<class T>
__aicore__ inline __ubuf__ T* ub(uintptr_t offset) {
    return reinterpret_cast<__ubuf__ T*>(offset);
}

template<int Policy = 0, class T>
__aicore__ inline void read(__ubuf__ T* dst, uint64_t src, int bytes) {
    copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t*)dst, gm<uint8_t>(src), 0, 1, bytes, 0, 0, false, Policy, 0, 0);
}

template<int Policy = 0, class T>
__aicore__ inline void write(uint64_t dst, __ubuf__ T* src, int bytes) {
    copy_ubuf_to_gm_align_v2(gm<void>(dst), (__ubuf__ void*)src, 0, 1, bytes, Policy, 0, 0);
}

__aicore__ inline void gridBarrier() {
    constexpr uint16_t flag = 1;
    asc_sync();
    ffts_cross_core_sync(PIPE_MTE3, (flag << 8) | 1);
    asc_sync_block_wait(PIPE_S, flag);
}

__aicore__ inline void scalarToDma() {
    asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID5);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID5);
}

__aicore__ inline void publish(int rank, int row, uint64_t epoch) {
    auto peers = ub<uint64_t>(Storage::PeerTable);
    #pragma unroll
    for (int r = 0; r < Ranks; ++r) {
        if (r != rank) asc_store_dev(gm<uint64_t>(peers[r] + row + rank * Wire::Line), epoch);
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

// Acquire arrivals in this slot and permission to overwrite the next slot.
__aicore__ inline void acquire(const Inputs& a, uint64_t epoch) {
    const int slot = epoch % Wire::Slots;
    const int next = (slot + 1) % Wire::Slots;
    const int arrival = Wire::Arrive + slot * Wire::FlagRow;
    const int release = Wire::Done + next * Wire::FlagRow;
    const uint64_t prior = epoch < Wire::Slots ? 0 : epoch - (Wire::Slots - 1);
    publish(a.rank, arrival, epoch);
    auto ready = ub<uint64_t>(Storage::Encoded);
    auto done = ub<uint64_t>(Storage::Encoded + Wire::FlagRow);
    while (true) {
        scalarToDma();
        read<Wire::NoCache>(ready, a.window + arrival, Wire::FlagRow);
        read<Wire::NoCache>(done, a.window + release, Wire::FlagRow);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID5);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID5);
        asc_sync_data_barrier(mem_dsb_t::DSB_UB);
        bool pending = false;
        #pragma unroll
        for (int r = 0; r < Ranks; ++r) {
            constexpr int step = Wire::Line / sizeof(uint64_t);
            if (r != a.rank) pending |= ready[r * step] < epoch || done[r * step] < prior;
        }
        if (!pending) break;
        const uint64_t until = asc_get_system_cycle() + 8;
        while (asc_get_system_cycle() < until) {}
    }
    scalarToDma();
}

__aicore__ inline uint64_t stamp(uint32_t value, uint16_t generation) {
    const uint64_t tag = (uint64_t(generation) << 16) | (uint64_t(generation) << 48);
    return tag | (value & 0xffffu) | (uint64_t(value >> 16) << 32);
}

__simd_vf__ inline void encode(__ubuf__ uint16_t* src, __ubuf__ uint16_t* dst, uint16_t generation) {
    vector_uint16_t data, tags, packet, unused;
    asc_loadalign(data, src);
    asc_duplicate_scalar(tags, generation);
    asc_intlv(packet, unused, data, tags);
    asc_storealign(dst, packet, asc_create_mask_b16(PAT_ALL));
}

template<int N>
__simd_vf__ inline void decode(__ubuf__ uint16_t* src, __ubuf__ uint16_t* dst,
                               __ubuf__ uint16_t* status, uint16_t generation) {
    vector_uint16_t expected, errors, peak;
    const vector_bool all = asc_create_mask_b16(PAT_ALL);
    asc_duplicate_scalar(expected, generation);
    asc_duplicate_scalar(errors, uint16_t(0));
    #pragma unroll
    for (int r = 0; r < Ranks; ++r) {
        vector_uint16_t left, right, values, tags, mismatch;
        constexpr int halves = Wire::RowBytes / sizeof(uint16_t);
        asc_loadalign(left, src + 2 * r * halves);
        asc_loadalign(right, src + (2 * r + 1) * halves);
        asc_deintlv(values, tags, left, right);
        asc_xor(mismatch, tags, expected, all);
        asc_or(errors, errors, mismatch, all);
        asc_storealign(dst + r * halves, values, all);
    }
    uint32_t count = 2 * N;
    vector_bool used = asc_update_mask_b16(count);
    asc_reduce_max(peak, errors, used);
    asc_storealign_1st(status, peak);
}

// Both halves of every word must be current in the same DMA snapshot.
template<int Words>
__aicore__ inline void receive(int offset, uint16_t generation) {
    auto peers = ub<uint64_t>(Storage::PeerTable);
    auto packet = ub<uint16_t>(Storage::Encoded);
    auto status = ub<uint16_t>(Storage::Status);
    do {
        scalarToDma();
        #pragma unroll
        for (int r = 0; r < Ranks; ++r)
            read<Wire::NoCache>(packet + r * Wire::TaggedBytes / sizeof(uint16_t),
                                peers[r] + offset, Wire::TaggedBytes);
        asc_sync();
        decode<Words>(packet, ub<uint16_t>(Storage::Payload), status, generation);
        asc_sync();
        asc_sync_data_barrier(mem_dsb_t::DSB_UB);
    } while (*status);
}

template<int Count>
__simd_vf__ inline void fill(__ubuf__ int32_t* dest, int32_t value) {
    vector_int32_t v;
    asc_duplicate_scalar(v, value);
    for (int col = 0; col < Count; col += Lanes)
        asc_storealign(dest + col, v, asc_create_mask_b32(PAT_ALL));
}

using Float = vector_float;
using Int = vector_int32_t;
using UInt = vector_uint32_t;
using Mask = vector_bool;

__simd_callee__ inline void loadLogits(Float& values, __ubuf__ bfloat16_t* tile, Mask valid, Float neg, Mask all) {
    vector_bfloat16_t packed;
    asc_loadalign_unpack(packed, tile);
    asc_bfloat162float(values, packed, all);
    asc_select(values, values, neg, valid);
}

// Preserve the reduction tree: reduce one 64-lane vector before accumulating the next.
__simd_vf__ inline void statistics(__ubuf__ bfloat16_t* tile, __ubuf__ float* result,
                                  int width, int proposed) {
    Mask all = asc_create_mask_b32(PAT_ALL);
    Int infinity;
    asc_duplicate_scalar(infinity, NegInfBits);
    Float neg = (Float&)infinity;
    Float zero, peak = neg, selected;
    asc_duplicate_scalar(zero, 0.f);
    selected = zero;
    for (int i = 0; i < StatsTile; i += Lanes) {
        Int lane;
        Mask valid, hit;
        Float value, match;
        asc_arange(lane, i);
        asc_lt_scalar(valid, lane, width, all);
        loadLogits(value, tile + i, valid, neg, all);
        asc_max(peak, peak, value, all);
        asc_eq_scalar(hit, lane, proposed, all);
        asc_and(hit, hit, valid, all);
        asc_select(match, value, zero, hit);
        asc_add(selected, selected, match, all);
    }
    Mask finite;
    Float maxLogit, shift, total = zero;
    asc_reduce_max(maxLogit, peak, all);
    asc_duplicate(maxLogit, maxLogit, all);
    asc_gt(finite, maxLogit, neg, all);
    asc_select(shift, maxLogit, zero, finite);
    for (int i = 0; i < StatsTile; i += Lanes) {
        Int lane;
        Mask valid;
        Float value, mass;
        asc_arange(lane, i);
        asc_lt_scalar(valid, lane, width, all);
        loadLogits(value, tile + i, valid, neg, all);
        asc_sub(mass, value, shift, all);
        asc_exp(mass, mass, all);
        asc_reduce_sum(mass, mass, all);
        asc_duplicate(mass, mass, all);
        asc_add(total, total, mass, all);
    }
    asc_reduce_sum(selected, selected, all);
    asc_storealign_1st(result, maxLogit);
    asc_storealign_1st(result + 1, total);
    asc_storealign_1st(result + 2, selected);
}

__aicore__ inline uint32_t philox(uint64_t seed, uint32_t offset) {
    uint32_t lo = seed, hi = seed >> 32;
    uint32_t x = offset, y = 0, z = 0, w = 0;
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        uint64_t left = uint64_t(x) * 0xd2511f53u;
        uint64_t right = uint64_t(z) * 0xcd9e8d57u;
        x = (right >> 32) ^ y ^ lo;
        y = right;
        z = (left >> 32) ^ w ^ hi;
        w = left;
        lo += 0x9e3779b9u;
        hi += 0xbb67ae85u;
    }
    return x;
}

__aicore__ inline uint32_t murmur(uint32_t hash, uint32_t word) {
    word *= 0xcc9e2d51u;
    hash ^= ((word << 15) | (word >> 17)) * 0x1b873593u;
    return ((hash << 13) | (hash >> 19)) * 5 + 0xe6546b64u;
}

__simd_vf__ inline void logUniform(__ubuf__ int32_t* draw, __ubuf__ float* out) {
    constexpr float unit = 4.6566127342e-10f;
    Mask all = asc_create_mask_b32(PAT_ALL);
    Int bits;
    Float value;
    asc_loadalign_brc(bits, draw);
    asc_int322float_rn(value, bits, all);
    asc_mul_scalar(value, value, unit, all);
    asc_max_scalar(value, value, unit, all);
    asc_ln(value, value, all);
    asc_storealign_1st(out, value);
}

template<bool Tagged>
__aicore__ inline void emitWord(uint64_t row, int slot, uint32_t value, uint16_t generation) {
    if constexpr (Tagged) asc_store_dev(gm<uint64_t>(row) + slot, stamp(value, generation));
    else asc_store_dev(gm<uint32_t>(row) + slot, value);
}

template<bool Tagged>
__aicore__ inline void drawUniform(const Inputs& a, int request, int row, uint64_t dest, uint16_t generation) {
    auto order = gm<int64_t>(a.order);
    auto positions = gm<int64_t>(a.positions);
    uint32_t here = positions[order[row]];
    int token = -1;
    bool valid = false;
    if (row < Draft) {
        int64_t index = order[row + 1];
        token = gm(a.ids)[index];
        int local = gm(a.offsets)[row + 1];
        valid = token >= 0 && !(local > 0 && positions[index] - local < gm(a.prefill)[request]);
    }
    uint64_t seed = gm<int64_t>(a.seeds)[request];
    uint32_t hash = murmur(murmur(0, seed), seed >> 32);
    hash = murmur(hash, here + (valid ? 1u << 29 : 0));
    uint32_t word = philox(philox(seed, here), 0);
    auto draw = ub<int32_t>(Storage::Payload);
    *draw = word >= 0x80000000u ? ~word : word;
    asc_sync();
    logUniform(draw, ub<float>(Storage::Result));
    asc_sync();
    emitWord<Tagged>(dest, LogU, *ub<uint32_t>(Storage::Result), generation);
    emitWord<Tagged>(dest, RandomPrefix, hash, generation);
    emitWord<Tagged>(dest, Valid, valid, generation);
    emitWord<Tagged>(dest, Proposal, token, generation);
}

__aicore__ inline void fetchLogits(const Inputs& a, int request, int row, int start, int width, bool needDraft) {
    read(ub<bfloat16_t>(Storage::Logits), a.logits + (row * Shard + start) * sizeof(bfloat16_t),
         width * sizeof(bfloat16_t));
    if (needDraft) {
        uint64_t base = a.cache + request * a.batchStride + row * a.rowStride;
        read(ub<bfloat16_t>(Storage::DraftLogits), base + (a.rank * Shard + start) * sizeof(bfloat16_t),
             width * sizeof(bfloat16_t));
    }
}

template<bool Tagged>
__aicore__ inline void emitStatistics(const Inputs& a, int request, int row, int stripe, uint64_t dest,
                                      uint16_t generation) {
    int start = stripe * StatsTile;
    int width = stripe == Stripes - 1 ? Shard - start : StatsTile;
    fetchLogits(a, request, row, start, width, row < Draft);
    int proposed = row < Draft ? gm(a.ids)[gm<int64_t>(a.order)[row + 1]] - int(a.rank) * Shard - start : -1;
    auto result = ub<float>(Storage::Result);
    asc_sync();
    statistics(ub<bfloat16_t>(Storage::Logits), result, width, proposed);
    if (row < Draft) statistics(ub<bfloat16_t>(Storage::DraftLogits), result + 3, width, proposed);
    else {
        result[3] = 0.f;
        result[4] = 1.f;
        result[5] = 0.f;
    }
    asc_sync();
    if constexpr (Tagged) {
        auto tx = ub<uint16_t>(Storage::Encoded);
        encode((__ubuf__ uint16_t*)result, tx, generation);
        asc_sync();
        constexpr int bytes = StatsFields * sizeof(uint64_t);
        write<Wire::NoCache>(dest + stripe * bytes, tx, bytes);
    } else {
        #pragma unroll
        for (int field = 0; field < StatsFields; ++field)
            asc_store_dev(gm<uint32_t>(dest) + field * Stripes + stripe, ub<uint32_t>(Storage::Result)[field]);
    }
}

__simd_callee__ inline void gather(Float& value, __ubuf__ float* src, UInt base, int offset, Mask all) {
    UInt index;
    asc_add_scalar(index, base, offset, all);
    asc_gather(value, src, index, all);
}

__simd_callee__ inline void normalize(__ubuf__ float* src, UInt base, int field, int step,
                                      Float& normalizer, Float& logProb, Mask all) {
    Float peaks, sums, chosen, shift, zero, mass;
    Int infinity;
    Mask finite;
    gather(peaks, src, base, field, all);
    gather(sums, src, base, field + step, all);
    gather(chosen, src, base, field + 2 * step, all);
    asc_duplicate_scalar(infinity, NegInfBits);
    asc_duplicate_scalar(zero, 0.f);
    asc_reduce_max(shift, peaks, all);
    asc_duplicate(shift, shift, all);
    asc_gt(finite, shift, (Float&)infinity, all);
    asc_select(shift, shift, zero, finite);
    asc_exp_sub(mass, peaks, shift, all);
    asc_mul(mass, sums, mass, all);
    asc_reduce_sum(mass, mass, all);
    asc_duplicate(mass, mass, all);
    asc_ln(mass, mass, all);
    asc_add(normalizer, shift, mass, all);
    asc_reduce_sum(chosen, chosen, all);
    asc_duplicate(chosen, chosen, all);
    asc_sub(logProb, chosen, normalizer, all);
}

template<bool Tagged>
__simd_vf__ inline void acceptRow(__ubuf__ float* src, __ubuf__ int32_t* summary) {
    constexpr int step = Tagged ? 1 : Stripes;
    Mask all = asc_create_mask_b32(PAT_ALL);
    Int lane, rank, base, valid, zero, accepted, hash, proposal;
    asc_arange(lane, 0);
    asc_shiftright_scalar(rank, lane, 3, all);
    asc_mul_scalar(rank, rank, Tagged ? Lanes - StatsFields * Stripes : Lanes - Stripes, all);
    if constexpr (Tagged) asc_mul_scalar(lane, lane, StatsFields, all);
    asc_add(base, lane, rank, all);
    Float lp, lq, target, draft, threshold;
    normalize(src, (UInt&)base, 0, step, lp, target, all);
    normalize(src, (UInt&)base, 3 * step, step, lq, draft, all);
    auto words = (__ubuf__ int32_t*)src;
    asc_loadalign_brc(valid, words + Valid);
    asc_loadalign_brc(hash, words + RandomPrefix);
    asc_loadalign_brc(proposal, words + Proposal);
    asc_loadalign_brc(threshold, src + LogU);
    asc_add(threshold, threshold, draft, all);
    Mask take;
    asc_gt(take, target, threshold, all);
    asc_duplicate_scalar(zero, 0);
    asc_select(accepted, valid, zero, take);
    asc_storealign_1st(summary + Accept, accepted);
    asc_storealign_1st((__ubuf__ float*)summary + LogP, lp);
    asc_storealign_1st((__ubuf__ float*)summary + LogQ, lq);
    asc_storealign_1st(summary + Residual, valid);
    asc_storealign_1st(summary + Prefix, hash);
    asc_storealign_1st(summary + Token, proposal);
}

template<bool Tagged>
__aicore__ inline void mergeRow(const Inputs& a, int row, int offset, uint16_t generation) {
    auto payload = ub<float>(Storage::Payload);
    if constexpr (Tagged) receive<Proposal + 1>(offset, generation);
    else {
        auto peers = ub<uint64_t>(Storage::PeerTable);
        scalarToDma();
        #pragma unroll
        for (int r = 0; r < Ranks; ++r)
            read<Wire::NoCache>(payload + r * Lanes, peers[r] + offset, Wire::RowBytes);
        asc_sync();
    }
    auto summary = ub<int32_t>(Storage::Summary);
    acceptRow<Tagged>(payload, summary);
    asc_sync();
    constexpr int bytes = SummaryWords * sizeof(int32_t);
    write<1>(a.scratch + row * bytes, summary, bytes);
    asc_sync();
}

// Last Murmur3 word, followed by the fixed four-word finalizer.
__simd_callee__ inline void uniform(Float& u, Int tokens, UInt prefix, Mask all) {
    UInt hash, left, right, salt, hi, lo;
    asc_mul_scalar(hash, (UInt&)tokens, 0xcc9e2d51u, all);
    asc_shiftleft_scalar(left, hash, 15, all);
    asc_shiftright_scalar(right, hash, 17, all);
    asc_or(hash, left, right, all);
    asc_mul_scalar(hash, hash, 0x1b873593u, all);
    asc_xor(hash, prefix, hash, all);
    asc_shiftleft_scalar(left, hash, 13, all);
    asc_shiftright_scalar(right, hash, 19, all);
    asc_or(hash, left, right, all);
    asc_mul_scalar(hash, hash, 5, all);
    asc_add_scalar(hash, hash, 0xe6546b64u, all);
    asc_duplicate_scalar(salt, 16u);
    asc_xor(hash, hash, salt, all);
    asc_shiftright_scalar(right, hash, 16, all);
    asc_xor(hash, hash, right, all);
    asc_mul_scalar(hash, hash, 0x85ebca6bu, all);
    asc_shiftright_scalar(right, hash, 13, all);
    asc_xor(hash, hash, right, all);
    asc_mul_scalar(hash, hash, 0xc2b2ae35u, all);
    asc_shiftright_scalar(right, hash, 16, all);
    asc_xor(hash, hash, right, all);
    asc_shiftright_scalar(hi, hash, 16, all);
    asc_duplicate_scalar(salt, 65535u);
    asc_and(lo, hash, salt, all);
    Float upper, lower;
    asc_int322float_rn(upper, (Int&)hi, all);
    asc_int322float_rn(lower, (Int&)lo, all);
    asc_mul_scalar(upper, upper, 0x1p-16f, all);
    asc_add_scalar(lower, lower, 0.5f, all);
    asc_mul_scalar(lower, lower, 0x1p-32f, all);
    asc_add(u, upper, lower, all);
}

// Evaluate -log(1-u) without losing small draws to cancellation.
__simd_callee__ inline void sampleScore(Float& score, Float logit, Int tokens, UInt prefix, Mask all) {
    Float u, polynomial, direct, unit, zero;
    uniform(u, tokens, prefix, all);
    asc_duplicate_scalar(polynomial, 0.125f);
    #pragma unroll
    for (int term = 7; term > 0; --term) {
        asc_mul(polynomial, polynomial, u, all);
        asc_add_scalar(polynomial, polynomial, 1.f / term, all);
    }
    asc_mul(polynomial, polynomial, u, all);
    asc_duplicate_scalar(unit, 1.f);
    asc_duplicate_scalar(zero, 0.f);
    asc_sub(direct, unit, u, all);
    asc_max_scalar(direct, direct, 0x1p-24f, all);
    asc_ln(direct, direct, all);
    asc_sub(direct, zero, direct, all);
    Mask small;
    asc_lt_scalar(small, u, 0.25f, all);
    asc_select(score, polynomial, direct, small);
    asc_ln(score, score, all);
    asc_sub(score, logit, score, all);
}

__simd_callee__ inline void selectWinner(__ubuf__ float* dst, Float score, Float ids, Mask all) {
    Float best, sentinel;
    Mask tied;
    asc_duplicate_scalar(sentinel, float(Vocabulary));
    asc_reduce_max(best, score, all);
    asc_duplicate(best, best, all);
    asc_eq(tied, score, best, all);
    asc_select(ids, ids, sentinel, tied);
    asc_reduce_min(ids, ids, all);
    asc_storealign_1st(dst, best);
    asc_storealign_1st(dst + 1, ids);
}

template<bool UseResidual>
__simd_vf__ inline void race(__ubuf__ bfloat16_t* target, __ubuf__ bfloat16_t* draft,
                             __ubuf__ float* dst, int start, int width, uint32_t prefix, float lp, float lq) {
    Mask all = asc_create_mask_b32(PAT_ALL);
    Int lane, infinity;
    UInt seed;
    asc_duplicate_scalar(seed, prefix);
    asc_duplicate_scalar(infinity, NegInfBits);
    Float neg = (Float&)infinity;
    Float best = neg, raw = neg, bestId, rawId;
    asc_arange(lane, start);
    asc_int322float_rn(bestId, lane, all);
    rawId = bestId;
    for (int i = 0; i < RaceTile; i += Lanes) {
        Mask valid, take;
        Int tokens;
        Float p, logit, score, ids;
        asc_arange(lane, i);
        asc_lt_scalar(valid, lane, width, all);
        asc_add_scalar(tokens, lane, start, all);
        loadLogits(p, target + i, valid, neg, all);
        logit = p;
        if constexpr (UseResidual) {
            Float q, px, qx, mass, pNorm, qNorm, zero;
            Mask positive;
            loadLogits(q, draft + i, valid, neg, all);
            asc_duplicate_scalar(pNorm, lp);
            asc_duplicate_scalar(qNorm, lq);
            asc_duplicate_scalar(zero, 0.f);
            asc_exp_sub(px, p, pNorm, all);
            asc_exp_sub(qx, q, qNorm, all);
            asc_sub(mass, px, qx, all);
            asc_gt(positive, mass, zero, all);
            asc_max(mass, mass, zero, all);
            asc_ln(mass, mass, all);
            asc_select(logit, mass, neg, positive);
        }
        sampleScore(score, logit, tokens, seed, all);
        asc_select(score, score, neg, valid);
        asc_int322float_rn(ids, tokens, all);
        asc_gt(take, score, best, all);
        asc_select(best, score, best, take);
        asc_select(bestId, ids, bestId, take);
        asc_gt(take, p, raw, all);
        asc_select(raw, p, raw, take);
        asc_select(rawId, ids, rawId, take);
    }
    selectWinner(dst, best, bestId, all);
    selectWinner(dst + 2, raw, rawId, all);
}

template<bool Tagged>
__simd_vf__ inline void chooseToken(__ubuf__ float* src, __ubuf__ float* dst) {
    Mask all = asc_create_mask_b32(PAT_ALL);
    Int lane, gap;
    asc_arange(lane, 0);
    if constexpr (Tagged) asc_mul_scalar(lane, lane, 4, all);
    else {
        asc_shiftright_scalar(gap, lane, 4, all);
        asc_mul_scalar(gap, gap, Lanes - Racers, all);
        asc_add(lane, gap, lane, all);
    }
    constexpr int step = Tagged ? 1 : Racers;
    constexpr int half = Ranks / 2 * Lanes;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int base = 2 * i * step;
        Float left, right, leftId, rightId, best, sentinel;
        Mask tie;
        gather(left, src, (UInt&)lane, base, all);
        gather(right, src, (UInt&)lane, base + half, all);
        gather(leftId, src, (UInt&)lane, base + step, all);
        gather(rightId, src, (UInt&)lane, base + half + step, all);
        asc_max(best, left, right, all);
        asc_reduce_max(best, best, all);
        asc_duplicate(best, best, all);
        asc_duplicate_scalar(sentinel, float(Vocabulary));
        asc_eq(tie, best, left, all);
        asc_select(leftId, leftId, sentinel, tie);
        asc_eq(tie, best, right, all);
        asc_select(rightId, rightId, sentinel, tie);
        asc_min(leftId, leftId, rightId, all);
        asc_reduce_min(leftId, leftId, all);
        asc_storealign_1st(dst + 2 * i, best);
        asc_storealign_1st(dst + 2 * i + 1, leftId);
    }
}

__aicore__ inline void stageConstants(const Inputs& a, const Stage& s, int owner, int req) {
    auto buf = ub<int32_t>(Storage::Auxiliary);
    constexpr int slots = 2048;
    constexpr int lineWords = Wire::Line / sizeof(int32_t);
    if (owner == 0) {
        fill<slots>(buf, -1);
        asc_sync();
        #pragma unroll
        for (int j = Draft; j < lineWords; ++j) asc_store_dev(gm(s.querySlots) + j, -1);
        write(s.querySlots + Wire::Line, buf, (slots - lineWords) * sizeof(int32_t));
    } else if (owner == 1) {
        fill<slots / 4>(buf, 0x01010101);
        asc_sync();
        buf[0] = 0;
        buf[1] = Draft == 7 ? 0x01000000 : 0x01010100;
        asc_sync();
        write(s.padding, buf, slots);
    } else if (owner == 2) {
        asc_store_dev(gm(s.outTemp) + req, asc_load_dev(gm(s.temp) + req));
        asc_store_dev(gm<int64_t>(s.outSeeds) + req, gm<int64_t>(a.seeds)[req]);
    } else {
        asc_store_dev(gm(s.queryStart), 0);
        #pragma unroll
        for (int j = 1; j < Draft; ++j) {
            asc_store_dev(gm(s.queryIds) + j, int32_t(s.maskId));
            if (j < 5) asc_store_dev(gm(s.queryStart) + j, Draft);
        }
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

__aicore__ inline void stageAux(const Stage& s, int part) {
    int layer = part % AuxLayers;
    int64_t source = layer == 0 ? s.aux0 : layer == 1 ? s.aux1 : s.aux2;
    constexpr int bytes = Width * sizeof(bfloat16_t);
    auto tile = ub<bfloat16_t>(Storage::Auxiliary);
    read(tile, source + (part / AuxLayers) * bytes, bytes);
    asc_sync();
    write(s.staging + part * bytes, tile, bytes);
    asc_sync();
}

__aicore__ inline int slotFor(const Stage& s, int64_t pos) {
    int64_t index = pos / s.pageSize;
    int64_t page = asc_load_dev(gm(s.blocks) + (index < s.pages ? index : s.pages - 1));
    return page ? page * s.stride + pos % s.pageSize : -1;
}

__aicore__ inline void histogram(const Stage& s, int req, int token, int count) {
    auto ptr = gm(s.bins) + req * s.binWidth + token;
    asc_store_dev(ptr, asc_load_dev(ptr) + count);
}

__aicore__ inline void stagePrefix(const Inputs& a, const Stage& s, int worker, int req, int first, bool partial) {
    constexpr int context = Racers;
    constexpr int query = context + Rows;
    constexpr int sample = query + Draft;
    constexpr int lengths = sample + 4 * Draft;
    constexpr int history = lengths + 2;
    const int valid = partial ? Rows : first + 1;
    auto pos = gm<int64_t>(a.positions);
    auto summary = ub<int32_t>(Storage::Summary);
    if (worker < query) {
        int j = worker - context;
        int64_t here = j < valid ? pos[j] : 0;
        asc_store_dev(gm<int64_t>(s.contextPos) + j, here);
        asc_store_dev(gm(s.contextSlots) + j, j < valid ? slotFor(s, here) : -1);
    } else if (worker < sample) {
        int j = worker - query;
        int64_t here = pos[valid - 1] + 1 + j;
        asc_store_dev(gm(s.querySlots) + j, here < s.maxLen ? slotFor(s, here) : -1);
        asc_store_dev(gm<int64_t>(s.queryPos) + j, here < s.maxLen ? here : s.maxLen - 1);
    } else if (worker < lengths) {
        int j = worker - sample;
        int64_t here = j < Draft ? pos[valid - 1] + 2 + j : 0;
        asc_store_dev(gm<int64_t>(s.sampleIdx) + j, int64_t(j < Draft ? j : 0));
        asc_store_dev(gm<int64_t>(s.samplePos) + j, here);
        asc_store_dev(gm<int64_t>(s.sampleReq) + j, int64_t(j < Draft ? req : -1));
    } else if (worker == lengths) {
        int64_t end = pos[valid - 1] + 1 + Draft;
        asc_store_dev(gm(s.queryLens), int32_t(end < s.maxLen ? end : s.maxLen));
        #pragma unroll
        for (int i = 1; i < 4; ++i) asc_store_dev(gm(s.queryLens) + i, 0);
    } else if (worker == lengths + 1) {
        auto ptr = gm(s.computed) + req;
        asc_store_dev(ptr, asc_load_dev(ptr) + valid);
    } else if (!partial && worker - history < first) {
        int i = worker - history;
        int token = summary[i * SummaryWords + Token];
        int64_t prior = asc_load_dev(gm(s.total) + req);
        asc_store_dev(gm(s.history) + req * s.historyStride + prior + i, token);
        // The earliest duplicate owns the update. The bonus follows a grid barrier.
        int matches = 0;
        bool owner = true;
        #pragma unroll
        for (int j = 0; j < Draft; ++j) {
            if (j < first && summary[j * SummaryWords + Token] == token) {
                ++matches;
                if (j < i) owner = false;
            }
        }
        if (owner) histogram(s, req, token, matches);
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

__aicore__ inline void stageBonus(const Stage& s, int req, int first, bool partial, int token) {
    if (!partial) {
        auto count = gm(s.total) + req;
        int prior = asc_load_dev(count);
        histogram(s, req, token, 1);
        asc_store_dev(gm<int64_t>(s.last) + req, int64_t(token));
        asc_store_dev(gm(s.history) + req * s.historyStride + prior + first, token);
        asc_store_dev(count, prior + first + 1);
    } else {
        token = asc_load_dev(gm(s.nextPrefill) + req);
    }
    asc_store_dev(gm(s.queryIds), token);
}

template<bool Tagged>
__aicore__ inline void sample(const Inputs& a, int request, int first, int stripe, int offset, uint16_t gen) {
    auto summary = ub<int32_t>(Storage::Summary) + first * SummaryWords;
    const bool residual = summary[Residual];
    const int start = stripe * RaceTile;
    const int width = stripe == Racers - 1 ? Shard - start : RaceTile;
    const int global = start + a.rank * Shard;
    scalarToDma();
    fetchLogits(a, request, first, start, width, residual);
    auto p = ub<bfloat16_t>(Storage::Logits);
    auto q = ub<bfloat16_t>(Storage::DraftLogits);
    auto result = ub<float>(Storage::Result);
    auto stats = (__ubuf__ float*)summary;
    asc_sync();
    if (residual) race<true>(p, q, result, global, width, summary[Prefix], stats[LogP], stats[LogQ]);
    else race<false>(p, q, result, global, width, summary[Prefix], 0.f, 0.f);
    asc_sync();
    if constexpr (Tagged) {
        auto tx = ub<uint16_t>(Storage::Encoded);
        encode((__ubuf__ uint16_t*)result, tx, gen);
        asc_sync();
        constexpr int bytes = 4 * sizeof(uint64_t);
        write<Wire::NoCache>(a.window + offset + stripe * bytes, tx, bytes);
        asc_sync();
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            emitWord<true>(a.window + offset, i * Racers + stripe, ub<uint32_t>(Storage::Result)[i], gen);
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

template<bool Tagged>
__aicore__ inline int finish(const Inputs& a, int first, bool partial, int offset, uint16_t gen) {
    receive<Lanes>(offset, gen);
    auto result = ub<float>(Storage::Result);
    chooseToken<Tagged>(ub<float>(Storage::Payload), result);
    asc_sync();
    // An empty residual distribution falls back to the raw-logit winner.
    int token = int(result[*ub<int32_t>(Storage::Result) == NegInfBits ? 3 : 1]);
    auto summary = ub<int32_t>(Storage::Summary);
    #pragma unroll
    for (int i = 0; i < Draft; ++i) {
        if (i < first) asc_store_dev(gm<int64_t>(a.out) + i, int64_t(summary[i * SummaryWords + Token]));
    }
    asc_store_dev(gm<int64_t>(a.out) + first, int64_t(token));
    asc_store_dev(gm(a.sizes), partial ? 0 : first + 1);
    asc_store_dev(gm(a.sizes) + 1, partial ? 0 : Draft - first);
    return token;
}

template<class IndexT, bool Staged, bool Tagged, int Aic>
__vector__ __global__ __aicore__ __schedmode__(1) void verify(Inputs a, Stage s) {
    static_assert(Aic == 28 || Aic == 32 || Aic == 36);
    constexpr int rng = Rows * Stripes;
    constexpr int owners = rng + Rows;
    constexpr int constants = Aic == 28 ? 52 : 54;
    constexpr int reset = constants + (Aic == 28 ? 2 : 4);
    constexpr int credit = reset + 1;
    constexpr int count = Aic == 28 ? 55 : 63;
    constexpr int rowBytes = Tagged ? Wire::TaggedBytes : Wire::RowBytes;
    asc_init();
    asc_set_gm2ub_loop_size(1, 1);
    asc_set_ub2gm_loop_size(1, 1);
    int worker = block_idx;
    auto counter = gm<uint64_t>(a.window + (Tagged ? Wire::Inbox : Wire::Counter));
    // Hide the immutable peer-table DMA behind the epoch and request loads.
    read(ub<uint64_t>(Storage::PeerTable), a.window, Ranks * sizeof(uint64_t));
    uint64_t epoch = asc_load_dev(counter);
    int slot = epoch % Wire::Slots;
    uint16_t gen = Tagged ? (epoch >> 1) + 1 : epoch;
    int stats = Tagged ? Wire::Inbox + (1 + (epoch & 1)) * Wire::Bank : Wire::Data + slot * Wire::SlotBytes;
    int winners = stats + (Tagged ? Wire::TaggedWinners : Wire::RingWinners);
    int req = gm<IndexT>(a.requests)[0];
    bool partial = *gm(a.sequence) < gm(a.prefill)[req];
    // Phase 1. Each rank publishes local distribution summaries and six random draws.
    if constexpr (!Tagged) {
        if (worker == reset) {
            auto invalid = ub<int32_t>(Storage::Payload);
            fill<2 * Lanes>(invalid, int32_t(uint32_t(gen ^ 0xffffu) << 16));
            asc_sync();
            write<Wire::NoCache>(a.window + winners, invalid, Wire::TaggedBytes);
            asc_sync();
        }
    }
    if constexpr (Staged) {
        if (worker >= constants && worker < constants + 4) stageConstants(a, s, worker - constants, req);
    }
    asc_sync();
    for (int task = worker; task < rng; task += 2 * Aic) {
        int row = task / Stripes;
        emitStatistics<Tagged>(a, req, row, task % Stripes, a.window + stats + row * rowBytes, gen);
        asc_sync();
    }
    if (worker < Rows) {
        int row = worker;
        drawUniform<Tagged>(a, req, row, a.window + stats + row * rowBytes, gen);
    } else if (worker == count) {
        int64_t drafted = 0;
        #pragma unroll
        for (int i = 0; i < Draft; ++i) drafted += gm<int64_t>(a.table)[req * Draft + i] != -1;
        int64_t available = gm(a.cu)[1] - gm(a.cu)[0] - 1;
        asc_store_dev(gm<int64_t>(a.counts), drafted);
        asc_store_dev(gm<int64_t>(a.counts) + 1, drafted < available ? drafted : available);
    }
    asc_sync();
    if constexpr (Tagged) asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    else gridBarrier();
    if constexpr (!Tagged) {
        if (!worker) acquire(a, epoch);
        gridBarrier();
    }
    // Phase 2. Six row owners combine 64 stripes in rank order.
    if (worker < Rows) mergeRow<Tagged>(a, worker, stats + worker * rowBytes, gen);
    if constexpr (Staged) {
        if (worker >= Rows && worker < Rows + Rows * AuxLayers) stageAux(s, worker - Rows);
    }
    gridBarrier();
    // Phase 3. The public protocol reserves two credits even though both rounds share a slot.
    if constexpr (!Tagged) {
        if (worker == credit) {
            acquire(a, epoch + 1);
            publish(a.rank, Wire::Done + ((slot + 1) % Wire::Slots) * Wire::FlagRow, epoch + 1);
        }
    }
    int first = Draft;
    if (worker < (Staged ? owners : Racers)) {
        auto summary = ub<int32_t>(Storage::Summary);
        scalarToDma();
        read<2>(summary, a.scratch, SummarySize * sizeof(int32_t));
        asc_sync();
        #pragma unroll
        for (int i = Draft - 1; i >= 0; --i) {
            if (!summary[i * SummaryWords + Accept]) first = i;
        }

        if constexpr (Staged) {
            for (int task = worker + Racers; task < owners; task += 2 * Aic)
                stagePrefix(a, s, task, req, first, partial);
        }
        if (worker < Racers) sample<Tagged>(a, req, first, worker, winners, gen);
    }
    if constexpr (Staged || !Tagged) gridBarrier();
    if (!worker) {
        int token = finish<Tagged>(a, first, partial, winners, gen);
        if constexpr (Staged) stageBonus(s, req, first, partial, token);
        if constexpr (!Tagged) publish(a.rank, Wire::Done + slot * Wire::FlagRow, epoch);
        asc_store_dev(counter, epoch + (Tagged ? 1 : 2));
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    }
    asc_sync();
}
