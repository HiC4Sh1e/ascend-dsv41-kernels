// SPDX-License-Identifier: Apache-2.0


using BF16 = bfloat16_t;
constexpr int Ranks = 8;
constexpr int Hidden = 256;
constexpr int Shard = 16160;
constexpr int Vocabulary = Ranks * Shard;
constexpr int Stripe = 512;
constexpr int Owners = (Shard + Stripe - 1) / Stripe;
constexpr int Overlap = Owners * Stripe - Shard;
constexpr int Face = 16;
constexpr int Tile = 128;
constexpr int Lanes = 64;
constexpr int Record = 8;  // FP32 words per reduction record
static_assert(Owners == 32 && Tile == 2 * Lanes && Hidden == 2 * Tile);
static_assert(Stripe % Tile == 0 && Stripe % 32 == 0 && Shard % 32 == 0);

// Shared comm/config.py wire layout. The first word of each peer line is
// the rank epoch, followed by five independent token-election mailboxes.
struct Window {
    static constexpr int Line = 64;
    static constexpr int TableBytes = Ranks * Line;
    static constexpr int Slots = 8;
    static constexpr int Epoch = Line;
    static constexpr int Arrive = 512;
    static constexpr int Done = Arrive + Slots * TableBytes;
    static constexpr int Payload = Done + Slots * TableBytes;
    static constexpr int SlotBytes = Ranks * 32 * 2048;
    static constexpr int LineWords = Line / sizeof(uint64_t);
    static constexpr int RowWords = Ranks * LineWords;
};
static_assert(Window::Payload + Window::Slots * Window::SlotBytes == 4203008);
static_assert(Steps * Shard * sizeof(BF16) <= Window::SlotBytes && Steps + 1 <= Window::LineWords);

struct Args {
    __gm__ BF16 *logits, *embedding, *weight;
    __gm__ int32_t* meta;
    __gm__ float* noise;
    int64_t cache, requestStride, stepStride;  // byte address and byte strides
    uint64_t tokens;
    __gm__ BF16* rows;
    __gm__ float* reduction;
    __gm__ uint8_t* window;
    int64_t rank;
};

// Cube publishes one row of a 16x128 tile to the even subblock's UB.
// Keep both slots at identical offsets on the producer and consumer.
struct Scratch {
    // On a 28-core grid the second MTE2 input can arrive before the first
    // wave has finished scoring. Keep the MTE2 and MTE3 payloads disjoint.
    struct Wave {
        BF16 logits[Stripe];
        float noise[Stripe];
        BF16 scores[Stripe];
        float winner[Record];
    };
    float projection[2][Face * Tile];
    uint64_t peers[Ranks];
    int32_t meta[8];
    BF16 embedding[Hidden];
    Wave waves[2];
    float best[Lanes];
    int32_t ids[Lanes];
    float winner[Record];
    float candidates[Owners * Record];
    uint64_t arrivals[Window::RowWords], releases[Window::RowWords];
    // Minimum grid has seven read workers per peer. DMA rows are 64-byte aligned.
    static constexpr int Groups = Shard / 32;
    static constexpr int MinWorkers = 28 * 2 / Ranks;
    BF16 gather[Steps * ((Groups + MinWorkers - 1) / MinWorkers) * 32];
};
static_assert(sizeof(Scratch) <= 192 * 1024);
static_assert(__builtin_offsetof(Scratch, projection) == 0);
static_assert(__builtin_offsetof(Scratch, gather) % 32 == 0);

__aicore__ inline int first(int owner) {
    return owner == Owners - 1 ? Shard - Stripe : owner * Stripe;
}

// On a 28-core grid the first four cores alternate A,B then B,A.
// The last weight of one step is already resident for the next step.
template<int Aic>
__aicore__ inline int stripeOwner(int core, int wave, int step) {
    if constexpr (Aic < Owners) {
        if (core + Aic < Owners) wave ^= step & 1;
    }
    return core + wave * Aic;
}

enum Flag : uint16_t { EmbeddingReady = 2, ReductionReady = 3, StepDone = 4 };
__aicore__ inline void vectorBarrier(Flag flag) {
    ffts_cross_core_sync(PIPE_MTE3, 1 | (flag << 8));
    asc_sync_block_wait(PIPE_MTE2, flag);
}

__aicore__ inline void releaseEmbedding() {
    // Gather all vector stores before notifying the resident Cube partners.
    ffts_cross_core_sync(PIPE_MTE3, 1 | (EmbeddingReady << 8));
    asc_sync_block_wait(PIPE_MTE3, EmbeddingReady);
    constexpr int VecToCube = 2 << 4;
    ffts_cross_core_sync(PIPE_MTE3, 1 | VecToCube | (EmbeddingReady << 8));
}

constexpr int Keep = 2;
constexpr int Bypass = 4;
constexpr int Streaming = 1;

template<class T>
__aicore__ inline void read(__ubuf__ T* dst, __gm__ T* src, int count, int policy = 0) {
    copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t*)dst, (__gm__ uint8_t*)src, 0, 1,
                             count * sizeof(T), 0, 0, false, policy, 0, 0);
}
template<class T>
__aicore__ inline void write(__gm__ T* dst, __ubuf__ T* src, int count, int policy = 0) {
    copy_ubuf_to_gm_align_v2((__gm__ void*)dst, (__ubuf__ void*)src, 0, 1, count * sizeof(T), policy, 0, 0);
}

// The weight shard is NZ [Hidden/16, Shard/16, 16, 16] in GM.
// L1 keeps the activation followed by one complete 512-row stripe.
struct CubeLayout {
    static constexpr int ActivationBytes = Face * Hidden * sizeof(BF16);
    static constexpr int HalfActivation = Face * Tile;
    static constexpr int HalfWeight = Tile * Tile;
    static constexpr int KBlocks = Tile / Face;
    static constexpr int NBlocks = Stripe / Face;
    static constexpr int WeightPitch = Stripe * Face * sizeof(BF16);
};
static_assert(CubeLayout::ActivationBytes + Stripe * Hidden * sizeof(BF16) <= 512 * 1024);
static_assert(2 * CubeLayout::HalfWeight * sizeof(BF16) <= 64 * 1024);

__aicore__ inline void stageWeight(__cbuf__ BF16* dst, __gm__ BF16* src, int owner) {
    using L = CubeLayout;
    asc_copy_gm2l1_align(dst, src + first(owner) * Face, Hidden / Face, L::WeightPitch,
                        0, 0, false, Keep, Shard * Face * sizeof(BF16), L::WeightPitch);
}

__aicore__ inline void projectStripe(__cbuf__ BF16* weight) {
    using L = CubeLayout;
    auto lhs = (__ca__ BF16*)0;
    auto rhs = (__cb__ BF16*)0;
    auto acc = (__cc__ float*)0;
    auto ub = (__ubuf__ Scratch*)0;
    constexpr int Continue = 2, Final = 3;
    for (int tile = 0; tile < Stripe / Tile; ++tile) {
        const int n = tile * L::KBlocks;
        asc_lock(PIPE_MTE1, 4);
        asc_copy_l12l0b(rhs, weight, n, 0, L::KBlocks, L::KBlocks, L::NBlocks, L::KBlocks);
        asc_unlock(PIPE_MTE1, 4);
        asc_lock(PIPE_M, 2);
        asc_lock(PIPE_M, 4);
        asc_mmad(acc, lhs, rhs, Face, Tile, Tile, Continue, true, false, true);
        asc_unlock(PIPE_M, 4);
        asc_unlock(PIPE_M, 2);

        asc_lock(PIPE_MTE1, 5);
        asc_copy_l12l0b(rhs + L::HalfWeight, weight, n, L::KBlocks,
                        L::KBlocks, L::KBlocks, L::NBlocks, L::KBlocks);
        asc_unlock(PIPE_MTE1, 5);
        asc_lock(PIPE_M, 3);
        asc_lock(PIPE_M, 5);
        asc_mmad(acc, lhs + L::HalfActivation, rhs + L::HalfWeight, Face, Tile, Tile, Final, true, false, false);
        asc_unlock(PIPE_M, 5);
        asc_unlock(PIPE_M, 3);

        const int slot = tile & 1;
        asc_sync_intra_wait(PIPE_FIX, slot);
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        copy_matrix_cc_to_ub(ub->projection[slot], acc, 0, Tile, 1, Tile, Face, 0, false, 0, Final,
                             QuantMode_t::NoQuant, 0, false, true, static_cast<QuantMode_post>(0), 0,
                             false, false, 0, false, false, false, false, false, false);
        asc_sync_intra_arrive(PIPE_FIX, slot);
    }
    asc_sync();
}

template<int Aic>
__aicore__ inline void cube(const Args& args, int core) {
    using L = CubeLayout;
    auto activation = (__cbuf__ BF16*)0;
    auto weight = (__cbuf__ BF16*)L::ActivationBytes;
    auto lhs = (__ca__ BF16*)0;
    asc_set_mmad_direction_n();
    if (core < Owners) stageWeight(weight, args.weight, core);
    for (int step = 0; step < Steps; ++step) {
        asc_sync_block_wait(PIPE_MTE2, EmbeddingReady);
        if (core >= Owners) continue;
        constexpr uint64_t NzLayout = (uint64_t(Face) << 32) | (1ULL << 16) | 1;
        asc_lock(PIPE_MTE2, 0);
        set_mte2_nz_para(NzLayout);
        asc_copy_gm2l1_nd2nz(activation, args.rows + step * Hidden, Hidden * sizeof(BF16), Keep, 1, Hidden, 0, false);
        asc_unlock(PIPE_MTE2, 0);
        asc_lock(PIPE_MTE1, 2);
        asc_lock(PIPE_MTE1, 0);
        asc_copy_l12l0a(lhs, activation, 0, 0, 1, L::KBlocks, 1, 1);
        asc_unlock(PIPE_MTE1, 2);
        asc_lock(PIPE_MTE1, 3);
        asc_copy_l12l0a(lhs + L::HalfActivation, activation, 0, L::KBlocks, 1, L::KBlocks, 1, 1);
        asc_unlock(PIPE_MTE1, 0);
        asc_unlock(PIPE_MTE1, 3);
        projectStripe(weight);
        if (core + Aic < Owners) {
            stageWeight(weight, args.weight, stripeOwner<Aic>(core, 1, step));
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            projectStripe(weight);
        }
    }
    // Drain both credits from both subblocks, including idle cores.
    asc_sync_intra_wait(PIPE_FIX, 0);
    asc_sync_intra_wait(PIPE_FIX, 16);
    asc_sync_intra_wait(PIPE_FIX, 1);
    asc_sync_intra_wait(PIPE_FIX, 17);
}

// Each lane retains the first maximum it sees. The final reduction resolves
// equal scores by the smallest global token, across lanes, stripes and ranks.
__simd_vf__ inline void resetMax(__ubuf__ float* best, __ubuf__ int32_t* ids) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float floor;
    vector_int32_t zero;
    asc_duplicate_scalar(floor, -3.40282347e38f);
    asc_duplicate_scalar(zero, 0);
    asc_storealign(best, floor, all);
    asc_storealign(ids, zero, all);
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void scoreTile(__ubuf__ float* best, __ubuf__ int32_t* ids,
                                  __ubuf__ BF16* logits, __ubuf__ float* projection,
                                  __ubuf__ BF16* scores, __ubuf__ float* noise,
                                  int offset, bool stochastic, float inverse) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float peak;
    vector_int32_t chosen;
    asc_loadalign(peak, best);
    asc_loadalign(chosen, ids);
    #pragma unroll
    for (int halfTile = 0; halfTile < Tile / Lanes; ++halfTile) {
        int col = offset + halfTile * Lanes;
        vector_bfloat16_t raw, bias, rounded;
        vector_float dot, base, term, sum, value;
        asc_loadalign_unpack(raw, logits + col);
        asc_loadalign(dot, projection + halfTile * Lanes);
        // Preserve both BF16 boundaries before temperature and Gumbel noise.
        asc_float2bfloat16_rn(bias, dot, all, ASC_POSITION_EVEN);
        asc_bfloat162float(base, raw, all);
        asc_bfloat162float(term, bias, all);
        asc_add(sum, base, term, all);
        asc_float2bfloat16_rn(rounded, sum, all, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(scores + col), (vector_uint32_t&)rounded, all);
        asc_bfloat162float(value, rounded, all);
        if (stochastic) {
            vector_float scaled, sample;
            asc_mul_scalar(scaled, value, inverse, all);
            asc_loadalign(sample, noise + col);
            asc_add(value, scaled, sample, all);
        }
        vector_bool take;
        vector_int32_t indices;
        asc_gt(take, value, peak, all);
        asc_arange(indices, col);
        asc_select(chosen, indices, chosen, take);
        asc_select(peak, value, peak, take);
    }
    asc_storealign(best, peak, all);
    asc_storealign(ids, chosen, all);
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void stripeWinner(__ubuf__ float* best, __ubuf__ int32_t* ids,
                                    __ubuf__ float* winner, int start) {
    vector_bool all = asc_create_mask_b32(PAT_ALL), equal;
    vector_float scores, maximum, peak, index;
    vector_int32_t invalid, tokens, valid, minimum, global;
    asc_loadalign(scores, best);
    asc_loadalign(tokens, ids);
    asc_reduce_max(maximum, scores, all);
    asc_duplicate(peak, maximum, all);
    asc_duplicate_scalar(invalid, Stripe);
    asc_eq(equal, scores, peak, all);
    asc_select(valid, tokens, invalid, equal);
    asc_reduce_min(minimum, valid, all);
    asc_add_scalar(global, minimum, start, all);
    asc_int322float_rn(index, global, all);
    asc_storealign_1st(winner, peak);
    asc_storealign_1st(winner + 1, index);
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void rankWinner(__ubuf__ float* candidates, __ubuf__ float* winner) {
    vector_bool active = asc_create_mask_b32(PAT_VL32), equal;
    vector_int32_t lane, offset, next;
    vector_float scores, tokens, maximum, peak, invalid, valid, minimum;
    asc_arange(lane, 0);
    asc_mul_scalar(offset, lane, Record, active);
    asc_add_scalar(next, offset, 1, active);
    asc_gather(scores, candidates, (vector_uint32_t&)offset, active);
    asc_gather(tokens, candidates, (vector_uint32_t&)next, active);
    asc_reduce_max(maximum, scores, active);
    asc_duplicate(peak, maximum, active);
    asc_duplicate_scalar(invalid, float(Vocabulary));
    asc_eq(equal, scores, peak, active);
    asc_select(valid, tokens, invalid, equal);
    asc_reduce_min(minimum, valid, active);
    asc_storealign_1st(winner, peak);
    asc_storealign_1st(winner + 1, minimum);
    asc_mem_bar(VST_VLD);
}

template<bool FullLogits>
__aicore__ inline void selectStripe(const Args& args, __ubuf__ Scratch* ub, int owner,
                                   int wave, int step, bool stochastic, float inverse) {
    const int col = first(owner);
    const int globalCol = args.rank * Shard + col;
    const int offset = FullLogits ? step * Vocabulary + globalCol : step * Shard + col;
    auto tileData = &ub->waves[wave];
    read(tileData->logits, args.logits + offset, Stripe);
    if (stochastic) read(tileData->noise, args.noise + step * Shard + col, Stripe);
    resetMax(ub->best, ub->ids);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (int tile = 0; tile < Stripe / Tile; ++tile) {
        const int slot = tile & 1;
        asc_sync_intra_wait(PIPE_V, slot);
        scoreTile(ub->best, ub->ids, tileData->logits, ub->projection[slot], tileData->scores,
                  tileData->noise, tile * Tile, stochastic, inverse);
        asc_sync_intra_arrive(PIPE_V, slot);
    }
    stripeWinner(ub->best, ub->ids, tileData->winner, globalCol);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
    write(args.reduction + owner * Record, tileData->winner, Record, Streaming);
    asc_sync_pipe(PIPE_MTE3);
}

__aicore__ inline void publishEmbedding(const Args& args, __ubuf__ Scratch* ub, int token, int step) {
    read(ub->embedding, args.embedding + token * Hidden, Hidden);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    write(args.rows + step * Hidden, ub->embedding, Hidden, Streaming);
    asc_sync_pipe(PIPE_MTE3);
}

struct Epoch {
    uint64_t value;
    int arrive, done, release, area;
    uint64_t previous, tag;
};

__aicore__ inline Epoch openEpoch(const Args& args) {
    const uint64_t value = asc_load_dev((__gm__ uint64_t*)(args.window + Window::Epoch));
    const int slot = value % Window::Slots;
    const int offset = slot * Window::TableBytes;
    const int next = (slot + 1) % Window::Slots;
    return {value, Window::Arrive + offset, Window::Done + offset, Window::Done + next * Window::TableBytes,
            Window::Payload + slot * Window::SlotBytes, value < Window::Slots ? 0 : value - (Window::Slots - 1),
            (value & 0x1fffULL) | 0x2000ULL};
}

__aicore__ inline void pausePoll() {
    const uint64_t until = asc_get_system_cycle() + 8;
    while (asc_get_system_cycle() < until) {}
}

__aicore__ inline void send(__ubuf__ Scratch* ub, int peer, int rank, int offset, uint64_t payload) {
    const uint64_t address = ub->peers[peer] + offset + rank * Window::Line;
    asc_store_dev((__gm__ uint64_t*)address, payload);
}

__aicore__ inline void publishEpoch(__ubuf__ Scratch* ub, int rank, int offset, uint64_t epoch) {
    #pragma unroll
    for (int peer = 0; peer < Ranks; ++peer) {
        if (peer != rank) send(ub, peer, rank, offset, epoch);
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

// Packet bits [63:50] generation, [49:32] token, [31:0] IEEE score.
// One odd subblock per remote peer forwards the local winner, while the
// leader collects the seven arrivals and materializes the next embedding.
template<class Index>
__aicore__ inline void elect(const Args& args, __ubuf__ Scratch* ub, const Epoch& epoch, int core, int step) {
    constexpr int TagShift = 50, TokenShift = 32;
    constexpr uint64_t TokenMask = (1ULL << (TagShift - TokenShift)) - 1;
    const int field = epoch.arrive + (step + 1) * sizeof(uint64_t);
    read(ub->candidates, args.reduction, Owners * Record, Keep);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    rankWinner(ub->candidates, ub->winner);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
    float high = ub->winner[0];
    int token = int(ub->winner[1]);
    if (core) {
        const uint64_t packet = (epoch.tag << TagShift) | (uint64_t(token) << TokenShift)
                              | __builtin_bit_cast(uint32_t, high);
        send(ub, (core + args.rank) % Ranks, args.rank, field, packet);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        return;
    }
    #pragma unroll
    for (int hop = 1; hop < Ranks; ++hop) {
        const int peer = (args.rank + hop) % Ranks;
        auto inbox = (__gm__ uint64_t*)(args.window + field + peer * Window::Line);
        uint64_t word = asc_load_dev(inbox);
        while ((word >> TagShift) != epoch.tag) {
            pausePoll();
            word = asc_load_dev(inbox);
        }
        const int id = (word >> TokenShift) & TokenMask;
        const float score = __builtin_bit_cast(float, uint32_t(word));
        if (score > high || (score == high && id < token)) {
            high = score;
            token = id;
        }
    }
    asc_store_dev((__gm__ Index*)args.tokens + step, static_cast<Index>(token));
    if (step + 1 < Steps) publishEmbedding(args, ub, token, step + 1);
}

template<bool Sharded>
__aicore__ inline void saveStripe(const Args& args, __ubuf__ Scratch* ub, const Epoch& epoch,
                                 int owner, int wave, int step, int row) {
    // The final Cube tile overlaps its predecessor. Each cache column
    // has one writer even though both owners participate in selection.
    const int skip = owner == Owners - 1 ? Overlap : 0;
    const int col = first(owner) + skip;
    auto src = ub->waves[wave].scores + skip;
    if constexpr (Sharded) {
        if (row < 0) return;
        auto dst = (__gm__ BF16*)(args.cache + row * args.requestStride + step * args.stepStride);
        write(dst + args.rank * Shard + col, src, Stripe - skip);
    } else {
        auto dst = (__gm__ BF16*)(args.window + epoch.area);
        write(dst + step * Shard + col, src, Stripe - skip, Bypass);
    }
    asc_sync_pipe(PIPE_MTE3);
}

__aicore__ inline void orderScalarToDma() {
    asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID5);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID5);
}

__aicore__ inline void awaitPayload(const Args& args, __ubuf__ Scratch* ub, const Epoch& epoch) {
    for (;;) {
        orderScalarToDma();
        read(ub->arrivals, (__gm__ uint64_t*)(args.window + epoch.arrive), Window::RowWords, Bypass);
        read(ub->releases, (__gm__ uint64_t*)(args.window + epoch.release), Window::RowWords, Bypass);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID5);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID5);
        asc_sync_data_barrier(mem_dsb_t::DSB_UB);
        bool ready = true;
        #pragma unroll
        for (int peer = 0; peer < Ranks; ++peer) {
            const int line = peer * Window::LineWords;
            if (peer != args.rank && (ub->arrivals[line] < epoch.value || ub->releases[line] < epoch.previous))
                ready = false;
        }
        if (ready) break;
        pausePoll();
    }
    orderScalarToDma();
}

template<int Aic>
__aicore__ inline void gatherCache(const Args& args, __ubuf__ Scratch* ub, const Epoch& epoch, int lane, int row) {
    if (!lane) {
        publishEpoch(ub, args.rank, epoch.arrive, epoch.value);
        awaitPayload(args, ub, epoch);
    }
    vectorBarrier(StepDone);
    if (row >= 0) {
        constexpr int Workers = 2 * Aic / Ranks;
        const int peer = (lane / Workers + args.rank) % Ranks;
        const int stripe = lane % Workers;
        const int lo = (stripe * Scratch::Groups / Workers) * 32;
        const int hi = ((stripe + 1) * Scratch::Groups / Workers) * 32;
        const int bytes = (hi - lo) * sizeof(BF16);
        auto src = (__gm__ BF16*)(ub->peers[peer] + epoch.area) + lo;
        auto dst = (__gm__ BF16*)(args.cache + row * args.requestStride) + peer * Shard + lo;
        copy_gm_to_ubuf_align_v2(ub->gather, src, 0, Steps, bytes, 0, 0, false, Bypass, Shard * sizeof(BF16), bytes);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_v2(dst, ub->gather, 0, Steps, bytes, 0, args.stepStride, bytes);
        asc_sync_pipe(PIPE_MTE3);
    }
    vectorBarrier(ReductionReady);
    if (!lane) publishEpoch(ub, args.rank, epoch.done, epoch.value);
}

template<class Index, bool Sharded, int Aic, bool FullLogits>
__aicore__ inline void vectorSteps(const Args& args, int core, int sub) {
    asc_sync_intra_arrive(PIPE_V, 1);
    asc_sync_intra_arrive(PIPE_V, 0);
    const uint64_t saved = asc_get_ctrl();
    asc_set_ctrl(saved & ~((1ULL << 56) | (1ULL << 48)));
    const int lane = core * 2 + sub;
    const Epoch epoch = openEpoch(args);
    auto ub = (__ubuf__ Scratch*)0;
    read(ub->peers, (__gm__ uint64_t*)args.window, Ranks);
    read(ub->meta, args.meta, 8);
    asc_sync();
    const int row = ub->meta[1];
    const float temperature = __builtin_bit_cast(float, ub->meta[2]);
    const bool stochastic = temperature > 0.f;
    const float inverse = stochastic ? 1.f / temperature : 1.f;
    if (lane == 1) publishEmbedding(args, ub, ub->meta[0], 0);
    releaseEmbedding();

    if constexpr (Sharded) {
        if (sub && core > 0 && core < Ranks) {
            const int peer = (args.rank + core) % Ranks;
            auto release = (__gm__ uint64_t*)(args.window + epoch.release + peer * Window::Line);
            while (asc_load_dev(release) < epoch.previous) pausePoll();
        }
    }
    constexpr int Waves = (Owners + Aic - 1) / Aic;
    for (int step = 0; step < Steps; ++step) {
        if (!sub) {
            #pragma unroll
            for (int wave = 0; wave < Waves; ++wave) {
                const int owner = stripeOwner<Aic>(core, wave, step);
                if (owner < Owners) selectStripe<FullLogits>(args, ub, owner, wave, step, stochastic, inverse);
            }
        }
        vectorBarrier(ReductionReady);
        if (!sub) {
            #pragma unroll
            for (int wave = 0; wave < Waves; ++wave) {
                const int owner = stripeOwner<Aic>(core, wave, step);
                if (owner < Owners) saveStripe<Sharded>(args, ub, epoch, owner, wave, step, row);
            }
        } else if (core < Ranks) {
            elect<Index>(args, ub, epoch, core, step);
        }
        if (step + 1 < Steps) releaseEmbedding();
        vectorBarrier(StepDone);
    }
    if constexpr (Sharded) {
        if (sub && core > 0 && core < Ranks) {
            send(ub, (args.rank + core) % Ranks, args.rank, epoch.done, epoch.value);
            asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        }
    } else {
        gatherCache<Aic>(args, ub, epoch, lane, row);
    }
    if (lane == int(Sharded)) {
        asc_store_dev((__gm__ uint64_t*)(args.window + Window::Epoch), epoch.value + uint64_t(1));
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    }
    asc_set_ctrl(saved);
}

template<class Index, bool Sharded, int Aic, bool FullLogits>
__global__ __aicore__ __schedmode__(1) void chain(Args args) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    static_assert(Aic == 28 || Aic == 32 || Aic == 36);
    asc_init();
    asc_set_ctrl(0x1000000000000008ULL | (asc_get_ctrl() & (1ULL << 48)));
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_gm2ub_loop_size(1, 1);
    asc_set_ub2gm_loop_size(1, 1);
    asc_set_l0c2gm_config(0, 0, false);
    asc_set_l0c_copy_prequant(0);
    asc_set_l0c2gm_quant_post(0);
    asc_set_gm2l1_pad(0);
    if ASCEND_IS_AIC { cube<Aic>(args, block_idx); }
    if ASCEND_IS_AIV { vectorSteps<Index, Sharded, Aic, FullLogits>(args, block_idx, asc_get_sub_block_id()); }
}

// Existing exports pair vocabulary-wide input with a sharded cache.
// Input row pitch and output ownership are independent for DSpark.
template<class Index, bool Sharded, int Aic, bool FullLogits = Sharded>
inline void launch(void* x, void* embedding, void* weight, void* meta, void* noise, int64_t cache,
                   int64_t s0, int64_t s1, void* ids, void* rows, void* reduction, void* window,
                   int64_t rank, void* stream) noexcept {
    Args args{(BF16*)x, (BF16*)embedding, (BF16*)weight, (int32_t*)meta, (float*)noise, cache, s0, s1,
              reinterpret_cast<uint64_t>(ids), (BF16*)rows, (float*)reduction, (uint8_t*)window, rank};
    chain<Index, Sharded, Aic, FullLogits><<<Aic, 0, static_cast<aclrtStream>(stream)>>>(args);
}

// Host ABI is independent of the execution grid.
