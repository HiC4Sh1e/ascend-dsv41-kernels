#pragma once

#include "config/verify.hpp"

// The external CA header still consumes these four compile options.
// Keep them private to its include boundary.
#define W28_CA_CLEAN_SYNC
#define W28_CA_SKIP_DEAD_QB
#define W28_CA_SKIP_DEAD_WKV_CA3
#define W29_NOINLINE_CA
#include "w9_ca.hpp"
#undef W29_NOINLINE_CA
#undef W28_CA_SKIP_DEAD_WKV_CA3
#undef W28_CA_SKIP_DEAD_QB
#undef W28_CA_CLEAN_SYNC

// The external CA kernels have distinct packet formats before, at and
// after the stride transition. Only the first two consume shared UB.
__aicore__ __forceinline__ void run_ca_packet(int32_t phase, __ubuf__ uint8_t *shared_ca,
                                              const __gm__ uint64_t *packet) {
    if (phase < 4)
        w9_run2(shared_ca, packet);
    else if (phase == 4)
        w9_run1(shared_ca, packet);
    else
        w9_run3(packet);
}

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/epilogue/operators.hpp>
#include "res_nz.hpp"
#include "res_nz_fp8.hpp"
static constexpr uint32_t kResSF8Offset = 0x03E00001u;
static constexpr uint32_t kResSF8MinPlus = 0x00800000u + kResSF8Offset;
#include "native.hpp"
#include "routed_w2.hpp"
using namespace deep_gemm;
#include "head_join.hpp"
#include "eng.hpp"
namespace engram_backend = w12eng;
#include "head_projection.hpp"
#include "res_round5.hpp"
#include "memory/peer_pull.hpp"

static constexpr uint32_t kResAttnDim = 4096;
static constexpr uint32_t kResWoMid = 1024;
static constexpr uint32_t kResQRank = 1280;
static constexpr uint32_t kResQkvN = 1792;
static constexpr uint32_t kResMidSfStr = Cfg::bm;
static constexpr uint32_t kResHeads = 8;
static constexpr uint32_t kResHeadDim = 512;

static constexpr uint64_t kResLocalFlags = Arena::local_flags.offset;
static constexpr uint64_t kResLocalEpoch = Arena::local_epoch.offset;
static constexpr uint64_t kResSlotStride = Arena::slot;
static constexpr int64_t kResTimeoutClk = 5'000'000'000LL;
static constexpr float kResSmScale = 0.044194173824159216f;
static constexpr float kResNegLarge = -1.0e20f;

static constexpr uint32_t kStripeBegin = 12u; // 20 stripe blocks [12..31] = 40 AIVs
static constexpr uint32_t kSharedBegin = 28u; // 4 shared blocks [28..31]
static constexpr uint32_t kFfnBegin = 30u;
static constexpr uint32_t kSinkhornBegin = 29u;
static constexpr uint32_t kSinkhornEnd = 32u;

static_assert(Arena::route_stride >= 256u);
