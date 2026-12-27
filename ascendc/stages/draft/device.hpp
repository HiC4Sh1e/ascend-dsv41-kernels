#pragma once

#include "abi/launch.hpp"
#include "memory/res_nz_fp8.hpp"
#include "memory/collectives_draft.hpp"
#include "stages/draft/scratch.hpp"
#include <deep_gemm/epilogue/operators.hpp>

namespace dsv41::draft {

// Device-only bindings for the fixed Draft shape. Host contracts include scratch.hpp directly.
using namespace deep_gemm;
using Policy = config::Draft;
using Shape = Policy::Shape;
using Owner = memory::DraftOwner;
using Arena = Owner::Arena;
using L1Map = memory::L1Layout<Shape>;
using abi::DescCol;
using abi::LayerDesc;

constexpr auto dense_l2 = asc_load_l2_cache_mode::NOTALLOC_KEEP;

static constexpr uint32_t kAttnDim = 4096;
static constexpr uint32_t kWoMid = 1024;
static constexpr uint32_t kQRank = 1280;
static constexpr uint32_t kQkvN = 1792;
static constexpr uint32_t kHeads = 8;
static constexpr uint32_t kHeadDim = 512;
static constexpr float kSmScale = 0.044194173824159216f;
static constexpr float kNegLarge = -1.0e20f;
static constexpr uint32_t kFirstStripeBlock = 12u;
static constexpr uint32_t kFirstSharedBlock = 28u;
static constexpr uint32_t kSinkhornEnd = 32u;
static constexpr uint32_t kSF8Offset = 0x03E00001u;
static constexpr uint32_t kSF8MinPlus = 0x00800000u + kSF8Offset;

} // namespace dsv41::draft
