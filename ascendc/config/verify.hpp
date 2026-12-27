#pragma once

#include "kernel_config.hpp"
#include "../memory/verify_scratch.hpp"
#include "../abi/launch.hpp"

// One translation unit per compiled bucket. No runtime dispatch in the device loop.
using Cfg = dsv41::KernelPolicy<DSV41_VERIFY_BATCH, 32>;
using Ca = dsv41::config::VerifyMode;
static_assert(Cfg::ranks == 8 && Cfg::verify);
using Ub = dsv41::memory::UbLayout<Cfg>;
using L1Map = dsv41::memory::L1Layout<Cfg>;
using Arena = dsv41::memory::DirectUbArena<Cfg>;
using Scratch = dsv41::memory::VerifyScratch<Cfg>;
