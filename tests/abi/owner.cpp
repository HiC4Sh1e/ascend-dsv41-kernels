#include "memory/collectives_owner_rsag.hpp"

using dsv41::KernelPolicy;
using dsv41::memory::OwnerReduceScatter;
using dsv41::memory::OwnerStage;

// Original TP8 wire coordinates, intentionally independent of layout.hpp.
template <unsigned BS>
constexpr bool covers_every_quarter() {
    using Owner = OwnerReduceScatter<KernelPolicy<BS, 32>>;
    constexpr unsigned rows = BS * 6;
    constexpr unsigned flags = 4194304 + 3984 * 1024;
    unsigned next_input = 0;
    for (unsigned rank = 0; rank < 8; ++rank) {
        unsigned next_output = 0;
        for (unsigned worker = 0; worker < 20; ++worker) {
            const auto part = Owner::slice(rank, worker);
            const unsigned expected_rows = BS == 3 ? 4 + worker % 2 : 6;
            if (part.rows != expected_rows || part.stripe != rank * 5 + worker / 4) return false;
            if (part.flag != flags + (rank * 20 + worker) * 64) return false;
            if (part.input != next_input || part.output != next_output) return false;
            next_input += part.rows * 256;
            next_output += part.rows * 512;
        }
        if (next_output != 5 * rows * 512 || next_output > 65536) return false;
    }
    return next_input == 40 * rows * 256;
}

static_assert(covers_every_quarter<3>());
static_assert(covers_every_quarter<4>());
using Owner = OwnerReduceScatter<KernelPolicy<4, 32>>;
static_assert(Owner::page(OwnerStage::Wo, 0) == 4194304 + 3728 * 1024);
static_assert(Owner::page(OwnerStage::Wo, 1) == 4194304 + 3792 * 1024);
static_assert(Owner::page(OwnerStage::Moe, 2) == 4194304 + 3856 * 1024);
static_assert(Owner::page(OwnerStage::Moe, 3) == 4194304 + 3920 * 1024);
