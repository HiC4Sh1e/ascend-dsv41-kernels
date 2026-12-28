// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace dsv41::vector {
// Resident launches must fit the smallest supported 950DT (28C/56 AIV).
constexpr int kMaxResidentAiv = 56;

constexpr int residentGrid(int workers) {
    return workers < kMaxResidentAiv ? workers : kMaxResidentAiv;
}
}  // namespace dsv41::vector
