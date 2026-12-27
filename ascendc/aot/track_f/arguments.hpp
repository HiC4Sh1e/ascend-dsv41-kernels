// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "schedule.hpp"

namespace dsv41::aot::track_f {
// Addresses cross the host/device boundary as plain 64-bit values.
// Each stage supplies the memory space and element type when it binds a view.
using Address = uint64_t;

struct OutputProjection {
    Address attention, cosine, sine;
    Address rotated, rotatedScale, scaleScratch, intermediate, intermediateScale;
};

struct HyperConnection {
    Address window;
    int64_t rank;
    Address pre, post, mix, scratch;
    Address residual, nextPre, nextPost, nextMix;
    Address hidden, quantized, scale;
    float normEpsilon, mixEpsilon;
};

struct Experts {
    Address imageMask;
    float multiplier;
    Address logits, ids, probability, routes;
    Address input, inputScale, sharedGate;
    Address gateUp, activated, activatedScale, down;
    Address sharedInput, sharedScale, sharedOutput, output;
};

struct FrontEnd {
    Address nextHidden, input, inputScale;
    float normEpsilon, mixEpsilon;
    Address cosine, sine, combined, scaleScratch;
    Address quantized, scale, normalized, query;
    float queryEpsilon, keyEpsilon;
};

struct Attention {
    Address indices, lengths, sequence, plan, scratch, addressTable;
    int64_t indexWidth, tablePitch, pageRows, tableWidth, workspaceBytes;
    float scale;
    int32_t batchConsistency;
};

struct Compressed {
    Address cache, indices, table, lengths;
    int64_t pageStride, tablePitch, pageRows, tableWidth;
};

struct Consumer {
    Address weightPartial, query, queryScale, weight;
    Address keys, keyScales, table;
    int64_t tablePitch;
    Address positions, used, candidates, counts, scores, gather, queryKey;
};

struct Arguments {
    OutputProjection projection;
    HyperConnection connection;
    Experts experts;
    FrontEnd front;
    Attention attention;
    Compressed compressed;
    Consumer consumer;
    Address descriptors;
    Chain chain;
};
static_assert(sizeof(Arguments) <= 1024);
} // namespace dsv41::aot::track_f
