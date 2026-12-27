#pragma once
#include "device.hpp"
namespace dsv41::aot::track_f::hc {
template<int Owners>
__simd_vf__ inline void resolveMix(__ubuf__ float *partials, float normEps, __ubuf__ float *scale,
                                   __ubuf__ float *bias, float hcEps, __ubuf__ float *pre, __ubuf__ float *post,
                                   __ubuf__ float *comb) {
    vector_bool active = asc_create_mask_b32(PAT_ALL);
    vector_bool halfMask = asc_create_mask_b32(PAT_VL32);
    vector_bool quarterMask = asc_create_mask_b32(PAT_VL8);
    vector_uint32_t lane; asc_arange(*(vector_int32_t *)&lane, static_cast<int32_t>(0));
    vector_float first; asc_loadalign(first, partials);
    vector_float second; asc_loadalign(second, partials + (Owners * 32));
    vector_float accumA = first;
    vector_float accumB = second;
#pragma unroll 2
    for (int32_t part = 1; part < Owners / 2; part += 1) {
        vector_float termA; asc_loadalign(termA, partials + ((part * 64)));
        vector_float nextA; asc_add(nextA, accumA, termA, active);
        vector_float termB; asc_loadalign(termB, partials + (((part * 64) + (Owners * 32))));
        vector_float nextB; asc_add(nextB, accumB, termB, active);
        accumA = nextA;
        accumB = nextB;
    }
    vector_uint32_t upperIndex; asc_add_scalar(upperIndex, lane, 32, halfMask);
    vector_float upperA; asc_gather(upperA, accumA, upperIndex);
    vector_float logitsA; asc_add(logitsA, accumA, upperA, halfMask);
    vector_float upperB; asc_gather(upperB, accumB, upperIndex);
    vector_float logitsB; asc_add(logitsB, accumB, upperB, halfMask);
    vector_bool lower; asc_lt_scalar(lower, lane, 32, active);
    vector_uint32_t laneMask; asc_duplicate_scalar(laneMask, 31);
    vector_uint32_t inner; asc_and(inner, lane, laneMask, active);
    vector_float shifted; asc_gather(shifted, logitsB, inner);
    vector_float logits; asc_select(logits, logitsA, shifted, lower);
    vector_uint32_t normA; asc_duplicate_scalar(normA, 24);
    vector_uint32_t normB; asc_duplicate_scalar(normB, 56);
    vector_uint32_t normIndex; asc_select(normIndex, normA, normB, lower);
    vector_float ones; asc_duplicate_scalar(ones, 1.0f);
    vector_float sumSquares; asc_gather(sumSquares, logits, normIndex);
    vector_float meanSquare; asc_mul_scalar(meanSquare, sumSquares, 4.88281257E-5f, active);
    vector_float variance; asc_add_scalar(variance, meanSquare, normEps, active);
    vector_float rms; asc_sqrt(rms, variance, active);
    vector_float inverse; asc_div(inverse, ones, rms, active);
    vector_float preScale; asc_loadalign_brc(preScale, scale);
    vector_float postScale; asc_loadalign_brc(postScale, scale + 1);
    vector_float combScale; asc_loadalign_brc(combScale, scale + 2);
    vector_bool isGate; asc_lt_scalar(isGate, inner, 8, active);
    vector_float otherScale; asc_select(otherScale, postScale, combScale, isGate);
    vector_bool isPre; asc_lt_scalar(isPre, inner, 4, active);
    vector_float multiplier; asc_select(multiplier, preScale, otherScale, isPre);
    vector_float biasRow; asc_loadalign(biasRow, bias);
    vector_float affine; asc_gather(affine, biasRow, inner);
    vector_float normalized; asc_mul(normalized, logits, inverse, active);
    asc_mula(affine, normalized, multiplier, active);
    vector_uint32_t headMask; asc_duplicate_scalar(headMask, 3);
    vector_uint32_t head; asc_and(head, lane, headMask, quarterMask);
    vector_uint32_t rowBit; asc_duplicate_scalar(rowBit, 4);
    vector_uint32_t rowFlag; asc_and(rowFlag, lane, rowBit, quarterMask);
    vector_uint32_t rowOffset; asc_shiftleft_scalar(rowOffset, rowFlag, 3, quarterMask);
    vector_uint32_t preIndex; asc_add(preIndex, head, rowOffset, quarterMask);
    vector_float zero; asc_duplicate_scalar(zero, 0.0f);
    vector_float preValue; asc_gather(preValue, affine, preIndex);
    vector_float preExp; asc_exp_sub(preExp, zero, preValue, quarterMask);
    vector_float preDenom; asc_add_scalar(preDenom, preExp, 1.0f, quarterMask);
    vector_float preSigmoid; asc_div(preSigmoid, ones, preDenom, quarterMask);
    vector_float preWeight; asc_add_scalar(preWeight, preSigmoid, hcEps, quarterMask);
    asc_storealign(pre, preWeight, quarterMask);
    vector_uint32_t postIndex; asc_add_scalar(postIndex, preIndex, 4, quarterMask);
    vector_float postValue; asc_gather(postValue, affine, postIndex);
    vector_float postExp; asc_exp_sub(postExp, zero, postValue, quarterMask);
    vector_float postDenom; asc_add_scalar(postDenom, postExp, 1.0f, quarterMask);
    vector_float postSigmoid; asc_div(postSigmoid, ones, postDenom, quarterMask);
    vector_float postWeight; asc_mul_scalar(postWeight, postSigmoid, 2.0f, quarterMask);
    asc_storealign(post, postWeight, quarterMask);
    vector_uint32_t matrixMask; asc_duplicate_scalar(matrixMask, 15);
    vector_uint32_t matrixLane; asc_and(matrixLane, lane, matrixMask, halfMask);
    vector_uint32_t matrixBit; asc_duplicate_scalar(matrixBit, 16);
    vector_uint32_t matrixFlag; asc_and(matrixFlag, lane, matrixBit, halfMask);
    vector_uint32_t matrixOffset; asc_shiftleft_scalar(matrixOffset, matrixFlag, 1, halfMask);
    vector_uint32_t matrixBase; asc_add(matrixBase, matrixLane, matrixOffset, halfMask);
    vector_uint32_t combIndex; asc_add_scalar(combIndex, matrixBase, 8, halfMask);
    vector_float matrix; asc_gather(matrix, affine, combIndex);
    vector_uint32_t bit0; asc_duplicate_scalar(bit0, 1);
    vector_uint32_t adjacent; asc_xor(adjacent, lane, bit0, halfMask);
    vector_uint32_t bit1; asc_duplicate_scalar(bit1, 2);
    vector_uint32_t across; asc_xor(across, lane, bit1, halfMask);
    vector_uint32_t vertical; asc_xor(vertical, lane, rowBit, halfMask);
    vector_uint32_t bit3; asc_duplicate_scalar(bit3, 8);
    vector_uint32_t opposite; asc_xor(opposite, lane, bit3, halfMask);
    vector_float mate; asc_gather(mate, matrix, adjacent);
    vector_float peakPair; asc_max(peakPair, matrix, mate, halfMask);
    vector_float peer; asc_gather(peer, peakPair, across);
    vector_float peak; asc_max(peak, peakPair, peer, halfMask);
    vector_float numerators; asc_exp_sub(numerators, matrix, peak, halfMask);
    vector_float neighbor; asc_gather(neighbor, numerators, adjacent);
    vector_float sumPair; asc_add(sumPair, numerators, neighbor, halfMask);
    vector_float other; asc_gather(other, sumPair, across);
    vector_float rowSum; asc_add(rowSum, sumPair, other, halfMask);
    vector_float probability; asc_div(probability, numerators, rowSum, halfMask);
    vector_float shiftedProb; asc_add_scalar(shiftedProb, probability, hcEps, halfMask);
    vector_float neighborRow; asc_gather(neighborRow, shiftedProb, vertical);
    vector_float rowPair; asc_add(rowPair, shiftedProb, neighborRow, halfMask);
    vector_float otherRows; asc_gather(otherRows, rowPair, opposite);
    vector_float columnSum; asc_add(columnSum, rowPair, otherRows, halfMask);
    vector_float columnDenom; asc_add_scalar(columnDenom, columnSum, hcEps, halfMask);
    vector_float initial; asc_div(initial, shiftedProb, columnDenom, halfMask);
    vector_float sinkhorn = initial;
#pragma unroll 2
    for (int32_t step = 0; step < 19; step += 1) {
        vector_float rowNeighbor; asc_gather(rowNeighbor, sinkhorn, adjacent);
        vector_float rowPairSum; asc_add(rowPairSum, sinkhorn, rowNeighbor, halfMask);
        vector_float rowPeer; asc_gather(rowPeer, rowPairSum, across);
        vector_float rowTotal; asc_add(rowTotal, rowPairSum, rowPeer, halfMask);
        vector_float rowDenom; asc_add_scalar(rowDenom, rowTotal, hcEps, halfMask);
        vector_float rowNormalized; asc_div(rowNormalized, sinkhorn, rowDenom, halfMask);
        vector_float colNeighbor; asc_gather(colNeighbor, rowNormalized, vertical);
        vector_float colPairSum; asc_add(colPairSum, rowNormalized, colNeighbor, halfMask);
        vector_float colPeer; asc_gather(colPeer, colPairSum, opposite);
        vector_float colTotal; asc_add(colTotal, colPairSum, colPeer, halfMask);
        vector_float colDenom; asc_add_scalar(colDenom, colTotal, hcEps, halfMask);
        vector_float colNormalized; asc_div(colNormalized, rowNormalized, colDenom, halfMask);
        sinkhorn = colNormalized;
    }
    asc_storealign(comb, sinkhorn, halfMask);
    asc_mem_bar(VST_VLD);
}
}  // namespace dsv41::aot::track_f::hc
