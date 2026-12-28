# SPDX-License-Identifier: Apache-2.0
"""R22.6 (W4B v4.6): Native FP4xFP4 MX Cube MoE + Fixed-Offset Nested Slicing +
Adaptive Sigma(S_t)<=16 + 2-Wave UP->SwiGLU(lane==1)->Preloaded-DOWN (06a/06b/06c)."""

H, LIVE_K, KP, N_UP = 5120, 288, 320, 576
UP_TILE, UP_CHUNK, UP_STEP = 96, 1280, 640
DN_BIG, DN_SUB = 320, 160
DN_TILE_BYTES = DN_BIG * KP // 2  # 51,200 B (5 x 320 x 32 B 1D NZ, single DMA)
TARGET_EXPERTS, TARGET_TOKENS, TARGET_TOPK, TARGET_ROUTES = 384, 6, 6, 36
DSPARK_EXPERTS, DSPARK_TOKENS, DSPARK_TOPK, DSPARK_ROUTES = 128, 5, 3, 15
DEDUP_META_I32 = 128  # [0]=num_u, [1..36]=desc, [40..75]=orig, [80..115]=(u<<3)|tok
