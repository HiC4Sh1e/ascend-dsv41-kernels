# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from dsv41_kernels.moe import pack_local_w4a8, run_local_w4a8


@pytest.mark.parametrize("down,n,k,tile", [(False, 640, 5120, 128), (True, 5120, 320, 160)])
def test_tp8_w4a8_layout(down, n, k, tile):
    w = torch.randint(256, (2, n, k // 2), dtype=torch.uint8)
    s = torch.randint(255, (2, n, k // 32), dtype=torch.uint8)
    s[0, -1, -1] = 254
    packed, sw = pack_local_w4a8(w, s, down=down)
    assert packed.shape == (2, n * k // 2)
    assert sw.shape == (2, n * k // 32)
    assert torch.equal(packed.view(2, -1, k // 64, tile, 32).transpose(2, 3).reshape_as(w), w)
    assert torch.equal(sw.view(2, -1, k // 64, tile, 2).transpose(2, 3).reshape_as(s), s)
    s[0, -1, -1] = 255
    with pytest.raises(ValueError, match="E8M0"):
        pack_local_w4a8(w, s, down=down)


@pytest.mark.parametrize("m,topk", [(5, 6), (7, 6), (6, 3), (8, 3), (9, 6)])
def test_reject_wrong_local_w4a8_route_count(m, topk):
    with pytest.raises(ValueError):
        run_local_w4a8(torch.empty(m, 5120, dtype=torch.bfloat16), torch.zeros(m, topk, dtype=torch.long),
                       torch.ones(m, topk), ())
