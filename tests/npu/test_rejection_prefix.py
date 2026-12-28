"""Check the rejection kernel with greedy and uniform draft distributions."""

import pytest
import torch
import torch_npu  # noqa: F401

from dsv41_kernels.spec_decode import rejection_sampler as sampler


@torch.no_grad()
def test_rejection_prefix():
    with torch.device("npu"):
        inputs = dict(
            target_logits=torch.zeros(6, 8),
            target_argmax=torch.tensor([[2], [3], [4], [5], [6], [7]]),
            target_max=torch.ones(6, 1),
            target_sumexp=torch.ones(6, 1),
            draft_sampled=torch.tensor([-1, 2, 3, -1, 4, 6]),
            cu_num_logits=torch.tensor([0, 3, 6], dtype=torch.int32),
            positions=torch.arange(6),
            idx_mapping=torch.tensor([1, 0], dtype=torch.int32),
            temperature=torch.zeros(2),
            seeds=torch.tensor([31, 32]),
            steps=2,
        )
        sampled, accepted, target_lse, draft_lse = sampler.run_rejection_prefix(**inputs)
        assert accepted.tolist() == [2, 0]
        assert sampled[0, :2].tolist() == [2, 3] and sampled[1, 0] == 5
        assert target_lse.tolist() == draft_lse.tolist() == [0.0, 0.0]
        # Identical uniform target and draft distributions have ratio one.
        # The placeholder must still terminate the second request.
        stats = torch.full((6, 1), 8.0)
        dense = dict(
            inputs,
            temperature=torch.ones(2),
            target_max=torch.zeros(6, 1),
            target_sumexp=stats,
            draft_logits=torch.zeros(2, 2, 8),
            draft_max=torch.zeros(6, 1),
            draft_sumexp=stats,
            draft_sampled=torch.tensor([-1, 2, 3, -1, 4, -1]),
        )
        sampled, accepted, target_lse, draft_lse = sampler.run_rejection_prefix(**dense)
        assert accepted.tolist() == [2, 1] and sampled[0, :2].tolist() == [2, 3] and sampled[1, 0] == 4
        assert torch.equal(target_lse, draft_lse)
        torch.testing.assert_close(target_lse, torch.full((2,), 8.0).log())
        with pytest.raises(ValueError):
            sampler.run_rejection_prefix(**inputs, draft_logits=torch.zeros(2, 2, 8))
        with pytest.raises(ValueError):
            sampler.run_rejection_prefix(**inputs, synthetic_rates=torch.ones(2), cumulative_log_p=torch.zeros(6))
