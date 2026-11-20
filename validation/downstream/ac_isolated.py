"""Batch candidate scoring while retaining independent-forward AC statistics."""
from contextvars import ContextVar

import torch

import batched
from custom_components import adaptive_clustering as ac


_CANDIDATES = ContextVar("candidate_isolation", default=None)


@torch.no_grad()
def candidate_mad_feature_weights(inputs, labels, num_experts, eps=1e-4, clip_multiple=10.0):
    """Apply the original MAD formula separately to each unpadded candidate."""
    sequence_ids, valid, batch_size = _CANDIDATES.get()
    x = inputs.detach().float()[valid]
    groups = sequence_ids[valid] * num_experts + labels.detach().long()[valid]
    group_count = batch_size * num_experts
    counts = torch.bincount(groups, minlength=group_count).float()
    sums = x.new_zeros((group_count, x.shape[-1]))
    sums.index_add_(0, groups, x)
    means = sums / counts.clamp_min(1).unsqueeze(1)
    deviations = torch.zeros_like(sums)
    deviations.index_add_(0, groups, (x - means[groups]).abs())
    deviations /= counts.clamp_min(1).unsqueeze(1)
    inverse = (deviations + eps).reciprocal().view(batch_size, num_experts, -1)
    occupied = (counts > 0).view(batch_size, num_experts, 1)
    value_count = (occupied.sum(dim=(1, 2)) * x.shape[-1]).clamp_min(1)
    scale = (inverse * occupied).sum(dim=(1, 2)) / value_count
    clipped = torch.minimum(inverse, clip_multiple * scale[:, None, None])
    average = (clipped * occupied).sum(dim=(1, 2)) / value_count
    weights = clipped / average.clamp_min(eps)[:, None, None]
    return torch.where(occupied, weights, torch.ones_like(weights)).reshape(group_count, -1)


def offset_previous_labels(module, inputs):
    state = ac.AC_STATE.get()
    if state.labels is not None:
        sequence_ids, _, _ = _CANDIDATES.get()
        state.labels = sequence_ids * module.num_experts + state.labels


class CandidateIsolatedACLM(batched.BatchedNativeLM):
    def __init__(self, model, tokenizer, evaluation):
        super().__init__(model, tokenizer, evaluation)
        ac.mad_feature_weights = candidate_mad_feature_weights
        for module in model.modules():
            if isinstance(module, ac.Reviewer1ACMoE):
                module.register_forward_pre_hook(offset_previous_labels)

    def _score_batch(self, requests, indices, sequences):
        batch_size = len(sequences)
        width = max(map(len, sequences))
        lengths = torch.tensor([len(row) for row in sequences], device=self.device)
        valid = (torch.arange(width, device=self.device)[None, :] < lengths[:, None]).reshape(-1)
        sequence_ids = torch.arange(batch_size, device=self.device).repeat_interleave(width)
        token = _CANDIDATES.set((sequence_ids, valid, batch_size))
        try:
            return super()._score_batch(requests, indices, sequences)
        finally:
            _CANDIDATES.reset(token)
