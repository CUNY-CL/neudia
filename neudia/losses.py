"""Neudia loss functions."""

import torch
from torch import nn

from . import defaults


class CandidateCrossEntropyLoss(nn.Module):
    """Cross-entropy which smooths only over each position's candidate tags.

    Args:
        label_smoothing: label smoothing coefficient.
    """

    def __init__(self, label_smoothing: float = defaults.LABEL_SMOOTHING):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Computes mean loss over positions whose gold tag is a candidate.

        This excludes padding, and gold tags unseen in training.

        Args:
            logits: N x C x L tensor, with non-candidates set to NEG_EPSILON.
            target: N x L tensor of gold tag indices.

        Returns:
            Scalar loss.
        """
        log_probs = nn.functional.log_softmax(
            logits, dim=1, dtype=torch.float32
        )
        # The midpoint threshold is robust to rounding in half precision.
        candidates = logits > defaults.NEG_EPSILON / 2
        nll = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        # Padding positions have no candidates, hence the clamp.
        uniform = -log_probs.masked_fill(~candidates, 0).sum(
            dim=1
        ) / candidates.sum(dim=1).clamp(min=1)
        loss = torch.lerp(nll, uniform, self.label_smoothing)
        scored = candidates.gather(1, target.unsqueeze(1)).squeeze(1)
        # The clamp avoids NaN when a batch has no scorable positions.
        return loss[scored].sum() / scored.sum().clamp(min=1)
