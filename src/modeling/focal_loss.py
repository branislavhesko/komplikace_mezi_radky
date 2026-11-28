import torch
import torch.nn.functional as F


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Sigmoid focal loss summed over valid candidate spans and normalized by the number of positives.

    Normalizing by positives (as in RetinaNet) rather than by all `N * K` candidates keeps the loss
    O(1): positives are ~1e-4 of candidates here, so a per-candidate mean would shrink the span
    signal by ~4 orders of magnitude relative to the classification loss.
    """
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    a_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = a_t * (1.0 - p_t) ** gamma * ce
    valid_mask = valid[..., None].to(loss.dtype)
    loss = loss * valid_mask
    num_pos = (targets * valid_mask).sum().clamp(min=1.0)
    return loss.sum() / num_pos
