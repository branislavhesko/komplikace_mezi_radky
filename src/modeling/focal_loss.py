import torch.nn.functional as F


def focal_loss(logits, targets, valid, alpha=0.25, gamma=2.0):
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    a_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = a_t * (1 - p_t) ** gamma * ce
    loss = loss * valid[..., None]
    return loss.sum() / targets.sum().clamp(min=1.0) 