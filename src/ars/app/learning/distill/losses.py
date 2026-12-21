"""Distillation losses: diagonal-Gaussian KL in either direction, and auxiliary-head losses."""
import torch
import torch.nn.functional as F


def gaussian_kl(mu_p, std_p, mu_q, std_q):
    """KL(p || q) of diagonal Gaussians, summed over the last dimension: (...,)."""
    var_p, var_q = std_p.square(), std_q.square()
    return (torch.log(std_q / std_p) + (var_p + (mu_p - mu_q).square()) / (2 * var_q) - .5).sum(-1)


def action_loss(student, teacher, reverse_weight=0.):
    """Mean of (1 - w) KL(teacher || student) + w KL(student || teacher) over the batch.

    Forward KL (w = 0) is the behaviour-cloning / DAgger objective (moment matching: the student covers the teacher);
    reverse KL (w = 1) is on-policy distillation's per-step objective on the student's own states (mode seeking).
    ``student`` and ``teacher`` are (mean, std) pairs; the teacher is constant (no gradient)."""
    (mu_s, std_s), (mu_t, std_t) = student, (teacher[0].detach(), teacher[1].detach())
    loss = 0.
    if reverse_weight < 1:
        loss = loss + (1 - reverse_weight) * gaussian_kl(mu_t, std_t, mu_s, std_s).mean()
    if reverse_weight > 0:
        loss = loss + reverse_weight * gaussian_kl(mu_s, std_s, mu_t, std_t).mean()
    return loss


def aux_loss(predictions, targets, layout):
    """Sum of per-head losses: MSE for 'value' heads, BCE-with-logits for 'binary' heads.

    ``layout``: [(name, width, kind)] in target column order; ``predictions`` {name: (B, width)}; ``targets`` (B, sum
    of widths). Returns (total, {name: loss})."""
    total, parts, start = 0., {}, 0
    for name, width, kind in layout:
        target = targets[:, start:start + width]
        start += width
        if kind == 'binary':
            parts[name] = F.binary_cross_entropy_with_logits(predictions[name], target)
        else:
            parts[name] = F.mse_loss(predictions[name], target)
        total = total + parts[name]
    return total, parts
