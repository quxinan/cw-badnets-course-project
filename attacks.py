"""Educational CW-L2 and BadNets implementations for image classifiers."""
from __future__ import annotations
import torch
import torch.nn.functional as F


def cw_l2(model, images, labels, *, targeted=False, target_labels=None,
          c=1.0, kappa=0.0, steps=200, lr=0.01, binary_search_steps=5):
    """Carlini-Wagner L2 attack on inputs normalized to [0,1]. Returns adversarial images."""
    images = images.detach()
    labels = labels.detach().long()
    if targeted:
        if target_labels is None:
            raise ValueError("target_labels required for targeted CW")
        goal = target_labels.detach().long()
    else:
        goal = labels
    # tanh parameterization keeps candidates in [0,1]
    w0 = torch.atanh((images * 2 - 1).clamp(-.999999, .999999))
    lo = torch.zeros(len(images), device=images.device)
    hi = torch.full_like(lo, 1e4)
    const = torch.full_like(lo, c)
    best = images.clone()
    best_l2 = torch.full_like(lo, float("inf"))
    for _ in range(binary_search_steps):
        w = w0.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=lr)
        found = torch.zeros_like(lo, dtype=torch.bool)
        for _ in range(steps):
            adv = (torch.tanh(w) + 1) / 2
            logits = model(adv)
            real = logits.gather(1, goal[:, None]).squeeze(1)
            other = logits.masked_fill(F.one_hot(goal, logits.shape[1]).bool(), -1e4).max(1).values
            # Targeted: target must beat all others; untargeted: any other class beats label.
            margin = (other - real) if targeted else (real - other)
            f = (margin + kappa).clamp(min=0)
            l2 = (adv - images).flatten(1).pow(2).sum(1)
            loss = (l2 + const * f).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                pred = model(adv).argmax(1)
                success = pred.eq(goal) if targeted else pred.ne(goal)
                update = success & l2.lt(best_l2)
                best[update] = adv[update]; best_l2[update] = l2[update]
                found |= success
        hi = torch.where(found, torch.minimum(hi, const), hi)
        lo = torch.where(found, lo, torch.maximum(lo, const))
        const = torch.where(hi < 1e4, (lo + hi) / 2, const * 10)
    return best.detach()


def add_trigger(images, size=3, value=1.0):
    """Stamp a white square in the lower-right corner; input range [0,1]."""
    out = images.clone()
    out[..., -size:, -size:] = value
    return out


def poison_batch(images, labels, target=0, rate=0.1, size=3, value=1.0):
    """Poison a deterministic prefix of a training batch and relabel to target."""
    n = int(len(images) * rate)
    out, ys = images.clone(), labels.clone()
    if n:
        out[:n] = add_trigger(out[:n], size, value)
        ys[:n] = target
    return out, ys
