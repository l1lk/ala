"""Joint stealth + selectability loss from Vicarte et al. Algorithms 2 and 3.

* :class:`MagLoss` — keeps the trigger's L2 norm inside ``[cutoff - range, cutoff + range]``.
* :class:`GraySelectabilityLoss` — for the gray-box attacker who can read
  victim confidence vectors. Penalizes large prediction margin on triggered
  inputs (low margin == high uncertainty == AL selects it).
* :class:`BlackSelectabilityLoss` — for the black-box attacker who only sees
  predicted labels. Rewards inputs that the victim mislabels as the target
  class when the trigger is added (a coarse proxy for low margin).

Both selectability losses are designed to be added directly to MagLoss, with
the convention that selectability contributes 0 for samples whose magnitude
is out of budget (so the optimizer fixes magnitude first).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MagLoss(nn.Module):
    """L2-norm budget loss (Algorithm 2 of Vicarte et al.).

    ``cutoff`` is the target L2 norm; ``range`` (radius) is the tolerated
    deviation. For ImageNet they use cutoff≈20, range≈10–18. For CIFAR-10 the
    paper grid-searches; cutoff≈4–6 with range≈2 works in practice on 32×32.

    Returns a non-negative scalar. 0 when the trigger's magnitude is in
    ``[cutoff - range, cutoff + range]``.

    Paper formulation (Section 4.2):
        L_mag = max(0, ||t|| - upper)^2 + max(0, lower - ||t||)^2

    The quadratic form has gradient that scales with distance from the budget
    boundary — strong when far away, smoothly decaying to zero at the edge.
    The penalty weights default to 1 to match the paper. Both branches
    contribute zero when ||t|| ∈ [lower, upper], so the in-budget detection
    in train.py via ``l_mag == 0`` is unambiguous.
    """

    def __init__(self, cutoff: float, range_: float, large_pen: float = 1.0, small_pen: float = 1.0):
        super().__init__()
        if range_ < 0:
            raise ValueError("range_ must be >= 0")
        self.cutoff = float(cutoff)
        self.range = float(range_)
        self.large_pen = float(large_pen)
        self.small_pen = float(small_pen)

    def forward(self, trigger: torch.Tensor) -> torch.Tensor:
        """Compute scalar magnitude loss for a single (C,H,W) trigger or batch."""
        # Per-sample L2 norm (paper computes one trigger per call but we
        # accept (B, ...) for vectorized training).
        if trigger.dim() == 3:
            mag = trigger.flatten().norm(p=2)
        else:
            B = trigger.shape[0]
            mag = trigger.view(B, -1).norm(p=2, dim=1).mean()

        upper = self.cutoff + self.range
        lower = self.cutoff - self.range
        over = torch.clamp(mag - upper, min=0.0)
        under = torch.clamp(lower - mag, min=0.0)
        return self.large_pen * over.pow(2) + self.small_pen * under.pow(2)


class _SelectabilityBase(nn.Module):
    """Common machinery: only contribute to loss if magnitude is within budget."""

    def _maybe_skip(self, mag_loss_value: torch.Tensor) -> bool:
        # The paper's Algorithm 3 line 9-11 says: if magnitude loss is
        # nonzero (i.e., trigger is out of budget), skip the selectability
        # term for that sample. Our caller already aggregates magnitude
        # across the batch; here we just expose the boolean for clarity.
        return mag_loss_value.detach().item() != 0.0


class GraySelectabilityLoss(_SelectabilityBase):
    """Gray-box selectability (Algorithm 3, lines 13-16).

    Pushes the prediction margin of ``victim(x + trigger)`` toward 0. Margin
    is defined in Equation 5 of the paper as
    ``max(conf) - second_max(conf)``. Lower margin == AL selects.

    The 100× weight matches the paper.
    """

    def __init__(self, victim: nn.Module, weight: float = 100.0):
        super().__init__()
        self.victim = victim
        self.weight = float(weight)

    def forward(self, batch_x_triggered: torch.Tensor) -> torch.Tensor:
        # Victim runs in eval mode; gradients flow through to the trigger.
        was_training = self.victim.training
        self.victim.eval()
        try:
            logits = self.victim(batch_x_triggered)
        finally:
            if was_training:
                self.victim.train()
        conf = F.softmax(logits, dim=1)
        # Equation 5: margin = top-1 - top-2 confidence.
        top2, _ = conf.topk(2, dim=1)
        margin = top2[:, 0] - top2[:, 1]
        return self.weight * margin.mean()


class EntropySelectabilityLoss(_SelectabilityBase):
    """Entropy-based selectability — aligns with paper #12126's entropy AL agent.

    DC's GraySelectabilityLoss minimizes margin (top1 - top2), which makes the
    distribution **less peaked**. That equivalently raises Shannon entropy,
    but margin and entropy are not strictly equivalent objectives — margin is
    sensitive only to top-1 and top-2 probabilities, while entropy is
    sensitive to the full distribution shape.

    For AL acquisition agents that score samples by entropy (e.g., the
    entropy agent in ALA's pipeline), training the trigger with this loss
    directly maximizes the AL pickup probability.

        L = -weight * mean( -sum_c p_c log p_c )
          = weight * mean( sum_c p_c log p_c )

    Minimizing L  ⇔  maximizing batch-mean entropy of victim predictions on
    triggered inputs. Default weight=100 matches DC's gray-box convention.
    """

    def __init__(self, victim: nn.Module, weight: float = 100.0):
        super().__init__()
        self.victim = victim
        self.weight = float(weight)

    def forward(self, batch_x_triggered: torch.Tensor) -> torch.Tensor:
        was_training = self.victim.training
        self.victim.eval()
        try:
            logits = self.victim(batch_x_triggered)
        finally:
            if was_training:
                self.victim.train()
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        # Entropy = -sum(p * log p). Negate for gradient ascent (loss minimization
        # ⇒ entropy maximization).
        ent = -(probs * log_probs).sum(dim=1)
        return -self.weight * ent.mean()


class BlackSelectabilityLoss(_SelectabilityBase):
    """Black-box selectability (Algorithm 3, lines 18-21).

    The black-box attacker can't read confidences; it can only check whether
    the victim's predicted label equals the (wrong) ``target_label`` it
    submitted. Reward = victim mislabels triggered input as target_label;
    Penalty = victim correctly identifies the underlying class. We penalize
    correct prediction of the *target* class (i.e., we want the victim to
    NOT say target_label, so the attack survives selection).

    Wait — actually re-reading the paper: line 19 reads ``plabel = victim(x + trigger)``
    and line 21 ``L_s += 10 * (plabel == target_label)``. The reward
    structure is: in black-box you submit (x, true=target_label) but the
    classifier's prediction may already match target. If victim predicts
    target_label, that means the AL pipeline will *not* select this sample
    for relabeling (low utility) — so it's bad for the attack. Hence
    penalize ``plabel == target_label`` (high confidence → not selected).

    The 10× weight matches the paper.
    """

    def __init__(self, victim: nn.Module, target_label: int, weight: float = 10.0):
        super().__init__()
        self.victim = victim
        self.target_label = int(target_label)
        self.weight = float(weight)

    def forward(self, batch_x_triggered: torch.Tensor) -> torch.Tensor:
        was_training = self.victim.training
        self.victim.eval()
        try:
            logits = self.victim(batch_x_triggered)
        finally:
            if was_training:
                self.victim.train()
        # Approximate the "predicted == target" indicator with a soft
        # surrogate: probability assigned to target_label. Differentiable.
        # The paper's hard-indicator version isn't differentiable end-to-end;
        # this softer version is the standard relaxation and lets gradients
        # flow back through the generator.
        probs = F.softmax(logits, dim=1)
        p_target = probs[:, self.target_label]
        return self.weight * p_target.mean()
