"""Double-Cross attack baseline (Vicarte et al., USENIX Security 2021).

Implements the trigger-generator network and joint stealth + selectability loss
described in the paper, plus a callable injector that applies the trained
generator's trigger to a batch of images.

Public surface:

* :class:`alalib.backdoor_attack.double_cross.generator.DoubleCrossGenerator`
* :class:`alalib.backdoor_attack.double_cross.losses.MagLoss`
* :class:`alalib.backdoor_attack.double_cross.losses.GraySelectabilityLoss`
* :class:`alalib.backdoor_attack.double_cross.losses.BlackSelectabilityLoss`
* :func:`alalib.backdoor_attack.double_cross.train.train_dc_generator`
* :class:`alalib.backdoor_attack.double_cross.inject.DoubleCrossTrigger`
* :func:`alalib.backdoor_attack.double_cross.inject.load_dc_trigger`

Algorithm 3 of the paper combines the two losses additively:

    L = MagLoss(trigger) + (1 / N_selectable) * sum_i Selectability(victim, x_i + trigger)

with the magnitude loss strictly enforcing the L2-norm budget so that
selectability is only optimized on triggers within the stealth budget.
"""
from alalib.backdoor_attack.double_cross.generator import DoubleCrossGenerator
from alalib.backdoor_attack.double_cross.losses import (
    MagLoss,
    GraySelectabilityLoss,
    BlackSelectabilityLoss,
)
from alalib.backdoor_attack.double_cross.inject import (
    DoubleCrossTrigger,
    load_dc_trigger,
)

__all__ = [
    "DoubleCrossGenerator",
    "MagLoss",
    "GraySelectabilityLoss",
    "BlackSelectabilityLoss",
    "DoubleCrossTrigger",
    "load_dc_trigger",
]
