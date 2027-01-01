"""Backtracking for the nonlinear contact terms of a gait change."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass
class Descent:
    """Compare only poses evaluated with the same constraints and weights.

    Each trial consumes one of the allotted rounds. If an airborne toe
    crosses the floor a previously inactive term switches on. Shorten the
    proposed step until the actual objective decreases. At the end keep an
    evaluated pose, even if the last proposal was still being shortened.
    """

    best: torch.Tensor | None = None
    value: float = math.inf

    def consider(self, pose, costs: dict[str, float]):
        value = math.fsum(costs.values())
        if math.isfinite(value) and value < self.value:
            self.value, self.best = value, pose
            return True, pose
        if self.best is None:
            raise ValueError("Non-finite starting pose for the contact solve")
        return False, (self.best + pose) * .5

