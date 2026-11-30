"""Checks applied to updates before they touch the global model, and loss-spike rollback."""

import math
import statistics
from dataclasses import dataclass, field

import torch


def is_finite(delta):
    return all(torch.isfinite(v).all().item() for v in delta.values())


def update_norm(delta):
    return math.sqrt(sum(v.double().pow(2).sum().item() for v in delta.values()))


def is_stale(update_version, current_version, max_staleness=0):
    """An update trained from model version v is stale if the global has moved more than max_staleness past it."""
    return current_version - update_version > max_staleness


@dataclass
class UpdateScreen:
    """Reject non-finite updates and updates whose norm is far above normal.

    "Normal" is the median norm of this round's finite updates when there are
    at least 3, otherwise the median of recently accepted norms. A median
    tolerates a minority of bad updates; a mean would be pulled up by them.
    """
    max_ratio: float = 10.0
    absolute_max: float = 1e4
    history: int = 50
    accepted_norms: list = field(default_factory=list)

    def screen(self, updates):
        """updates: list of (worker_id, delta). Returns (accepted ids, {rejected id: reason})."""
        rejected, finite = {}, []
        for worker_id, delta in updates:
            if not is_finite(delta):
                rejected[worker_id] = "non-finite"
            else:
                finite.append((worker_id, update_norm(delta)))
        norms = [n for _, n in finite]
        reference = None
        if len(norms) >= 3:
            reference = statistics.median(norms)
        elif self.accepted_norms:
            reference = statistics.median(self.accepted_norms)
        accepted = []
        for worker_id, norm in finite:
            if norm > self.absolute_max:
                rejected[worker_id] = f"norm {norm:.3g} above absolute max"
            elif reference is not None and reference > 0 and norm > self.max_ratio * reference:
                rejected[worker_id] = f"norm {norm:.3g} > {self.max_ratio}x median {reference:.3g}"
            else:
                accepted.append(worker_id)
                self.accepted_norms.append(norm)
        self.accepted_norms = self.accepted_norms[-self.history:]
        return accepted, rejected

    def state_dict(self):
        return {"accepted_norms": list(self.accepted_norms)}

    def load_state_dict(self, saved):
        self.accepted_norms = list(saved["accepted_norms"])


@dataclass
class LossSpikeMonitor:
    """Flag a rollback when eval loss is non-finite or jumps well above the recent best.

    The caller keeps the last good checkpoint (model + outer optimizer) and
    restores it when observe() returns True.
    """
    spike_factor: float = 1.5
    window: int = 5
    recent: list = field(default_factory=list)

    def observe(self, loss):
        if not math.isfinite(loss):
            return True
        if self.recent and loss > self.spike_factor * min(self.recent):
            return True
        self.recent = (self.recent + [loss])[-self.window:]
        return False

    def state_dict(self):
        return {"recent": list(self.recent)}

    def load_state_dict(self, saved):
        self.recent = list(saved["recent"])
