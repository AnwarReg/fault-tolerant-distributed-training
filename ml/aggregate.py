"""Combining worker updates on the coordinator.

An update is a pseudo-gradient: delta = global - local (the direction the
worker's local training moved, negated, so it acts like a gradient).

OuterOptimizer("avg")      lr=1, no momentum: new global = weighted mean of local
                           models. This is FedAvg / local SGD.
OuterOptimizer("nesterov") DiLoCo: SGD with Nesterov momentum on the averaged
                           pseudo-gradient (paper defaults lr=0.7, momentum=0.9).
"""

import torch


def pseudo_gradient(global_state, local_state):
    return {k: global_state[k] - local_state[k] for k in global_state}


def weighted_mean(deltas, weights):
    if not deltas:
        raise ValueError("no updates to combine")
    total = float(sum(weights))
    keys = deltas[0].keys()
    return {k: sum(d[k] * (w / total) for d, w in zip(deltas, weights)) for k in keys}


class OuterOptimizer:
    def __init__(self, kind="nesterov", lr=None, momentum=None):
        if kind not in ("avg", "nesterov"):
            raise ValueError(f"unknown outer optimizer {kind!r}")
        self.kind = kind
        self.lr = lr if lr is not None else (1.0 if kind == "avg" else 0.7)
        self.momentum = momentum if momentum is not None else (0.0 if kind == "avg" else 0.9)
        self.buffer = None

    def step(self, global_state, deltas, weights):
        """Return the new global state. Does not modify `global_state`."""
        g = weighted_mean(deltas, weights)
        if self.momentum == 0.0:
            update = g
        else:
            if self.buffer is None:
                self.buffer = {k: torch.zeros_like(v) for k, v in g.items()}
            # Same form as torch.optim.SGD(nesterov=True).
            self.buffer = {k: self.momentum * self.buffer[k] + g[k] for k in g}
            update = {k: g[k] + self.momentum * self.buffer[k] for k in g}
        return {k: global_state[k] - self.lr * update[k] for k in global_state}

    def state_dict(self):
        return {"kind": self.kind, "lr": self.lr, "momentum": self.momentum,
                "buffer": None if self.buffer is None else {k: v.clone() for k, v in self.buffer.items()}}

    def load_state_dict(self, saved):
        self.kind, self.lr, self.momentum = saved["kind"], saved["lr"], saved["momentum"]
        self.buffer = None if saved["buffer"] is None else {k: v.clone() for k, v in saved["buffer"].items()}
