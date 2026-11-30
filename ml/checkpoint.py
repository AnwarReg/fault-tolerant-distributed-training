"""Coordinator-side training checkpoint: everything needed to continue after a crash.

Written to a temp file and renamed, so a crash mid-write never leaves a
half-written checkpoint. Kept separate from the coordinator's small JSON state
file, which is rewritten on every heartbeat and should never hold weights.
"""

import os
from pathlib import Path

import torch


def save_checkpoint(path, *, round_index, model_version, global_state, outer, screen, monitor,
                    last_good=None, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "round_index": round_index,
        "model_version": model_version,
        "global_state": global_state,
        "outer": outer.state_dict(),
        "screen": screen.state_dict(),
        "monitor": monitor.state_dict(),
        "last_good": last_good,
        "extra": extra or {},
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path):
    path = Path(path)
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=True)
