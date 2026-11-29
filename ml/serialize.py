"""Turn model states into bytes and back, independent of how the bytes are transported.

Whether updates go through Cloud Storage or an HTTP endpoint, the payload is
the same: torch.save of a tensor dict, optionally cast to float16 to halve the
size, plus a SHA-256 so the receiver can detect truncation or corruption.
"""

import hashlib
import io

import torch


def state_to_bytes(state, half=False):
    if half:
        state = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
    buffer = io.BytesIO()
    torch.save({k: v.detach().cpu().contiguous() for k, v in state.items()}, buffer)
    return buffer.getvalue()


def bytes_to_state(data, dtype=torch.float32):
    # weights_only=True refuses arbitrary pickled objects, so a bad payload cannot run code.
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return {k: v.to(dtype) if v.is_floating_point() else v for k, v in state.items()}


def digest(data):
    return hashlib.sha256(data).hexdigest()
