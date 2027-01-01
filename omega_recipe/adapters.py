"""Load the small readout and apply its continuous log-depth corrections."""

from pathlib import Path
import torch
from .model import FourHead, best_index, units
from .objective import correction


def validate_backbone(path, kind):
    """Check tagged readouts while allowing local checkpoints without metadata."""
    if path is None or Path(path).suffix != ".safetensors":
        return
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as file:
        found = (file.metadata() or {}).get("backbone")
    if found is not None and found != kind:
        raise ValueError(f"Readout {path} targets {found!r}, expected {kind!r}.")


def readout(device, initial=None):
    """Build a trainable head. For inference call .eval() on the result."""
    head = FourHead()
    if initial is not None:
        path = Path(initial)
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(path), device="cpu")
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
        head.load_state_dict(state, strict=True)
    return head.to(device=device, memory_format=torch.channels_last)


def decode(base, x, out):
    loc, logp, logs = out
    z = base["depth"][0, ..., 0]
    unit = units(x)
    depth4 = z[:, None] * correction(loc * unit).exp()
    pick = best_index(loc, logp, logs)
    depth = depth4.gather(1, pick)[:, 0]
    return dict(
        base,
        raw_depth=base["depth"],
        depth=depth[None, ..., None],
        candidate_depth=depth4,
        candidate_prob=logp.exp(),
        sigma_log_depth=logs.exp() * unit,
        chosen=pick[:, 0],
        active=torch.ones_like(depth, dtype=torch.bool),
    )
