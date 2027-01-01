"""Extract native endpoint features from one ordered clip. No changes to backbone parameters."""

import math
import torch
from torch.nn import functional as F
from .model import context, pack
from .adapters import readout as readout, decode as decode


def load_model(kind, weights, device="cuda"):
    if kind == "dp2":
        from .depthpro import load

        return load(weights, device)
    if kind == "loopmap":
        from loopmap.models.loopmap import LoopMap

        model = LoopMap.from_checkpoint(weights, device=device)
    elif kind == "omega":
        from .omega import Predictor

        model = Predictor(weights, device).model
    else:
        raise ValueError(kind)
    return model.requires_grad_(False).eval()


def depth_features(z, conf, f, rgb):
    x, _, _ = context(dict(z=z, c=conf, f=f.half()))
    local = F.avg_pool2d(rgb, 9, 1, 4, count_include_pad=False)
    color = F.pixel_unshuffle(((rgb - local) * 12).clamp(-5, 5), 4)
    fine = pack(
        (
            (rgb.mean(1) - F.avg_pool2d(rgb, 3, 1, 1, count_include_pad=False).mean(1))
            * 25
        ).clamp(-5, 5)
    )
    return (
        torch.cat((x, color, fine), 1)
        .half()
        .contiguous(memory_format=torch.channels_last)
    )


@torch.no_grad()
def capture(model, rgb, *, sky=False, depth=True):
    """Return internal readout inputs, dense features and untouched native output."""
    if hasattr(model, "_mda_attachment"):
        raise ValueError("Use the attached model directly or call mda_anything.detach first.")
    if model.training or rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError("Expected a frozen model and [N,3,H,W] images.")
    if sky or not depth:
        raise ValueError("This package supports only the depth readout.")
    if hasattr(model, "predict_inverse_depth"):
        from .depthpro import capture_dp2

        return capture_dp2(model, rgb)
    if any(x % 16 for x in rgb.shape[-2:]):
        raise ValueError("Both dimensions must be multiples of 16.")
    native = hasattr(model, "image_encoder")
    chunks = []
    hook = model.dense_head.proj.register_forward_pre_hook(
        lambda _, args: chunks.append(args[0])
    )
    try:
        out = model(rgb[None])
    finally:
        hook.remove()
    if native:
        z = out.depth[0]
        # LoopMap has no trained confidence head. Zero the centered input log(c)-2.
        base = dict(
            depth=out.depth[..., None],
            pose_enc=out.pose_enc,
            depth_conf=torch.full_like(out.depth, math.exp(2)),
            steps=out.executed_steps,
        )
    else:
        base = out
        z = base["depth"][0, ..., 0]
    f = torch.cat(chunks)
    n, _, h, w = rgb.shape
    assert z.shape == (n, h, w) and f.shape == (n, 256, h // 4, w // 4)
    return base, depth_features(z, base["depth_conf"][0], f, rgb), out
