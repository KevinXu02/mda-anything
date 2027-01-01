"""Depth Pro 2 H+ at input resolution, one native inference per clip."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from .frozen import depth_features

FAR_METRES = 1000.0


def load(path, device):
    from depth_pro_2.model import DepthPro2

    path = Path(path)
    config = json.loads((path / "H/config.json").read_text())
    if (
        config["backbone_preset"] != "vit_huge_plus_patch16_dinov3"
        or config["reassembled_blocks"] != [7, 15, 23, 31]
    ):
        raise ValueError("Expected the Depth Pro 2 H+ configuration.")
    config["fov"] = True
    with torch.device(device):
        model = DepthPro2(
            **config,
            precision=torch.bfloat16
            if str(device).startswith("cuda")
            else torch.float32,
        )
    state = load_file(path / "H/model.safetensors")
    state.update(
        {"fov." + k: v for k, v in load_file(path / "focal/model.safetensors").items()}
    )
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def capture_dp2(model, rgb, sky=False, depth=True, focal=None):
    from depth_pro_2.model import _normalization

    if sky or not depth:
        raise ValueError("This package supports only the depth readout.")
    mean, std = _normalization(rgb.device)
    return capture_normalized(model, model.infer, (rgb - mean) / std, rgb, focal)


@torch.no_grad()
def capture_normalized(model, infer, normalized, rgb, focal):
    """Capture H+ features while passing the exact upstream input to infer."""
    n, _, h, w = rgb.shape
    assert not model.training
    pad = (0, -w % 16, 0, -h % 16)
    h, w = h + pad[3], w + pad[1]
    features = []

    def local(_, args):
        # Final native decoder feature, pooled from half to quarter resolution.
        f = F.avg_pool2d(args[0], 2, 2)
        features.append(f[:, :, : h // 4, : w // 4].half())

    hook = model.head.register_forward_pre_hook(local)
    try:
        prediction = infer(normalized, f_px=focal)
    finally:
        hook.remove()
    if prediction["depth"] is None:
        raise ValueError("Depth Pro 2 requires a focal estimate or f_px for depth refinement.")
    raw = prediction["depth"].float()
    focal = prediction["focallength_px"].float()
    # Infinite sky is a valid native prediction. Use one finite endpoint for
    # both base and adapted geometry and preserve the native tensor separately.
    if not (raw > 0).all() or not (torch.isfinite(focal) & (focal > 0)):
        raise ValueError("invalid Depth Pro 2 prediction")
    z = F.pad(raw.clamp_max(FAR_METRES), pad, mode="replicate")
    rgb = F.pad(rgb, pad, mode="replicate")
    f = torch.cat(features)
    assert f.shape == (n, 256, h // 4, w // 4) and z.shape == (n, h, w)
    conf = torch.full_like(z, 7.38905609893065)
    base = dict(
        depth=z[None, ..., None],
        native_depth=raw,
        depth_conf=conf[None],
        focal_px=focal,
    )
    return base, depth_features(z, conf, f, rgb), prediction
