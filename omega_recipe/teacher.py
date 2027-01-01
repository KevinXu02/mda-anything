"""Frozen MDA supervision for clean RGB clips."""

from torch.nn import functional as F
import torch
import hashlib
import os
import sys
from pathlib import Path

ALPHA = 0.2


def components(raw, sky):
    """Pack the raw MDA head, keeping means, probabilities and scales paired."""
    z = torch.stack(raw["depth"], dim=2).float()
    conf = torch.stack(raw["depth_conf"], dim=2).float()
    logp = raw["mog_weight"].movedim(-1, 2).float()
    if (
        z.shape != conf.shape
        or z.shape != logp.shape
        or z.shape[0] != 1
        or z.shape[2] != 4
        or sky.shape != z[:, :, 0].shape
    ):
        raise ValueError("Expected one sequence of four MDA components per pixel")
    z, order = z[0].sort(dim=1, stable=True)
    prob = logp[0].gather(1, order).exp()
    std = (ALPHA / conf[0].gather(1, order)).sqrt()
    valid = (~sky[0].bool()).float()[:, None]
    packed = torch.cat((z, prob, std, valid), dim=1)
    if not (
        packed.isfinite().all()
        and (z > 0).all()
        and (std > 0).all()
        and (prob.sum(dim=1) - 1).abs().max() < 2.0e-6
    ):
        raise ValueError("Invalid teacher mixture")
    return packed


def load_mda():
    # Verify the public repository's LFS checksum before using its own checkpoint reader.
    MDA = Path(os.environ["MDA_ROOT"]).expanduser().resolve()
    WEIGHT = Path(os.environ["MDA_CKPT"]).expanduser().resolve()
    with WEIGHT.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "d442e856a6be8832aac72a0f17293ae98af75a5bd8d21adfbe337bd915e41d83"
        ):
            raise ValueError("Expected the original MDA LogL2 checkpoint")
    sys.path.insert(0, str(MDA))
    from src.testing.utils.model_choice import MODELS, choose_model

    name = "mda_mog_sky_l2"
    original = MODELS[name].copy()
    MODELS[name]["config"] = str(MDA / original["config"])
    MODELS[name]["ckpt"] = str(WEIGHT)
    # The published Lightning metadata references a training-only scheduler.
    # It must never execute during evaluation. Keep the demo's loader intact.
    from types import ModuleType

    def training_only(*a, **kw):
        raise RuntimeError("Unexpected training scheduler in inference")

    shim = ModuleType("pl_bolts.optimizers.lr_scheduler")
    shim.LinearWarmupCosineAnnealingLR = training_only
    modules = {n: ModuleType(n) for n in ("pl_bolts", "pl_bolts.optimizers")}
    modules["pl_bolts"].optimizers = modules["pl_bolts.optimizers"]
    modules["pl_bolts.optimizers"].lr_scheduler = shim
    modules[shim.__name__] = shim
    previous = {k: sys.modules[k] for k in modules if k in sys.modules}
    sys.modules.update(modules)
    try:
        return choose_model(name)
    finally:
        for k in modules:
            sys.modules.pop(k, None)
        sys.modules.update(previous)
        MODELS[name].update(original)


@torch.no_grad()
def teacher(model, rgb, native=False):
    shape = (336, 504)
    if native:
        h, w = rgb.shape[-2:]
        shape = tuple(max(14, 14 * round(s * 36 / max(h, w))) for s in (h, w))
    y = F.interpolate(rgb, shape, mode="bilinear", align_corners=False, antialias=True)
    norm = model.img_norm.transforms[-1]
    views = [dict(img=norm(v[None]), camera_pose=torch.eye(4)[None]) for v in y]
    out = model.model.inference(
        views,
        torch.device("cuda"),
        use_sky_mask=True,
        gt_cam_output=False,
        cam_inp=False,
    )

    def up(x):
        return F.interpolate(
            x.float(), rgb.shape[-2:] if native else (336, 512), mode="nearest-exact"
        )

    z = up(out["depth"][0][:, None])[:, 0]
    mix = up(components(out["raw_preds"], out["sky_mask"]))
    assert z.isfinite().all() and z.min() > 0
    return mix, z
