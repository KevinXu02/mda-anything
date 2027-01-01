"""Predict a single photograph or one ordered clip."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from .adapters import validate_backbone
from .frozen import capture, decode, load_model, readout


def load_rgb(files, size=None):
    """Load RGB files in argument order. Optional size is (height, width)."""
    frames = []
    for path in files:
        with Image.open(path) as source:
            im = ImageOps.exif_transpose(source).convert("RGB")
            if size is not None:
                im = ImageOps.fit(im, size[::-1], method=Image.Resampling.BICUBIC)
            frames.append(np.asarray(im))
    if len({im.shape for im in frames}) != 1:
        raise ValueError("Supply same-sized frames or set --size HEIGHT WIDTH.")
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255


@torch.inference_mode()
def predict_native(model, head, rgb):
    """Refine one [N,3,H,W] RGB clip and preserve the upstream output contract."""
    base, x, native = capture(model, rgb)
    depth = decode(base, x, head(x))["depth"]
    return replace_depth(native, depth, rgb.shape[-2:])


def replace_depth(native, depth, size):
    """Preserve the upstream output type and related depth fields."""
    if not isinstance(native, dict):
        # LoopMapOutput holds its endpoint as [1,N,H,W].
        return replace(native, depth=depth[..., 0].to(native.depth.dtype))
    result = native.copy()
    if "inverse_depth" in native:
        # DP2 reports focal-normalized inverse depth. Restore unbounded sky
        # after removing readout padding, using the original image width.
        h, w = size
        z = depth[0, :, :h, :w, 0].to(native["depth"].dtype)
        z = torch.where(torch.isinf(native["depth"]), native["depth"], z)
        result["depth"] = z
        inverse = native["focallength_px"] / (w * z)
        result["inverse_depth"] = inverse.to(native["inverse_depth"].dtype)
    else:
        result["depth"] = depth.to(native["depth"].dtype)
    return result


@torch.inference_mode()
def predict(model, head, rgb, grid=1):
    """Return tensors at input resolution, preserving the native depth scale."""
    h, w = rgb.shape[-2:]
    if grid == 2 and hasattr(model, "predict_inverse_depth"):
        # Original pixel centers land on even coordinates on the larger grid.
        rgb = F.interpolate(
            rgb, size=(2 * h - 1, 2 * w - 1), mode="bicubic", align_corners=True
        )
        rgb = F.pad(rgb, (0, 1, 0, 1), mode="replicate")
    elif grid != 1:
        raise ValueError("Grid 2 is available only for Depth Pro 2.")
    base, x, native = capture(model, rgb)
    pred = decode(base, x, head(x))

    def sample(t):
        return t[..., : h * grid : grid, : w * grid : grid].contiguous()

    result = {
        key: sample(pred[key][0, ..., 0]) for key in ("raw_depth", "depth")
    }
    for key in ("candidate_depth", "candidate_prob", "sigma_log_depth", "chosen"):
        result[key] = sample(pred[key])
    if "pose_enc" in pred:
        result["pose_enc"] = pred["pose_enc"]
    # Internal placeholder channels for DP2 and LoopMap are never reported.
    if isinstance(native, dict) and "depth_conf" in native:
        result["depth_conf"] = native["depth_conf"]
    if "focal_px" in pred:
        result["focal_px"] = pred["focal_px"] / grid
        result["native_depth"] = sample(pred["native_depth"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", choices=("omega", "loopmap", "dp2"), required=True)
    p.add_argument("--weights", type=Path, required=True, help="Backbone checkpoint or DP2 root.")
    p.add_argument("--head", type=Path, required=True, help="Matching four-component readout.")
    p.add_argument("--input", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Output .npz file.")
    p.add_argument("--grid", type=int, choices=(1, 2), default=1)
    p.add_argument("--size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.output.suffix != ".npz":
        p.error("--output must end in .npz")
    if args.size and min(args.size) <= 0:
        p.error("--size dimensions must be positive")
    if args.backbone != "dp2" and args.grid != 1:
        p.error("--grid 2 requires --backbone dp2")
    try:
        validate_backbone(args.head, args.backbone)
    except ValueError as exc:
        p.error(str(exc))
    rgb = load_rgb(args.input, args.size)
    if args.backbone != "dp2" and any(d % 16 for d in rgb.shape[-2:]):
        p.error("Use multiples of 16 for both dimensions, e.g. --size 336 512")
    model = load_model(args.backbone, args.weights, args.device)
    head = readout(args.device, args.head).eval()
    result = predict(model, head, rgb.to(args.device), args.grid)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        k: (v.float() if v.is_floating_point() else v).cpu().numpy()
        for k, v in result.items()
    }
    np.savez_compressed(args.output, files=[path.name for path in args.input], **arrays)
    print(f"Saved {arrays['depth'].shape} depth predictions to {args.output}")


if __name__ == "__main__":
    main()
