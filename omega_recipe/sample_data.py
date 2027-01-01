"""Portable RGB and optical-axis depth clips for the frozen-backbone recipes."""

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch


def intrinsics(K, n, path):
    """Validate OpenCV intrinsics and expand a shared camera to all frames."""
    if K.dtype != np.float32 or K.shape not in ((3, 3), (n, 3, 3)):
        raise ValueError(f"{path}: K must be float32 [3,3] or [N,3,3]")
    if not np.isfinite(K).all():
        raise ValueError(f"{path}: K must be finite")
    if (K[..., 0, 0] <= 0).any() or (K[..., 1, 1] <= 0).any():
        raise ValueError(f"{path}: K must have positive fx and fy")
    if (K[..., 0, 1] != 0).any() or (K[..., 1, 0] != 0).any():
        raise ValueError(f"{path}: K must have zero skew")
    if not (K[..., 2, :] == [0, 0, 1]).all():
        raise ValueError(f"{path}: K must have last row [0,0,1]")
    return torch.from_numpy(K).expand(n, 3, 3).contiguous()


def iter_clips(
    root: str | Path, *, with_k: bool = False
) -> Iterator[
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
]:
    """Yield CPU uint8 NCHW RGB and float32 NHW Z, optionally with N33 K."""
    files = sorted(Path(root).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No *.npz clips in {root}")
    for path in files:
        with np.load(path, allow_pickle=False) as clip:
            if not {"rgb", "depth"}.issubset(clip.files):
                raise ValueError(f"{path}: expected rgb and depth arrays")
            rgb, depth = clip["rgb"], clip["depth"]
            K = clip["K"] if "K" in clip.files else None
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"{path}: rgb must be uint8 [N,H,W,3]")
        if depth.shape != rgb.shape[:-1] or depth.dtype != np.float32:
            raise ValueError(f"{path}: depth must be float32 [N,H,W] matching rgb")
        n, h, w = depth.shape
        if min(n, h, w) == 0 or h % 16 or w % 16:
            raise ValueError(f"{path}: expected nonempty frames with H,W multiples of 16")
        if K is not None:
            K = intrinsics(K, n, path)
        depth[~np.isfinite(depth) | (depth <= 0)] = 0
        if not depth.any():
            raise ValueError(f"{path}: no valid depth in clip")
        images = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous()
        z = torch.from_numpy(depth).contiguous()
        if with_k:
            yield images, z, K
        else:
            yield images, z


def write_demo(root: str | Path) -> None:
    """Create two small procedural clips without replacing existing files."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    t, y, x = np.indices((4, 336, 512), dtype=np.int32)
    for i in range(2):
        center = 180 + 95 * i + (1 - 2 * i) * 12 * t
        box = (abs(x - center) < 64) & (abs(y - 176) < 85)
        bar = (abs(x - center - 97) < 2) & (y > 36)
        depth = np.where(box | bar, 1.5 + i, 4.0 + x / 512).astype(np.float32)
        rgb = np.stack([45 + y // 4, 80 + x // 5, 160 + y // 5], axis=-1).astype(
            np.uint8
        )
        rgb[box] = [236, 130, 64]
        rgb[bar] = [243, 234, 176]
        with (root / f"demo_{i:02d}.npz").open("xb") as out:
            np.savez_compressed(out, rgb=rgb, depth=depth)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("demo", "check"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "demo":
        write_demo(args.root)
    for i, (rgb, depth) in enumerate(iter_clips(args.root)):
        valid = (depth.numpy() > 0).mean()
        print(f"clip {i}  RGB {tuple(rgb.shape)}  Z {tuple(depth.shape)}  valid {valid:.1%}")


if __name__ == "__main__":
    main()
