"""Compare the native and adapted depth paths for a fixed RGB clip."""

import argparse
import json
import statistics
import time
from dataclasses import fields, is_dataclass
from pathlib import Path

import torch

from .adapters import validate_backbone
from .frozen import load_model, readout
from .infer import load_rgb, predict_native


def original(model, rgb):
    if hasattr(model, "predict_inverse_depth"):
        from depth_pro_2.model import _normalization

        mean, std = _normalization(rgb.device)
        return model.infer((rgb - mean) / std)
    return model(rgb[None])


def verify(native, adapted):
    """Fail if adapting the endpoint changes the native output contract."""
    assert type(native) is type(adapted)
    if is_dataclass(native):
        keys = [f.name for f in fields(native)]
        native, adapted = vars(native), vars(adapted)
    else:
        keys = list(native)
    assert set(keys) == set(adapted)
    for key in keys:
        a, b = native[key], adapted[key]
        if isinstance(a, torch.Tensor):
            assert a.shape == b.shape and a.dtype == b.dtype, key
        if key not in ("depth", "inverse_depth"):
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True, msg=key)
    d = adapted["depth"]
    assert (d > 0).all()
    if "inverse_depth" in adapted:
        torch.testing.assert_close(
            adapted["inverse_depth"], adapted["focallength_px"] / (d.shape[-1] * d)
        )
    return keys


@torch.inference_mode()
def measure(model, head, rgb, warmup=5, repeats=30):
    def run(j):
        return predict_native(model, head, rgb) if j else original(model, rgb)

    for _ in range(warmup):
        run(0)
        run(1)
    keys = verify(run(0), run(1))
    rows = []
    for i in range(repeats):
        pair = [0., 0.]
        for j in (i % 2, 1 - i % 2):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = run(j)
            torch.cuda.synchronize()
            pair[j] = (time.perf_counter() - start) * 1000
            del result
        rows.append(pair)
    base, adapted = [statistics.median(col) for col in zip(*rows)]
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                input=list(rgb.shape), fields=keys, warmup=warmup, repeats=repeats,
                native_ms=base, adapted_ms=adapted, delta_ms=adapted-base,
                paired_ms=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", choices=("omega", "loopmap", "dp2"), required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    p.add_argument("--repeats", type=int, default=30)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("Use at least one pair")
    validate_backbone(args.head, args.backbone)
    model = load_model(args.backbone, args.weights)
    head = readout("cuda", args.head).eval()
    rgb = load_rgb(args.input, args.size).cuda()
    print(json.dumps(measure(model, head, rgb, repeats=args.repeats), indent=2))


if __name__ == "__main__":
    main()
