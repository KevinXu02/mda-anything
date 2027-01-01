"""Fit the four-component readout on a directory of RGB-D clips using one GPU."""

import argparse
from pathlib import Path
import random

from safetensors.torch import save_file
import torch

from .adapters import validate_backbone
from .frozen import capture, load_model, readout
from .inputs import blur_rgb
from .objective import labels, objective
from .sample_data import iter_clips
from .teacher import load_mda, teacher


@torch.no_grad()
def prepare(model, mda, images, gt, factor, *, K=None, dp2=False, double_edges=False):
    """Clean MDA targets and a possibly degraded student input on the same grid."""
    rgb = images.float() / 255
    base, x, _ = capture(model, blur_rgb(rgb.cuda(), factor), sky=False)
    mix, decoded = teacher(mda, rgb, native=dp2 or rgb.shape[-2:] != (336, 512))
    depth = gt.cuda() if gt is not None else None
    target, _, camera = labels(base, x, mix, decoded, depth, len(images), K=K)
    weight = target[:, 1:2]
    if not weight.sum(dtype=torch.float32) > 0:
        raise ValueError("No supervised pixels after registration and support checks")
    if double_edges:
        # Before scaling, valid edge weights are [0.5,1] and interiors [0.11,0.22].
        weight.mul_(1 + (weight > 0.35).to(weight.dtype))
    return x, target.float(), camera


def clips(root):
    while True:
        yield from iter_clips(root, with_k=True)


def save_head(head, destination, backbone):
    state = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    save_file(state, str(destination), metadata={"backbone": backbone})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", required=True, choices=["omega", "loopmap", "dp2"])
    for name in ("weights", "data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--initial", type=Path, help="Matching four-head state dict")
    p.add_argument("--transfer-omega", action="store_true",
                   help="Transfer an Omega readout to LoopMap or first-stage DP2")
    p.add_argument("--dp2-warmup", action="store_true",
                   help="Train the first DP2 stage at the original edge weight")
    p.add_argument("--steps", type=int, help="Override the full one-cycle horizon")
    p.add_argument("--stop-at", type=int, help="End early without changing the schedule")
    p.add_argument("--lr", type=float, default=0.00012)
    p.add_argument("--seed", type=int, default=18432)
    p.add_argument("--save-every", type=int, default=500)
    args = p.parse_args()
    dp2 = args.backbone == "dp2"
    if args.dp2_warmup and not dp2:
        p.error("--dp2-warmup requires --backbone dp2")
    if args.transfer_omega and (
        not args.initial or args.backbone == "omega" or (dp2 and not args.dp2_warmup)
    ):
        p.error("Transfer requires an Omega --initial and either loopmap or dp2 --dp2-warmup")
    steps = args.steps if args.steps is not None else (7000 if dp2 else 14688)
    stop = args.stop_at if args.stop_at is not None else steps
    if steps < 2 or not 1 <= stop <= steps or args.save_every < 1 or args.lr <= 0:
        p.error("Require steps >= 2, stop-at within schedule and positive save-every and lr")
    if args.initial:
        validate_backbone(args.initial, "omega" if args.transfer_omega else args.backbone)
    if not torch.cuda.is_available():
        p.error("Training requires CUDA")
    if any(args.output.glob("*.safetensors")):
        p.error("Use a fresh output directory to protect previous checkpoints")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = load_model(args.backbone, args.weights)
    head = readout("cuda", args.initial).train()
    if args.transfer_omega:
        with torch.no_grad():
            head.stem.weight[:, :256].zero_()
    mda = load_mda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.06
    )
    stream = clips(args.data)
    for step in range(1, stop + 1):
        factor = rng.choices((1, 2, 4), weights=(5, 2, 3))[0]
        images, gt, K = next(stream)
        x, y, camera = prepare(
            model, mda, images, gt, factor, K=K, dp2=dp2,
            double_edges=dp2 and not args.dp2_warmup,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = head(x)
        loss, grad, normal = objective(out, y, x, camera)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 10 == 0 or step == stop:
            print(f"{step}/{steps} blur={factor} loss={loss.item():.5f} "
                  f"gradient={grad.item():.5f} normal={normal.item():.5f}", flush=True)
        if step % args.save_every == 0 or step == stop:
            save_head(head, args.output / f"step-{step}.safetensors", args.backbone)
        del x, y, camera, out, loss
    save_head(head, args.output / "last.safetensors", args.backbone)


if __name__ == "__main__":
    main()
