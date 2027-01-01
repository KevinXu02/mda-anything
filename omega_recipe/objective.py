"""Affine depth registration, GT-supported distributions, and masked surface loss."""

import torch
from torch.nn import functional as F
from .model import units, best_index, loss

GRAD_WEIGHT = 5.0


def bounds(logz, ok, k):
    high = F.max_pool2d(logz.masked_fill(~ok, -torch.inf), k, 1, k // 2)
    low = -F.max_pool2d((-logz).masked_fill(~ok, -torch.inf), k, 1, k // 2)
    return low, high


def smooth_mask(logz, ok):
    # A pair separated by four pixels cannot straddle a hidden hole or edge.
    lo, hi = bounds(logz, ok, 7)
    return (hi - lo < 0.04) & (F.max_pool2d((~ok).float(), 7, 1, 3) == 0)


def affine(src, dst, valid):
    """One positive affine map in linear Z per clip with a robust scale-only fallback."""
    x, y, v = [t[..., ::4, ::4].flatten() for t in (src, dst, valid)]
    v = v & (x > 1.0e-6) & (y > 1.0e-6) & torch.isfinite(x) & torch.isfinite(y)
    x = torch.where(v, x, 1.0)
    y = torch.where(v, y, 1.0)
    s0 = (y / x).masked_fill(~v, float("nan")).nanmedian().nan_to_num(nan=1.0)
    # Solve in relative coordinates. Fixed rejection scale is 5% of target Z.
    r = x * s0 / y
    d = 1.0 / y
    a, b = r.new_ones(()), r.new_zeros(())
    for _ in range(4):
        residual = r * a + d * b - 1
        w = v.float() / (1 + (residual / 0.05).square())
        rr = (w * r * r).sum()
        rd = (w * r * d).sum()
        dd = (w * d * d).sum()
        u = (w * r).sum()
        v1 = (w * d).sum()
        det = rr * dd - rd.square()
        good = (det > 0.0001 * rr * dd) & (w.sum() > 256)
        a = torch.where(good, (u * dd - v1 * rd) / det.clamp_min(1.0e-10), 1.0)
        b = torch.where(good, (v1 * rr - u * rd) / det.clamp_min(1.0e-10), 0.0)
    before = ((r - 1).abs().clamp_max(0.25) * v).sum() / v.sum().clamp_min(1)
    after = ((r * a + d * b - 1).abs().clamp_max(0.25) * v).sum() / v.sum().clamp_min(1)
    accept = (a > 0.5) & (a < 2.0) & (after < before) & torch.isfinite(b)
    scale = torch.where(accept, s0 * a, s0)
    shift = torch.where(accept, b, 0.0)
    metrics = torch.stack(
        [scale, shift, before, torch.where(accept, after, before), v.sum().float()]
    )
    return scale, shift, metrics


@torch.no_grad()
def original_labels(base, x, mix, decoded, gt, n):
    raw = base["depth"][0, ..., 0][:, None].float()
    z = raw.log()
    real = torch.arange(len(z), device=z.device)[:, None, None, None] < n
    teacher_ok = (mix[:, 12:13] > 0.5) & real
    clear = decoded[:, None].float()
    t = mix[:, :4]
    ok = real & (raw > 0)
    train_mask = ok & teacher_ok
    # Compare only corresponding, non-edge rays; exclude padding everywhere.
    for a, v in ((raw, ok), (clear, teacher_ok)):
        lo, hi = bounds(a.clamp_min(1.0e-6).log(), v, 5)
        train_mask = train_mask & (hi - lo < 0.095)
    if gt is not None:
        ref = gt[:, None].float()
        valid = real & (ref > 0) & torch.isfinite(ref)
        lo, hi = bounds(ref.clamp_min(1.0e-6).log(), valid, 5)
        fit_gt = valid & (hi - lo < 0.095)
        rlo, rhi = bounds(z, ok, 5)
        g, h, gstat = affine(ref, raw, fit_gt & (rhi - rlo < 0.095))
        target = ref * g + h
        valid = valid & (target > 1.0e-6)
        train_mask = train_mask & valid & fit_gt
    else:
        valid = teacher_ok
    s, b, stats = affine(clear, raw, train_mask)
    mapped = t * s + b
    positive = mapped > 1.0e-6
    p = mix[:, 4:8] * positive.float()
    if gt is None:
        target = clear * s + b
        valid = valid & (target > 1.0e-6)
        gstat = torch.zeros_like(stats)
    logt = target.clamp_min(1.0e-6).log()
    lo, hi = bounds(logt, valid, 5)
    edge = (hi - lo) > 0.095
    flat = smooth_mask(logt, valid)
    # Residual low-frequency bias is shared across modes and estimated off edges.
    residual = logt - z
    conf = base["depth_conf"][0][:, None].clamp(1, 40)
    w = (valid & ~edge).float() * conf.pow(0.7) / (1 + (residual / 0.18).square())

    def smooth(v):
        v = F.avg_pool2d(v, 4, 4)
        v = F.avg_pool2d(v, 13, 1, 6, count_include_pad=False)
        return F.interpolate(v, scale_factor=4, mode="bilinear", align_corners=False)

    offset = smooth(w * residual) / smooth(w).clamp_min(1.0e-5)
    unit = units(x)
    y = (residual - offset) / unit
    modes = mapped.clamp_min(1.0e-6).log()
    # For Z'=s Z+b, propagate deviations of log(Z+0.1) to log(Z').
    sigma = mix[:, 8:12] * (t + 0.1) * s / mapped.clamp_min(1.0e-6)
    if gt is not None:
        # GT defines the anchor. Keep alternative surfaces only around jumps
        # and only if supported by a measured depth in the 3x3 neighborhood.
        low, high = bounds(logt, valid, 3)
        nearest = logt.expand_as(modes)
        for alt in (low, high):
            nearest = torch.where(
                (modes - alt).abs() < (modes - nearest).abs(), alt, nearest
            )
        support = teacher_ok & edge & ((modes - nearest).abs() < 0.05) & valid
        p = p * support
        modes = torch.where(support, nearest, logt)
        sigma = sigma.clamp(0.002, 0.05)
    m = (modes - z - offset) / unit
    p = p * (m.abs() < 1.25)
    mass = p.sum(1, keepdim=True)
    fallback = mass < 1.0e-6
    p = torch.where(fallback, 0.25, p / mass.clamp_min(1.0e-6))
    m = torch.where(fallback, y, m)
    sigma = torch.where(fallback, 0.004, sigma)
    mask = valid & (y.abs() < 1.25)
    weight = (
        mask.float()
        * (0.22 + 0.78 * edge.float())
        * (0.5 + 0.5 * (unit / 0.24).clamp_max(1.0))
    )
    label = torch.cat(
        [
            y.clamp(-2.0, 2.0),
            weight,
            m.clamp(-4.0, 4.0),
            p,
            (sigma / unit).clamp(0.002, 2.0),
            (flat & mask).float(),
        ],
        1,
    )
    return label.half(), torch.cat(
        [stats, gstat, mask.float().mean()[None], (flat & mask).float().mean()[None]]
    )


def gradient(residual, mask, steps=(1, 2, 4)):
    # L1 of horizontal and vertical finite differences of the log-Z error.
    result = []
    for step in steps:
        t = residual[:, :, ::step, ::step]
        valid = mask[:, :, ::step, ::step]
        dx = valid[:, :, :, 1:] & valid[:, :, :, :-1]
        dy = valid[:, :, 1:, :] & valid[:, :, :-1, :]
        err = (t.diff(dim=3).abs() * dx).sum() + (t.diff(dim=2).abs() * dy).sum()
        result.append(err / (dx.sum() + dy.sum()).clamp_min(1))
    return torch.stack(result).mean()


WIDTH = 0.008
NORMAL_WEIGHT = 0.1


def correction(delta):
    # 10% slope at 0, approaches identity away from zero. No dead zone.
    return delta * (1.0 - 0.9 / (1.0 + (delta / WIDTH).square()))


@torch.no_grad()
def labels(base, x, mix, decoded, gt, n):
    target, stats = original_labels(base, x, mix, decoded, gt, n)
    z = base["depth"][0, ..., 0][:, None].float().log()
    h, w = z.shape[-2:]
    if "focal_px" in base:
        focal = base["focal_px"].reshape(1, 1).expand(len(z), 2).half()
    else:
        # Both camera encodings end in vertical and horizontal FOV in radians.
        vertical, horizontal = base["pose_enc"][0, :, 7:9].float().unbind(-1)
        fx = (w / 2) / torch.tan(horizontal / 2)
        fy = (h / 2) / torch.tan(vertical / 2)
        focal = torch.stack([fx, fy], 1).half()
    # Keep sub-fp16 depth differences for the derivative. Omega uses (W/2,H/2).
    hi = z.half()
    lo = (z - hi.float()).half()
    f = focal[:, :, None, None].expand(-1, -1, h, w)
    return torch.cat([target, hi, lo, f], 1), stats


def normals(logz, focal, s=2):
    """Exact cross product direction of backprojected +/-s pixel chords."""
    h, w = logz.shape[-2:]
    u = (
        torch.arange(s, w - s, device=logz.device, dtype=logz.dtype)[
            None, None, None, :
        ]
        - w / 2
    )
    v = (
        torch.arange(s, h - s, device=logz.device, dtype=logz.dtype)[
            None, None, :, None
        ]
        - h / 2
    )
    dx = torch.tanh(0.5 * (logz[:, :, s:-s, 2 * s :] - logz[:, :, s:-s, : -2 * s])) / s
    dy = torch.tanh(0.5 * (logz[:, :, 2 * s :, s:-s] - logz[:, :, : -2 * s, s:-s])) / s
    fx, fy = focal.split(1, dim=1)
    xyz = torch.cat([-fx * dx, -fy * dy, 1.0 + u * dx + v * dy], dim=1)
    return F.normalize(xyz, dim=1)


def normal_loss(pred, truth, mask, focal, s=2):
    good = (
        mask[:, :, s:-s, s:-s]
        & mask[:, :, s:-s, 2 * s :]
        & mask[:, :, s:-s, : -2 * s]
        & mask[:, :, 2 * s :, s:-s]
        & mask[:, :, : -2 * s, s:-s]
    )
    a, b = normals(pred, focal, s), normals(truth, focal, s)
    dist = 0.5 * (a - b).square().sum(1, keepdim=True)
    return (dist * good).sum() / good.sum().clamp_min(1)


def objective(out, target, x):
    main = loss(out, target[:, :14], "mdadist")
    with torch.no_grad():
        pick = best_index(*out)
    unit = units(x)
    applied = correction(out[0].gather(1, pick) * unit)
    anchor = target[:, :1] * unit
    mask = target[:, 14:15] > 0.5
    grad = gradient(applied - anchor, mask)
    z = target[:, 15:16] + target[:, 16:17]
    normal = normal_loss(z + applied, z + anchor, mask, target[:, 17:19, :1, :1])
    return (
        main + GRAD_WEIGHT * grad + NORMAL_WEIGHT * normal,
        grad.detach(),
        normal.detach(),
    )
