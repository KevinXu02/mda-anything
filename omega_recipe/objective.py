"""Affine depth registration, GT-supported distributions, and masked surface loss."""

import math

import torch
from torch.nn import functional as F

from .model import units, best_index, loss

GRAD_WEIGHT = 5.0
NORMAL_WEIGHT = 0.5
NORMAL_MAX_ANGLE = 85.0
NORMAL_BAND_RADIUS = 2
NORMAL_SCALES = 3
NORMAL_MIN_PIXELS = 16
WIDTH = 0.008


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


def log_depth_pair(z):
    """Keep sub-fp16 log-depth differences in two fp16 channels."""
    hi = z.half()
    return hi, (z - hi.float()).half()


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
            # Keep channel 14 and its stats. The objective no longer uses it.
            (flat & mask).float(),
        ],
        1,
    ).half()
    # Form the normal target before rounding the anchor to fp16.
    truth = z + y * unit
    label = torch.cat(
        [label, *log_depth_pair(z), *log_depth_pair(truth), mask.half()], 1
    )
    return label, torch.cat(
        [stats, gstat, mask.float().mean()[None], (flat & mask).float().mean()[None]]
    )


def gradient(residual, scales):
    # L1 of horizontal and vertical finite differences of the log-Z error.
    result = []
    for st, cx, cy, band in scales:
        t = residual[:, :, ::st, ::st]
        ok = ~band
        dx = cx & ok[:, :, :, :-1] & ok[:, :, :, 1:]
        dy = cy & ok[:, :, :-1, :] & ok[:, :, 1:, :]
        err = torch.where(dx, t.diff(dim=3), 0.0).abs().sum()
        err = err + torch.where(dy, t.diff(dim=2), 0.0).abs().sum()
        result.append(err / (dx.sum() + dy.sum()).clamp_min(1))
    return torch.stack(result).mean()


def correction(delta):
    # 10% slope at 0, approaches identity away from zero. No dead zone.
    return delta * (1.0 - 0.9 / (1.0 + (delta / WIDTH).square()))


def camera_parameters(base, K=None):
    """Per-frame float32 (fx, fy, cx, cy) in clip-grid pixels."""
    depth = base["depth"]
    n, h, w = depth.shape[1:4]
    if K is not None:
        K = torch.as_tensor(K, device=depth.device, dtype=torch.float32)
        if K.shape == (3, 3):
            K = K.expand(n, -1, -1)
        if K.shape != (n, 3, 3):
            raise ValueError("Expected K with shape [3,3] or [N,3,3]")
        return torch.stack(
            [K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]], 1
        )
    if "focal_px" in base:
        fx = fy = base["focal_px"].float().reshape(1).expand(n)
    else:
        # Both camera encodings end in vertical and horizontal FOV in radians.
        vertical, horizontal = base["pose_enc"][0, :, 7:9].float().unbind(-1)
        fx = (w / 2) / torch.tan(horizontal / 2)
        fy = (h / 2) / torch.tan(vertical / 2)
    return torch.stack(
        [fx, fy, torch.full_like(fx, w / 2), torch.full_like(fy, h / 2)], 1
    )


@torch.no_grad()
def labels(base, x, mix, decoded, gt, n, K=None):
    target, stats = original_labels(base, x, mix, decoded, gt, n)
    return target, stats, camera_parameters(base, K)


def camera_rays(camera, h, w):
    """Camera-frame rays with Z = 1 at integer pixel centers, [N,3,H,W]."""
    fx, fy, cx, cy = camera.float()[:, :, None, None].unbind(1)
    u = torch.arange(w, device=camera.device, dtype=torch.float32)
    v = torch.arange(h, device=camera.device, dtype=torch.float32)[:, None]
    x, y = torch.broadcast_tensors((u - cx) / fx, (v - cy) / fy)
    return torch.stack([x, y, torch.ones_like(x)], 1)


def pair_continuity(depth, valid, rays):
    """Horizontal and vertical pairs continuous relative to their mean ray."""
    pts = depth * rays
    unit = F.normalize(rays, dim=1, eps=1.0e-12)
    threshold = math.tan(math.radians(NORMAL_MAX_ANGLE))

    def continuous(dim):
        size = depth.size(dim) - 1

        def pair(t):
            return t.narrow(dim, 0, size), t.narrow(dim, 1, size)

        pi, pj = pair(pts)
        ui, uj = pair(unit)
        vi, vj = pair(valid)
        d = pj - pi
        r = F.normalize(ui + uj, dim=1, eps=1.0e-12)
        along = (d * r).sum(1, keepdim=True)
        perp = (d - along * r).norm(dim=1, keepdim=True)
        return vi & vj & (along.abs() <= threshold * perp)

    return continuous(3), continuous(2)


def edge_band(cont_x, cont_y, valid):
    """Dilate both endpoints of each edge that touches a valid pixel."""
    edge_x = ~cont_x & (valid[:, :, :, :-1] | valid[:, :, :, 1:])
    edge_y = ~cont_y & (valid[:, :, :-1, :] | valid[:, :, 1:, :])
    edge = torch.zeros_like(valid)
    edge[:, :, :, :-1] |= edge_x
    edge[:, :, :, 1:] |= edge_x
    edge[:, :, :-1, :] |= edge_y
    edge[:, :, 1:, :] |= edge_y
    radius = NORMAL_BAND_RADIUS
    return F.max_pool2d(edge.float(), 2 * radius + 1, 1, radius) > 0.5


def surface_geometry(truth, mask, camera):
    """Share truth depth, rays, pair continuity and one band across both losses."""
    with torch.autocast(device_type=truth.device.type, enabled=False):
        gt = truth.float().exp()
        valid = mask.bool() & torch.isfinite(gt) & (gt > 0)
        gt = torch.where(valid, gt, 1.0)
        rays = camera_rays(camera, *gt.shape[-2:])
        cont_x, cont_y = pair_continuity(gt, valid, rays)
        band = edge_band(cont_x, cont_y, valid)

        # Keep all three strides, including those with no gradient pairs.
        scales = [(1, cont_x, cont_y, band)]
        for s in range(1, NORMAL_SCALES):
            st = 2 ** s
            gd = gt[:, :, ::st, ::st]
            ry = rays[:, :, ::st, ::st]
            cx, cy = pair_continuity(gd, valid[:, :, ::st, ::st], ry)
            scales.append((st, cx, cy, band[:, :, ::st, ::st]))
        return gt, rays, scales


def normal_mask(cont_x, cont_y, band):
    """Continuous forward-difference triangles outside the full-resolution band."""
    ok = ~band
    return (
        cont_x[:, :, :-1, :]
        & cont_y[:, :, :, :-1]
        & ok[:, :, :-1, :-1]
        & ok[:, :, :-1, 1:]
        & ok[:, :, 1:, :-1]
    )


def normals(pts):
    """Unit normals from forward differences of backprojected points."""
    c = pts[:, :, :-1, :-1]
    right = pts[:, :, :-1, 1:] - c
    down = pts[:, :, 1:, :-1] - c
    return F.normalize(torch.cross(right, down, dim=1), dim=1, eps=1.0e-12)


def normal_loss(pred, truth, mask, camera):
    """Multi-scale 1 - cos on log depths with shared camera rays."""
    return _normal_loss(pred, *surface_geometry(truth, mask, camera))


def _normal_loss(pred, gt, rays, scales):
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred = pred.float()

        # A differentiable zero even if every prediction is invalid.
        total = pred[:0].sum()
        count = 0
        for st, cx, cy, band in scales:
            gd = gt[:, :, ::st, ::st]
            if min(gd.shape[-2:]) < 2:
                break
            ry = rays[:, :, ::st, ::st]
            good = normal_mask(cx, cy, band)
            n = int(good.sum())
            if n < NORMAL_MIN_PIXELS:
                continue

            # Exclude unused vertices before exp and cross-product backward.
            used = torch.zeros_like(gd, dtype=torch.bool)
            used[:, :, :-1, :-1] |= good
            used[:, :, :-1, 1:] |= good
            used[:, :, 1:, :-1] |= good
            pd = torch.where(used, pred[:, :, ::st, ::st], 0.0).exp()
            safe_gd = torch.where(used, gd, 1.0)
            a = normals(pd * ry)
            b = normals(safe_gd * ry)
            cos = (a * b).sum(1, keepdim=True).clamp(-1.0, 1.0)
            err = torch.where(good, 1.0 - cos, 0.0)
            total = total + err.sum() / n
            count += 1
        return total / max(count, 1)


def objective(out, target, x, camera):
    main = loss(out, target[:, :14], "mdadist")
    with torch.no_grad():
        pick = best_index(*out)
    unit = units(x)
    applied = correction(out[0].gather(1, pick) * unit)
    anchor = target[:, :1] * unit
    z = target[:, 15:16].float() + target[:, 16:17].float()
    truth = target[:, 17:18].float() + target[:, 18:19].float()
    gt, rays, scales = surface_geometry(truth, target[:, 19:20] > 0.5, camera)
    grad = gradient(applied - anchor, scales)
    normal = _normal_loss(z + applied, gt, rays, scales)
    return (
        main + GRAD_WEIGHT * grad + NORMAL_WEIGHT * normal,
        grad.detach(),
        normal.detach(),
    )
