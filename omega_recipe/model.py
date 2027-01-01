"""Depth readout and four-component distribution loss."""

import torch.nn as nn
import torch
from torch.nn import functional as F


def pack(z):
    return F.pixel_unshuffle(z[:, None], 4)


def context(blob):
    """Scale-invariant input features and local change of units, [N,C,h,w]."""
    z = pack(blob["z"].log())
    c = pack(blob["c"].clamp_min(1.0).log())
    f = blob["f"].float()
    # The frozen model has large channel-to-channel variance. Normalize over
    # each frame without using other images or any teacher statistic.
    v, m = torch.var_mean(f, dim=(2, 3), unbiased=False, keepdim=True)
    f = ((f - m) * torch.rsqrt(v + 1.0e-7)).clamp(-6, 6)
    pooled = z.mean(dim=1, keepdim=True)
    anchor = F.avg_pool2d(pooled, 3, stride=1, padding=1, count_include_pad=False)
    high = F.max_pool2d(z.amax(1, keepdim=True), 5, 1, 2)
    low = -F.max_pool2d(-z.amin(1, keepdim=True), 5, 1, 2)
    span = (high - low).clamp(0.05, 1.6)
    rel = (z - anchor) / span
    extras = torch.cat(
        (
            rel * 3.0,
            (c - 2.0) * 0.7,
            span * 2.0,
            (pooled - low) / span,
            (high - pooled) / span,
            (z - anchor) * 5.0,
        ),
        dim=1,
    )
    return torch.cat([f, extras], dim=1).contiguous(memory_format=torch.channels_last), z, span


CHANNELS = 371
K = 4


def units(x):
    # context() stores twice the local range of log depths at index 288.
    return F.interpolate((x[:, 288:289].float() * 0.5).clamp_min(0.10), scale_factor=4)


class FourHead(nn.Module):
    """Four independent sets of 16 offsets, weight logits and log widths per 4x4 cell."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(CHANNELS, 128, 1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(8, 128),
                    nn.SiLU(),
                    nn.Conv2d(128, 128, 3, padding=1),
                    nn.GroupNorm(8, 128),
                    nn.SiLU(),
                    nn.Conv2d(128, 128, 3, padding=1),
                )
                for _ in range(2)
            ]
        )
        self.out = nn.Sequential(nn.GroupNorm(8, 128), nn.SiLU(), nn.Conv2d(128, 3 * K * 16, 1))
        with torch.no_grad():
            proj = self.out[-1]
            proj.weight.mul_(0.05)
            proj.bias.zero_()
            loc, _, width = proj.bias.view(3, K, 16)
            loc.copy_(loc.new_tensor([-0.29, -0.019, 0.019, 0.29])[:, None])
            width.copy_(width.new_tensor([-1.3, -2.8, -2.8, -1.3])[:, None])

    def forward(self, x):
        h = self.stem(x.float())
        for block in self.blocks:
            h = h + block(h)
        loc, logit, logs = F.pixel_shuffle(self.out(h), 4).float().chunk(3, dim=1)
        offsets = 1.25 * loc.tanh()
        return offsets, logit.log_softmax(1), logs.clamp(-5.0, 0.65)


def best_index(loc, logp, logs):
    """Score the full mixture at each predicted mean. Never average different surfaces."""
    heights = logp - logs
    inv = (-logs).exp()
    scores = torch.stack(
        [
            torch.logsumexp(heights - 0.5 * ((u - loc) * inv).square(), 1)
            for u in loc.split(1, dim=1)
        ],
        1,
    )
    return scores.argmax(1, keepdim=True)


def nll(loc, logp, logs, target):
    standardized = ((target - loc) * (-logs).exp()).abs()
    # The density uses a Gaussian core and linear tails for teacher outliers.
    penalty = 0.5 * standardized.clamp_max(4.0).square() + 4.0 * (standardized - 4.0).relu()
    return -torch.logsumexp(logp - logs - penalty, dim=1, keepdim=True)


def draw(target, u, noise):
    """A sample from the four-mode teacher, independent of channel numbering."""
    _, _, m, p, sd = target.split((1, 1, K, K, K), 1)
    idx = (u >= p.cumsum(1)[:, :-1]).sum(1, keepdim=True)
    return m.gather(1, idx), sd.gather(1, idx) * noise


def loss(outputs, target, method="mdadist"):
    """Monte Carlo cross entropy for a mixture, with a common decoded-depth anchor."""
    loc, logp, logs = outputs
    y, weight = target[:, :1], target[:, 1:2]
    anchor = nll(loc, logp, logs, y)
    cover = (loc - y).abs().amin(1, keepdim=True)
    if method != "mdadist":
        raise ValueError(method)
    mu, eps = draw(target, torch.rand_like(y), torch.randn_like(y))
    soft = nll(loc, logp, logs, mu + eps)
    anchor = 0.4 * anchor + 0.6 * soft
    cover = 0.65 * cover + 0.35 * (loc - mu).abs().amin(1, keepdim=True)
    # Flat regions prefer the original model scale even if the teacher is biased.
    keep = (logp.exp() * loc.abs()).sum(1, keepdim=True)
    err = 0.18 * anchor + 1.35 * cover + 0.35 * (weight < 0.23) * keep
    return (weight * err).sum() / weight.sum().clamp_min(1.0)
