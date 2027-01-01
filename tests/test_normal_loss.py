"""Procedural CPU checks for ray-referenced normal and gradient supervision."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from omega_recipe.model import best_index, units
from omega_recipe.objective import (
    camera_parameters,
    camera_rays,
    correction,
    edge_band,
    gradient,
    labels,
    normal_loss,
    normal_mask,
    normals,
    objective,
    pair_continuity,
    smooth_mask,
    surface_geometry,
)
from omega_recipe.sample_data import iter_clips


def centered(h, w, focal):
    return torch.tensor([[focal, focal, w / 2, h / 2]], dtype=torch.float32)


def plane(h, w, focal, angle):
    u = torch.arange(w, dtype=torch.float32)
    slope = math.tan(math.radians(angle))
    z = 3.0 / (1.0 + slope * (u - w / 2) / focal)
    return z.expand(1, h, w).contiguous()


def scene(raw, decoded, focal):
    """Frozen outputs and teacher components on a small clip."""
    n, h, w = raw.shape
    base = dict(
        depth=raw[None, ..., None],
        depth_conf=torch.ones_like(raw[None]),
        focal_px=torch.tensor(focal, dtype=torch.float32),
    )
    x = torch.zeros(n, 371, h // 4, w // 4)
    mix = torch.zeros(n, 13, h, w)
    mix[:, :4] = decoded[:, None]
    mix[:, 4:8] = 0.25
    mix[:, 8:12] = 0.01
    mix[:, 12] = 1.0
    return base, x, mix


def geometry(logz, valid, camera):
    rays = camera_rays(camera, *logz.shape[-2:])
    cx, cy = pair_continuity(logz.exp(), valid, rays)
    band = edge_band(cx, cy, valid)
    return cx, cy, band, normal_mask(cx, cy, band)


def stored_depths(target):
    z = target[:, 15:16].float() + target[:, 16:17].float()
    truth = target[:, 17:18].float() + target[:, 18:19].float()
    return z, truth, target[:, 19:20] > 0.5


def objective_gradient(offset, target, x, camera):
    """Use identical candidates to prescribe the selected offset."""
    loc = offset.expand(-1, 4, -1, -1)
    logp = torch.zeros_like(loc).log_softmax(1)
    logs = torch.zeros_like(loc)
    with patch("omega_recipe.objective.loss", return_value=0.0):
        _, grad, _ = objective((loc, logp, logs), target.float(), x, camera)
    return grad


class NormalLossTest(unittest.TestCase):
    def test_slanted_plane(self):
        h, w, focal = 32, 32, 200.0
        depth = plane(h, w, focal, 75)
        truth = depth[:, None].log()
        valid = torch.ones_like(truth, dtype=torch.bool)
        camera = centered(h, w, focal)
        cx, cy, band, good = geometry(truth, valid, camera)
        self.assertTrue(cx.all())
        self.assertTrue(cy.all())
        self.assertFalse(band.any())
        self.assertGreater(good.sum().item() / valid.sum().item(), 0.90)
        self.assertFalse(smooth_mask(truth, valid).any())
        self.assertLess(normal_loss(truth, truth, valid, camera).item(), 1.0e-6)

        base, x, mix = scene(depth, depth, focal)
        target, _, camera = labels(base, x, mix, depth, depth, 1)
        z, stored, mask = stored_depths(target)
        self.assertFalse(target[:, 14:15].bool().any())
        self.assertTrue(mask.all())
        self.assertLess(normal_loss(z, stored, mask, camera).item(), 1.0e-6)

        # A genuine shape error on the same slant must receive supervision.
        pred = z.clone()
        pred[:, :, :, 1::2] += 0.01
        self.assertGreater(normal_loss(pred, stored, mask, camera).item(), 1.0e-3)

        offset = torch.zeros_like(z)
        exact = objective_gradient(offset, target, x, camera)
        self.assertLess(exact.item(), 1.0e-6)
        offset[:, :, :, 1::2] = 0.2
        error = objective_gradient(offset, target, x, camera)
        expected = torch.tensor(0.02 * (1 - 0.9 / 7.25) / 6)
        torch.testing.assert_close(error, expected)
        self.assertGreater(error.item(), 1.0e-3)

    def test_shifted_occlusion(self):
        h, w, focal = 48, 64, 120.0
        depth = torch.full((1, 1, h, w), 6.0)
        depth[:, :, :, :32] = 2.0
        truth = depth.log()
        valid = torch.ones_like(truth, dtype=torch.bool)
        camera = centered(h, w, focal)
        cx, cy, band, good = geometry(truth, valid, camera)
        self.assertFalse(cx[:, :, :, 31].any())
        self.assertTrue(cx[:, :, :, :31].all())
        self.assertTrue(cx[:, :, :, 32:].all())
        self.assertTrue(cy.all())
        expected = torch.zeros_like(valid)
        expected[:, :, :, 29:35] = True
        self.assertTrue(torch.equal(band, expected))
        self.assertTrue(good.any())

        pred = truth.clone()
        pred[:, :, :, 32] = math.log(2.0)
        self.assertLess(normal_loss(pred, truth, valid, camera).item(), 1.0e-6)
        _, _, scales = surface_geometry(truth, valid, camera)
        self.assertLess(gradient(pred - truth, scales).item(), 1.0e-6)

        # Both outermost band columns are excluded, including vertical pairs.
        residual = pred - truth
        residual[:, :, ::2, 29] = 0.1
        residual[:, :, ::2, 34] = -0.1
        self.assertEqual(gradient(residual, scales).item(), 0.0)

        # A constant error per surface has no counted cross-edge difference.
        residual = torch.zeros_like(truth)
        residual[:, :, :, 32:] = 0.1
        self.assertEqual(gradient(residual, scales).item(), 0.0)

        for col in (28, 35):
            with self.subTest(column=col):
                residual = torch.zeros_like(truth)
                residual[:, :, :, col] = 0.1
                self.assertGreater(gradient(residual, scales).item(), 0.0)

        pred[:, :, :, 12] += 0.1
        self.assertGreater(normal_loss(pred, truth, valid, camera).item(), 1.0e-4)
        self.assertGreater(gradient(pred - truth, scales).item(), 0.0)

    def test_invalid_pixels(self):
        h = w = 32
        truth = torch.zeros(1, 1, h, w)
        valid = torch.ones_like(truth, dtype=torch.bool)
        valid[:, :, 12:21, 12:21] = False
        camera = centered(h, w, 80.0)
        _, _, band, good = geometry(truth, valid, camera)
        # The valid endpoint at column 11 extends the band through column 9.
        self.assertTrue(band[0, 0, 16, 9:14].all())
        self.assertFalse(band[0, 0, 16, 8])
        self.assertTrue(band[0, 0, 10, 10])
        self.assertFalse(band[0, 0, 16, 16])
        self.assertFalse(good[0, 0, 16, 8:14].any())

        truth[~valid] = float("nan")
        pred = torch.zeros_like(truth)
        pred[~valid] = float("nan")
        pred[0, 0, 16, 10] = float("nan")
        pred[0, 0, 4, 4] = 0.02
        pred.requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            value = normal_loss(pred, truth, valid, camera)
        self.assertEqual(value.dtype, torch.float32)
        self.assertTrue(torch.isfinite(value))
        self.assertGreater(value.item(), 0.0)
        value.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue((pred.grad[~valid] == 0).all())
        self.assertTrue((pred.grad[band] == 0).all())
        self.assertGreater(pred.grad.abs().sum().item(), 0.0)

        residual = pred.detach().clone().requires_grad_()
        _, _, scales = surface_geometry(truth, valid, camera)
        value = gradient(residual, scales)
        self.assertTrue(torch.isfinite(value))
        self.assertGreater(value.item(), 0.0)
        value.backward()
        self.assertTrue(torch.isfinite(residual.grad).all())
        self.assertTrue((residual.grad[~valid] == 0).all())
        self.assertTrue((residual.grad[band] == 0).all())
        self.assertGreater(residual.grad.abs().sum().item(), 0.0)

    def test_excluded_truth_overflow(self):
        h = w = 32
        truth = torch.zeros(1, 1, h, w)
        truth[0, 0, 8, 8] = 47.0
        valid = torch.ones_like(truth, dtype=torch.bool)
        camera = centered(h, w, 80.0)
        pred = torch.zeros_like(truth, requires_grad=True)
        value = normal_loss(pred, truth, valid, camera)
        self.assertTrue(torch.isfinite(value))
        value.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_no_usable_scale(self):
        for h, w in ((1, 12), (4, 4), (32, 32)):
            with self.subTest(shape=(h, w)):
                truth = torch.zeros(1, 1, h, w)
                valid = torch.ones_like(truth, dtype=torch.bool)
                if h == 32:
                    valid.zero_()
                    truth.fill_(float("nan"))
                pred = torch.full_like(truth, float("nan"), requires_grad=True)
                value = normal_loss(pred, truth, valid, centered(h, w, 80.0))
                self.assertEqual(value.item(), 0.0)
                value.backward()
                self.assertTrue((pred.grad == 0).all())

    def test_scale_invariance(self):
        h, w, focal = 32, 48, 100.0
        truth = plane(h, w, focal, 37)[:, None].log()
        valid = torch.ones_like(truth, dtype=torch.bool)
        camera = centered(h, w, focal)
        u = torch.arange(w, dtype=torch.float32)
        pred = truth + 0.012 * torch.sin(u * 0.7)
        value = normal_loss(pred, truth, valid, camera)
        self.assertGreater(value.item(), 1.0e-4)
        for shift in (-1.5, 0.75, 2.0):
            with self.subTest(shift=shift):
                shifted = normal_loss(pred + shift, truth, valid, camera)
                torch.testing.assert_close(shifted, value, atol=3.0e-6, rtol=1.0e-5)

    def test_scale_average_and_minimum(self):
        # Odd columns disappear at both coarser scales. Their loss is zero.
        for size, count in ((8, 1), (16, 2), (20, 3)):
            with self.subTest(size=size):
                truth = torch.zeros(1, 1, size, size)
                valid = torch.ones_like(truth, dtype=torch.bool)
                camera = centered(size, size, 50.0)
                pred = truth.clone()
                pred[:, :, :, 1::2] = 0.03
                rays = camera_rays(camera, size, size)
                full = (1.0 - normals(pred.exp() * rays)[:, 2]).mean()
                value = normal_loss(pred, truth, valid, camera)
                self.assertGreater(full.item(), 0.1)
                torch.testing.assert_close(value, full / count, atol=1.0e-6, rtol=1.0e-5)

    def test_off_center_intrinsics(self):
        h, w, focal = 64, 32, 48.0
        K = torch.tensor([[48.0, 0.0, 16.0],
                          [0.0, 48.0, 63.0],
                          [0.0, 0.0, 1.0]])
        # Plane X + (0.12 + cx/fx) Z = 1 in the calibrated camera.
        u = torch.arange(w, dtype=torch.float32)
        depth = (1.0 / (0.12 + u / focal)).expand(1, h, w).contiguous()
        base, x, mix = scene(depth, depth, focal)
        target, _, camera = labels(base, x, mix, depth, depth, 1, K=K)
        _, _, fallback = labels(base, x, mix, depth, depth, 1)
        _, truth, valid = stored_depths(target)
        torch.testing.assert_close(camera, torch.tensor([[48.0, 48.0, 16.0, 63.0]]))
        torch.testing.assert_close(fallback, centered(h, w, focal))

        rays = camera_rays(camera, h, w)
        actual = normals(depth[:, None] * rays)
        expected = F.normalize(torch.tensor([1.0, 0.0, 0.12 + 16 / 48]), dim=0)
        torch.testing.assert_close(
            actual, expected[None, :, None, None].expand_as(actual),
            atol=5.0e-5, rtol=1.0e-5,
        )
        _, _, calibrated_band, calibrated_good = geometry(truth, valid, camera)
        _, _, fallback_band, fallback_good = geometry(truth, valid, fallback)
        self.assertTrue(calibrated_band[:, :, :8, :2].all())
        self.assertFalse(fallback_band[:, :, :8, :2].any())
        self.assertTrue(calibrated_good.any())
        self.assertTrue(fallback_good.any())

        # This corner is grazing only with the calibrated principal point.
        pred = truth.clone()
        pred[:, :, :8, :2] -= 1.0
        self.assertLess(normal_loss(pred, truth, valid, camera).item(), 1.0e-6)
        self.assertGreater(normal_loss(pred, truth, valid, fallback).item(), 1.0e-3)
        _, _, calibrated_scales = surface_geometry(truth, valid, camera)
        _, _, fallback_scales = surface_geometry(truth, valid, fallback)
        self.assertEqual(gradient(pred - truth, calibrated_scales).item(), 0.0)
        self.assertGreater(gradient(pred - truth, fallback_scales).item(), 0.0)

    def test_backbone_cameras(self):
        n, h, w = 2, 32, 48
        raw = torch.ones(n, h, w)
        base, _, _ = scene(raw, raw, 500.12345)
        camera = camera_parameters(base)
        self.assertTrue(torch.equal(camera[:, 0], base["focal_px"].expand(n)))
        self.assertTrue(torch.equal(camera[:, 1], base["focal_px"].expand(n)))
        self.assertTrue((camera[:, 2] == 24.0).all())
        self.assertTrue((camera[:, 3] == 16.0).all())

        del base["focal_px"]
        pose = torch.zeros(1, n, 9)
        pose[0, :, 7] = torch.tensor([0.6, 0.8])
        pose[0, :, 8] = torch.tensor([1.0, 1.2])
        base["pose_enc"] = pose
        camera = camera_parameters(base)
        torch.testing.assert_close(camera[:, 0], 24 / torch.tan(pose[0, :, 8] / 2))
        torch.testing.assert_close(camera[:, 1], 16 / torch.tan(pose[0, :, 7] / 2))
        rays = camera_rays(camera, h, w)
        torch.testing.assert_close(
            rays[:, :, 16, 24], torch.tensor([[0., 0., 1.], [0., 0., 1.]])
        )

        K = torch.tensor([
            [[500.12345, 0., 23.98765], [0., 510.54321, 15.12345], [0., 0., 1.]],
            [[490.87654, 0., 21.76543], [0., 520.34567, 14.76543], [0., 0., 1.]],
        ])
        camera = camera_parameters(base, K)
        self.assertEqual(camera.dtype, torch.float32)
        expected = torch.stack(
            [K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]], 1
        )
        self.assertTrue(torch.equal(camera, expected))
        rays = camera_rays(camera, h, w)
        torch.testing.assert_close(rays[:, 0, 7, 9], (9 - K[:, 0, 2]) / K[:, 0, 0])
        torch.testing.assert_close(rays[:, 1, 7, 9], (7 - K[:, 1, 2]) / K[:, 1, 1])

    def test_picked_candidate_gradient(self):
        h = w = 32
        depth = plane(h, w, 200.0, 75)
        base, x, mix = scene(depth, depth, 200.0)
        target, _, camera = labels(base, x, mix, depth, depth, 1)
        target = target.float()
        self.assertFalse(target[:, 14:15].bool().any())
        self.assertTrue(target[:, 19:20].bool().all())

        loc = torch.zeros(1, 4, h, w)
        loc[:, 0] = -0.8
        loc[:, 1] = 0.12 * torch.sin(torch.arange(w) * 0.7)
        loc[:, 2] = 0.6
        loc[:, 3] = 0.9
        loc.requires_grad_()
        logp = torch.tensor([0.5, 0.3, 0.1, 0.1]).log().view(1, 4, 1, 1)
        logs = torch.tensor([0.3, 0.01, 0.2, 0.2]).log().view(1, 4, 1, 1)
        logp = logp.expand_as(loc).clone().requires_grad_()
        logs = logs.expand_as(loc).clone().requires_grad_()
        out = loc, logp, logs
        pick = best_index(*out)
        self.assertTrue((pick == 1).all())
        self.assertTrue((logp.argmax(1) == 0).all())

        z, truth, valid = stored_depths(target)
        applied = correction(loc[:, 1:2] * units(x))
        expected = normal_loss(z + applied, truth, valid, camera)

        # Isolate each term in turn, keeping the actual mixture pick.
        for gw, nw in ((0.0, 0.5), (5.0, 0.0)):
            with self.subTest(gradient_weight=gw, normal_weight=nw):
                with (
                    patch("omega_recipe.objective.loss", return_value=0.0),
                    patch("omega_recipe.objective.GRAD_WEIGHT", gw),
                    patch("omega_recipe.objective.NORMAL_WEIGHT", nw),
                ):
                    total, grad, normal = objective(out, target, x, camera)
                self.assertGreater(grad.item(), 0.0)
                self.assertGreater(normal.item(), 0.0)
                torch.testing.assert_close(normal, expected.detach())
                torch.testing.assert_close(total.detach(), gw * grad + nw * normal)

                dloc, dlogp, dlogs = torch.autograd.grad(total, out, allow_unused=True)
                self.assertTrue(torch.isfinite(dloc).all())
                self.assertGreater(dloc[:, 1].abs().sum().item(), 0.0)
                self.assertEqual(dloc[:, [0, 2, 3]].abs().sum().item(), 0.0)
                self.assertTrue(dlogp is None or (dlogp == 0).all())
                self.assertTrue(dlogs is None or (dlogs == 0).all())

    def test_stored_precision(self):
        h = w = 16
        focal = 500.12345
        depth = plane(h, w, focal, 25)
        raw = depth.clone()
        raw[:, :, 1::4] *= 1.0623
        base, x, mix = scene(raw, depth, focal)
        K = torch.tensor([[500.12345, 0., 8.12345],
                          [0., 499.76543, 7.98765],
                          [0., 0., 1.]])
        target, _, camera = labels(base, x, mix, depth, depth, 1, K=K)
        self.assertEqual(target.dtype, torch.float16)
        self.assertEqual(target.shape, (1, 20, h, w))
        self.assertEqual(camera.dtype, torch.float32)
        self.assertTrue(torch.equal(camera[0], K[[0, 1, 0, 1], [0, 1, 2, 2]]))

        z, truth, valid = stored_depths(target)
        self.assertTrue(valid.all())
        self.assertLess((z - raw[:, None].log()).abs().max().item(), 1.0e-6)

        # Registration samples columns divisible by four, where raw equals GT.
        # The 13x13 average covers the entire pooled 4x4 grid at each cell.
        residual = depth[:, None].log() - raw[:, None].log()
        weight = 1.0 / (1.0 + (residual / 0.18).square())
        offset = (weight * residual).sum() / weight.sum()
        expected = depth[:, None].log() - offset
        self.assertLess((truth - expected).abs().max().item(), 1.0e-6)
        rounded = z + target[:, :1].float() * units(x)
        self.assertGreater((rounded - expected).abs().max().item(), 1.0e-6)
        self.assertLess(normal_loss(expected, truth, valid, camera).item(), 1.0e-4)

        base, x, mix = scene(depth, depth, focal)
        target, _, camera = labels(base, x, mix, depth, depth, 1, K=K)
        z, truth, valid = stored_depths(target)
        self.assertLess(normal_loss(z, truth, valid, camera).item(), 1.0e-4)

    def test_teacher_truth_and_validity(self):
        depth = plane(32, 32, 200.0, 30)
        raw = depth.clone()
        raw[:, :, 1::4] *= 1.0623
        decoded = 2 * depth
        base, x, mix = scene(raw, decoded, 200.0)
        mix[:, 12, 10:14, 12:16] = 0
        target, _, camera = labels(base, x, mix, decoded, None, 1)
        z, truth, valid = stored_depths(target)
        teacher_ok = mix[:, 12:13] > 0.5
        self.assertTrue(torch.equal(valid, teacher_ok))

        # Registration recovers scale 0.5 on the untouched sampled columns.
        residual = depth[:, None].log() - raw[:, None].log()
        weight = teacher_ok.float() / (1.0 + (residual / 0.18).square())

        def average(v):
            # Each 13x13 window of 4x4 cells spans 52x52 input pixels.
            v = F.avg_pool2d(v, 52, 4, 24, count_include_pad=False)
            return F.interpolate(v, scale_factor=4, mode="bilinear", align_corners=False)

        offset = average(weight * residual) / average(weight)
        expected = depth[:, None].log() - offset
        self.assertLess((truth[valid] - expected[valid]).abs().max().item(), 1.0e-6)
        self.assertGreater((truth[valid] - z[valid]).abs().max().item(), 1.0e-3)
        self.assertLess(normal_loss(expected, truth, valid, camera).item(), 1.0e-6)

    def test_gradient_term(self):
        depth = plane(32, 32, 200.0, 20)
        base, x, mix = scene(depth, depth, 200.0)
        target, _, camera = labels(base, x, mix, depth, depth, 1)
        target = target.float()
        self.assertTrue(target[:, 14:15].bool().all())
        loc = torch.zeros(1, 4, 32, 32)
        loc[:, 0, :, 1::2] = 0.2
        logp = torch.zeros_like(loc).log_softmax(1)
        logs = torch.zeros_like(loc)
        logs[:, 0] = -4.0
        out = loc, logp, logs

        # Only horizontal stride-1 pairs differ.
        expected = torch.tensor(0.02 * (1 - 0.9 / 7.25) / 6)
        with patch("omega_recipe.objective.loss", return_value=0.0):
            total, grad, normal = objective(out, target, x, camera)
        torch.testing.assert_close(grad, expected)
        torch.testing.assert_close(total, 5.0 * expected + 0.5 * normal)

        # Four-column stripes give seven transitions at each stride.
        loc[:, 0] = 0.2 * ((torch.arange(32) // 4) % 2)
        expected = expected * (7 / 31 + 7 / 15 + 7 / 7)
        with patch("omega_recipe.objective.loss", return_value=0.0):
            total, grad, normal = objective(out, target, x, camera)
        torch.testing.assert_close(grad, expected)
        torch.testing.assert_close(total, 5.0 * expected + 0.5 * normal)

        # Vary the stored anchor independently of the hi/lo geometry.
        loc.zero_()
        target[:, :1, :, 1::2] = 0.25
        expected = torch.tensor(0.025 / 6)
        with patch("omega_recipe.objective.loss", return_value=0.0):
            _, grad, normal = objective(out, target, x, camera)
        torch.testing.assert_close(grad, expected, atol=1.0e-8, rtol=1.0e-5)
        self.assertLess(normal.item(), 1.0e-6)

        # Channel 19 gates both losses even when channel 14 is all ones.
        target[:, 19:20].zero_()
        with patch("omega_recipe.objective.loss", return_value=0.0):
            _, grad, normal = objective(out, target, x, camera)
        self.assertEqual(grad.item(), 0.0)
        self.assertEqual(normal.item(), 0.0)

    def test_gradient_empty_strides(self):
        # One horizontal pair at stride 1, none at strides 2 and 4.
        truth = torch.zeros(1, 1, 1, 2)
        valid = torch.ones_like(truth, dtype=torch.bool)
        camera = centered(1, 2, 80.0)
        _, _, scales = surface_geometry(truth, valid, camera)
        residual = torch.tensor([[[[0.0, 3.0]]]], requires_grad=True)
        value = gradient(residual, scales)
        self.assertEqual(value.item(), 1.0)
        value.backward()
        torch.testing.assert_close(
            residual.grad, torch.tensor([[[[-1.0 / 3, 1.0 / 3]]]])
        )

        valid.zero_()
        _, _, scales = surface_geometry(truth, valid, camera)
        residual = torch.full_like(truth, float("nan"), requires_grad=True)
        value = gradient(residual, scales)
        self.assertEqual(value.item(), 0.0)
        value.backward()
        self.assertTrue((residual.grad == 0).all())

    def test_gradient_recomputed_continuity(self):
        h = w = 32
        depth = plane(h, w, 200.0, 20)
        base, x, mix = scene(depth, depth, 200.0)
        target, _, camera = labels(base, x, mix, depth, depth, 1)
        _, truth, valid = stored_depths(target)
        gt = truth.exp()
        rays = camera_rays(camera, h, w)
        amplitude = 0.02 * (1 - 0.9 / 7.25)

        for blocked in (2, 4):
            with self.subTest(stride=blocked):
                offset = torch.zeros_like(truth)
                if blocked == 2:
                    offset[:, :, :, 16:] = 0.2
                else:
                    offset[:, :, 16:, :] = 0.2
                seen = []

                def continuity(gd, mask, ry):
                    st = w // gd.shape[-1]
                    seen.append(st)
                    self.assertTrue(torch.equal(gd, gt[:, :, ::st, ::st]))
                    self.assertTrue(torch.equal(mask, valid[:, :, ::st, ::st]))
                    self.assertTrue(torch.equal(ry, rays[:, :, ::st, ::st]))
                    cx, cy = pair_continuity(gd, mask, ry)
                    self.assertTrue(cx.all())
                    self.assertTrue(cy.all())
                    # Suppress the sole transition at just one coarse stride.
                    if st == blocked:
                        if st == 2:
                            cx[:, :, :, 16 // st - 1] = False
                        else:
                            cy[:, :, 16 // st - 1, :] = False
                    return cx, cy

                with (
                    patch("omega_recipe.objective.pair_continuity", side_effect=continuity),
                    patch("omega_recipe.objective.edge_band", wraps=edge_band) as band,
                ):
                    value = objective_gradient(offset, target, x, camera)

                self.assertEqual(seen, [1, 2, 4])
                band.assert_called_once()
                # One transition at each of the two remaining strides.
                other = 4 if blocked == 2 else 2
                expected = amplitude / 6 * (1 / 31 + 1 / (32 // other - 1))
                torch.testing.assert_close(
                    value, torch.tensor(expected), atol=1.0e-8, rtol=1.0e-5
                )


class ClipIntrinsicsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "clip.npz"
        self.rgb = np.zeros((2, 16, 32, 3), dtype=np.uint8)
        self.depth = np.ones((2, 16, 32), dtype=np.float32)
        self.K = np.array(
            [[500.12345, 0., 15.12345], [0., 490.76543, 7.98765], [0., 0., 1.]],
            dtype=np.float32,
        )

    def write(self, **arrays):
        np.savez(self.path, rgb=self.rgb, depth=self.depth, **arrays)

    def test_optional_intrinsics(self):
        self.write()
        rgb, depth = next(iter_clips(self.root))
        images, z, K = next(iter_clips(self.root, with_k=True))
        self.assertIsNone(K)
        self.assertTrue(torch.equal(images, rgb))
        self.assertTrue(torch.equal(z, depth))

        self.write(K=self.K)
        images, z = next(iter_clips(self.root))
        self.assertTrue(torch.equal(images, rgb))
        self.assertTrue(torch.equal(z, depth))
        _, _, K = next(iter_clips(self.root, with_k=True))
        self.assertEqual(K.shape, (2, 3, 3))
        self.assertEqual(K.dtype, torch.float32)
        self.assertTrue(K.is_contiguous())
        self.assertTrue(torch.equal(K, torch.from_numpy(self.K).expand(2, 3, 3)))

        per_frame = np.stack([self.K, self.K])
        per_frame[1, 0, 2] += 0.125
        self.write(K=per_frame)
        _, _, K = next(iter_clips(self.root, with_k=True))
        self.assertTrue(torch.equal(K, torch.from_numpy(per_frame)))

    def test_malformed_intrinsics(self):
        bad = [
            self.K[:2],
            self.K[None],
            self.K.astype(np.float64),
            np.stack([self.K, self.K, self.K]),
        ]
        for row, col, value in (
            (0, 0, 0.0),
            (1, 1, -1.0),
            (0, 2, np.nan),
            (1, 2, np.inf),
            (0, 1, 0.01),
            (1, 0, 0.01),
            (2, 0, 0.01),
            (2, 1, 0.01),
            (2, 2, 0.0),
        ):
            K = np.stack([self.K, self.K])
            K[1, row, col] = value
            bad.append(K)
        for i, K in enumerate(bad):
            with self.subTest(case=i):
                self.write(K=K)
                with self.assertRaisesRegex(ValueError, "K"):
                    next(iter_clips(self.root, with_k=True))
                with self.assertRaisesRegex(ValueError, "K"):
                    next(iter_clips(self.root))


if __name__ == "__main__":
    unittest.main()
