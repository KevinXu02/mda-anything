"""Exercise the public add-on without network or upstream model weights."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn

from mda_anything import attach, detach
from omega_recipe.adapters import readout


class Dense(nn.Module):
    def __init__(self, omega=False):
        super().__init__()
        self.proj = nn.Conv2d(256, 16, 1)
        self.omega = omega

    def forward(self, tokens, images):
        b, n, _, h, w = images.shape
        for _ in range(n):
            self.proj(images.new_ones(b, 256, h // 4, w // 4))
        depth = images.new_ones(b, n, h, w, 1)
        self.conf = images.new_full(depth.shape[:-1], 3.0)
        return (depth, self.conf) if self.omega else depth


class LoopMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense_head = Dense()

    def forward(self, images):
        return self.dense_head(None, images=images)


class VGGTOmega(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense_head = Dense(True)


class DepthPro2(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SimpleNamespace(reassembled_blocks=(7, 15, 23, 31))
        self.head = nn.Conv2d(256, 1, 1)

    def infer(self, x, f_px=None):
        z = torch.ones(x.shape[:-3] + x.shape[-2:])
        self.head(torch.ones(len(x) if x.ndim == 4 else 1, 256, 8, 16))
        z[..., 0, 0] = torch.inf
        f = torch.tensor(f_px)
        return dict(depth=z, inverse_depth=f / (x.shape[-1] * z), focallength_px=f)


class AddonTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "head.safetensors"
        self.x = torch.rand(1, 2, 3, 16, 32)

    def weights(self, kind):
        head = readout("cpu")
        with torch.no_grad():
            head.out[-1].weight.zero_()
            head.out[-1].bias.fill_(0.4)
        state = {k: v.contiguous() for k, v in head.state_dict().items()}
        save_file(state, self.path, metadata={"backbone": kind})
        return self.path

    def test_loopmapper_and_detach(self):
        net = LoopMap().eval()
        mapper = SimpleNamespace(loop=net, model=net)
        original = mapper.loop(self.x)
        keys = list(net.state_dict())
        with patch("mda_anything.fetch", return_value=self.weights("loopmap")) as fetch:
            self.assertIs(attach(mapper), mapper)
            attach(net)
            fetch.assert_called_once_with("loopmap")
        self.assertTrue((mapper.loop(self.x) > original).all())
        self.assertEqual(keys, list(net.state_dict()))
        self.assertIs(detach(mapper), mapper)
        torch.testing.assert_close(net(self.x), original)

    def test_confidence_and_mismatch(self):
        net = VGGTOmega().eval()
        with self.assertRaises(ValueError):
            attach(net, checkpoint=self.weights("loopmap"))
        attach(net, checkpoint=self.weights("omega"))
        depth, conf = net.dense_head(None, self.x)
        self.assertIs(conf, net.dense_head.conf)
        self.assertTrue((depth > 1).all())
        with self.assertRaisesRegex(ValueError, "one scene"):
            net.dense_head(None, self.x.expand(2, -1, -1, -1, -1))
        torch.testing.assert_close(net.dense_head(None, self.x)[0], depth)
        detach(net)
        self.assertFalse(net.dense_head.proj._forward_pre_hooks)

    def test_dp2_image_and_clip(self):
        net = DepthPro2().eval()
        dp = SimpleNamespace(_normalization=lambda device: (0., 1.))
        with patch.dict(sys.modules, {"depth_pro_2.model": dp}):
            attach(net, checkpoint=self.weights("dp2"))
        for rgb in (self.x[0, 0], self.x[0]):
            rgb = rgb[..., :13, :29]
            out = net.infer(rgb, f_px=30.)
            z = out["depth"]
            self.assertEqual(z.shape, rgb.shape[:-3] + (13, 29))
            self.assertTrue(z[..., 0, 0].isinf().all())
            self.assertTrue((z[..., 1:, :] > 1).all())
            torch.testing.assert_close(out["inverse_depth"], 30 / (29 * z))
        detach(net)
        self.assertNotIn("infer", vars(net))

    def test_unsupported_and_training(self):
        with self.assertRaises(TypeError):
            attach(nn.Identity())
        with self.assertRaises(ValueError):
            attach(LoopMap())
        dp = DepthPro2().eval()
        dp.encoder.reassembled_blocks = (1, 2, 3, 4)
        with self.assertRaises(ValueError):
            attach(dp)
