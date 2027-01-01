"""CPU checks for the published API. No upstream weights or network required."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from omega_recipe.adapters import readout, validate_backbone
from omega_recipe.benchmark import verify
from omega_recipe.infer import predict, predict_native
from omega_recipe.model import best_index


@dataclass
class Endpoint:
    depth: torch.Tensor
    pose_enc: torch.Tensor
    executed_steps: int


class ReadoutTest(unittest.TestCase):
    def setUp(self):
        self.rgb = torch.rand(1, 3, 16, 32)
        self.z = torch.ones(1, 16, 32)
        self.base = dict(depth=self.z[None, ..., None])
        self.features = torch.zeros(1, 371, 4, 8)
        self.head = readout("cpu").eval()

    def test_tag(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.safetensors"
            save_file({"v": self.z}, str(path), metadata={"backbone": "omega"})
            validate_backbone(path, "omega")
            with self.assertRaises(ValueError):
                validate_backbone(path, "loopmap")

    def test_density(self):
        loc = torch.tensor([0., 1., 2., 3.]).view(1, 4, 1, 1)
        logp = torch.tensor([.5, .3, .1, .1]).view_as(loc).log()
        logs = torch.tensor([.3, .01, .2, .2]).view_as(loc).log()
        self.assertEqual(best_index(loc, logp, logs).item(), 1)

    @patch("omega_recipe.infer.capture")
    def test_confidence_and_selection(self, capture):
        conf = torch.rand_like(self.z[None])
        native = dict(self.base, depth_conf=conf)
        capture.return_value = native, self.features, native
        result = predict_native(None, self.head, self.rgb)
        verify(native, result)
        self.assertIs(result["depth_conf"], conf)
        pred = predict(None, self.head, self.rgb)
        self.assertIs(pred["depth_conf"], conf)
        selected = pred["candidate_depth"].gather(1, pred["chosen"][:, None])
        self.assertTrue(torch.equal(pred["depth"], selected[:, 0]))

    @patch("omega_recipe.infer.capture")
    def test_other_backbones(self, capture):
        self.base["depth_conf"] = torch.ones_like(self.z[None])
        loop = Endpoint(self.z[None], torch.rand(1, 1, 9), 4)
        dp2 = dict(depth=self.z.clone(), inverse_depth=self.z.clone(),
                   focallength_px=torch.tensor(32.))
        dp2["depth"][0, 2, 3] = torch.inf
        dp2["inverse_depth"][0, 2, 3] = 0.
        for native in (loop, dp2):
            capture.return_value = self.base, self.features, native
            result = predict_native(None, self.head, self.rgb)
            verify(native, result)
            self.assertNotIn("depth_conf", predict(None, self.head, self.rgb))
        self.assertTrue(torch.isinf(result["depth"][0, 2, 3]))


if __name__ == "__main__":
    unittest.main()
