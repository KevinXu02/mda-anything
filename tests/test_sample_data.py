import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from omega_recipe.sample_data import iter_clips, write_demo


class SampleDataTest(unittest.TestCase):
    def test_demo(self):
        with TemporaryDirectory() as root:
            write_demo(root)
            clips = list(iter_clips(root))
            self.assertEqual(len(clips), 2)
            rgb, depth = clips[0]
            self.assertEqual(tuple(rgb.shape), (4, 3, 336, 512))
            self.assertEqual(tuple(depth.shape), (4, 336, 512))
            self.assertEqual((rgb.dtype, depth.dtype), (torch.uint8, torch.float32))
            self.assertEqual(rgb[0, :, 176, 180].tolist(), [236, 130, 64])
            self.assertEqual(depth[0, 176, 180].item(), 1.5)
            self.assertEqual(clips[1][1][0, 176, 275].item(), 2.5)
            with self.assertRaises(FileExistsError):
                write_demo(root)

    def test_invalid_depth(self):
        with TemporaryDirectory() as root:
            rgb = np.zeros((1, 16, 16, 3), dtype=np.uint8)
            z = np.ones((1, 16, 16), dtype=np.float32)
            z[0, 0, :4] = [np.nan, np.inf, -1, 0]
            np.savez(Path(root) / "clip.npz", rgb=rgb, depth=z)
            _, depth = next(iter_clips(root))
            self.assertEqual(depth[0, 0, :5].tolist(), [0, 0, 0, 0, 1])

    def test_malformed_clips(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                next(iter_clips(root))
            rgb = np.zeros((1, 16, 16, 3), dtype=np.uint8)
            z = np.ones((1, 16, 16), dtype=np.float32)
            for image, depth in [
                (rgb[:, :-1], z[:, :-1]),
                (rgb, z[:, :-1]),
                (rgb.astype(np.float32), z),
                (rgb, z.astype(np.uint16)),
                (rgb, z * 0),
            ]:
                np.savez(Path(root) / "clip.npz", rgb=image, depth=depth)
                with self.assertRaises(ValueError):
                    next(iter_clips(root))
