# RGB and depth clips

The sample loader reads a local directory of paired RGB images and depths. Use clips you have permission to train on. No dataset download, camera service or model weights are needed to check the input pipeline.

## Try the loader

Run these commands from the repository root in an environment with NumPy and PyTorch. Pick a new directory for the demo. The generator refuses to overwrite existing files.

```sh
python -m omega_recipe.sample_data demo examples/clips
python -m omega_recipe.sample_data check examples/clips
python -m unittest discover -s tests -p test_sample_data.py
```

The demo generates two four-frame clips at 336 × 512 pixels. Each contains a moving rectangle and a thin bar in front of a sloped background. Use these clips to test wiring and depth boundaries. They contain too little variation to assess reconstruction quality.

## Bring your own data

Save one `*.npz` file per clip directly under your chosen directory. The loader visits files in lexical order. Keep the same frame order in all arrays. Use consecutive views of a single scene for a multi-view model.

| Array | NumPy dtype | Shape | Meaning |
| --- | --- | --- | --- |
| `rgb` | `uint8` | `[N, H, W, 3]` | RGB, values from 0 to 255 |
| `depth` | `float32` | `[N, H, W]` | Optical-axis camera Z in meters, zero for invalid pixels |
| `K` (optional) | `float32` | `[N, 3, 3]` or `[3, 3]` | Per-frame or shared camera intrinsics in clip-grid pixels |

Use positive dimensions and make both image dimensions multiples of 16. A single image has N = 1. Start with 336 × 512 if you want to match the fixture. For larger images, check model input requirements and GPU memory before increasing the clip length.

For example, given RGB and depth arrays in the format above, write them together and check the first loaded clip.

```python
from pathlib import Path
import numpy as np
from omega_recipe.sample_data import iter_clips

root = Path("my_clips")
root.mkdir(exist_ok=True)
np.savez_compressed(root / "0001.npz", rgb=rgb, depth=depth)
images, z = next(iter_clips(root))
print(images.shape, z.shape)
```

The iterator yields contiguous CPU tensors. RGB is `torch.uint8` in `[N, 3, H, W]` order and Z is `torch.float32` in `[N, H, W]` order. Negative or nonfinite depth becomes zero. An entirely invalid clip raises an error. The loader checks shape and dtype but cannot detect mismatched timestamps, color channel order or distance units.

## Optional camera intrinsics

Use the OpenCV pinhole convention with zero skew. The center of pixel `(u, v)` is at integer column `u` and row `v`. Supply the following matrix in pixels of the stored RGB and depth grid.

```text
[fx   0  cx]
[ 0  fy  cy]
[ 0   0   1]
```

All entries must be finite, both focal lengths must be positive, and the last row must be `[0, 0, 1]`. The camera ray is `((u - cx) / fx, (v - cy) / fy, 1)`. Multiplying it by optical-axis depth gives the camera-frame point.

A single `[3, 3]` matrix applies to every frame. Supply `[N, 3, 3]` when intrinsics vary. For example, a shared camera for a 336 × 512 clip can be stored as follows.

```python
K = np.array(
    [[500.25, 0, 251.75], [0, 499.5, 169.125], [0, 0, 1]],
    dtype=np.float32,
)
np.savez_compressed(root / "0002.npz", rgb=rgb, depth=depth, K=K)
for images, z, camera in iter_clips(root, with_k=True):
    if camera is not None:
        print(camera.shape, camera.dtype)
```

`iter_clips(root)` continues to yield `(images, depth)`. With `with_k=True`, it yields `(images, depth, K)` where `K` is a contiguous CPU `torch.float32` tensor of shape `[N, 3, 3]` or `None`. Both paths validate any supplied intrinsics.

Training uses `K` for both the normal and gradient losses. When it is absent, both use the backbone focal estimate and principal point `(W/2, H/2)` in index coordinates. The student backbone and teacher retain their original inputs.

## Preserve boundaries

- Register the depth map to the RGB camera before saving. Convert source units to meters. For an undistorted pinhole camera, convert a ray distance to Z by multiplying by the Z component of the unit viewing ray.
- Apply identical crops to RGB and Z. If resampling is necessary, use nearest-neighbor depth sampling so the two sides of an occlusion stay separate.
- Update any supplied intrinsics for the crop and resize, including the principal point under the chosen pixel-center convention.
- Keep the RGB input sharp for the teacher. Let the trainer create blurred student inputs.
- Split by scene before making clips to keep neighboring frames out of validation.

For a large dataset, replace the file reader with a streaming adapter that yields the same tensors, including optional intrinsics for training. The example traverses each clip once and leaves sampling, repetition and device placement to the caller.
