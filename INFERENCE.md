# Predict depth on your own images

Install the repository dependencies and the upstream package for **one** backbone. Use a CUDA GPU with bfloat16 support. Run from this repository's root. Put the matching trained readout in `heads/` and supply your own backbone weights. The readout needs only the selected backbone and RGB images at inference time.

| Backbone | Upstream source revision used here | Required upstream weights | Matching readout |
| --- | --- | --- | --- |
| VGGT-Omega | [facebookresearch/vggt-omega](https://github.com/facebookresearch/vggt-omega/tree/de91b8b96c32f5152aef61e2c75368120aaff705) | [1B 416 reproduction checkpoint](https://huggingface.co/facebook/VGGT-Omega/blob/main/vggt_omega_1b_416_reproduce.pt) | `heads/omega.safetensors` |
| LoopMap | [facebookresearch/loopmap](https://github.com/facebookresearch/loopmap/tree/c9000a8307def5920f118fdb3dc70438f164d3f6) | [model.safetensors](https://huggingface.co/facebook/loopmap) | `heads/loopmap.safetensors` |
| Depth Pro 2 H+ | [apple-aiml-research/ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2/tree/7f78bb34cf2ff725ba8a3bfafc6708b778b9ca1e) | [DepthPro2](https://huggingface.co/apple/DepthPro2) directory containing `H/config.json`, `H/model.safetensors` and `focal/model.safetensors` | `heads/dp2.safetensors` |

Check the [license notices](licenses/) and obtain access to the upstream weights separately. All three readouts share a parameter layout. The CLI checks the `backbone` tag in a safetensors readout against `--backbone` before loading the model. For local checkpoints without this tag, verify the pairing yourself.

## Run one example

Replace the sample file paths with your own. Each command processes one scene. For single-image inference pass one file after `--input`. For a clip, supply overlapping views in order. The network sees all frames together, so run unrelated photos in separate invocations.

```sh
python -m omega_recipe.infer --backbone loopmap \
  --weights models/loopmap/model.safetensors --head heads/loopmap.safetensors \
  --input photo.jpg --size 336 512 --output loopmap.npz

python -m omega_recipe.infer --backbone omega \
  --weights models/vggt_omega_1b_416_reproduce.pt --head heads/omega.safetensors \
  --input view01.jpg view02.jpg --size 336 512 --output omega.npz

python -m omega_recipe.infer --backbone dp2 \
  --weights models/DepthPro2 --head heads/dp2.safetensors \
  --input photo.jpg --output dp2.npz
```

The loader applies EXIF orientation. By default frames must have equal dimensions and are kept at their original size. `--size HEIGHT WIDTH` resizes and center-crops to the specified dimensions. Omega and LoopMap need both dimensions divisible by 16. Depth Pro 2 handles nonmultiples by padding internally and removing that padding from the saved predictions.

For a small Depth Pro 2 input, try `--size 336 512 --grid 2`. This runs the network once at twice the height and width and gathers predictions at the original pixel centers. It uses bicubic interpolation to reach dimensions 2H−1 and 2W−1, repeats the last row and column, then keeps even coordinates. This costs extra memory. The default `--grid 1` skips this step.

## Keep the upstream output format

Use `predict_native` when downstream code already reads the original model output. Pass one ordered RGB clip as floating-point values in [0, 1], shaped N × 3 × H × W. The wrapper uses the input resolution and runs the frozen model once.

```python
from pathlib import Path

from omega_recipe.frozen import load_model, readout
from omega_recipe.infer import load_rgb, predict_native

model = load_model("loopmap", Path("models/loopmap/model.safetensors"))
head = readout("cuda", Path("heads/loopmap.safetensors")).eval()
rgb = load_rgb([Path("photo.jpg")], size=(336, 512)).cuda()
out = predict_native(model, head, rgb)
print(out.depth.shape, out.stop_steps)
```

LoopMap returns its original output dataclass with the endpoint depth replaced. Omega returns its original dictionary with the refined `depth` and the backbone's unchanged `depth_conf`. Depth Pro 2 returns the dictionary from `infer` with updated `depth` and focal-normalized `inverse_depth`. Infinite sky stays infinite. Camera fields are unchanged in all three cases. To inspect the original result directly, `capture(model, rgb)` in `omega_recipe.frozen` returns it as its third item.

## Read the CLI result

```python
import numpy as np

with np.load("loopmap.npz", allow_pickle=False) as pred:
    first_frame = pred["depth"][0]
    print(pred["files"][0], first_frame.shape)
    selected = np.take_along_axis(
        pred["candidate_depth"], pred["chosen"][:, None], axis=1
    )[:, 0]
    np.testing.assert_array_equal(selected, pred["depth"])
```

N is the number of images. H and W are the image dimensions after the optional crop. Depth is optical-axis Z in the backbone's coordinate system. No per-scene calibration or filtering is applied. Omega and LoopMap can have an arbitrary scene scale. Depth Pro 2 reports depth in meters using its estimated focal length.

| Key | Shape | Meaning |
| --- | --- | --- |
| `files` | N | Input filenames in argument order |
| `depth`, `raw_depth` | N × H × W | Selected depth and the backbone depth used as the correction baseline |
| `candidate_depth`, `candidate_prob` | N × 4 × H × W | Four corrected depths and component masses |
| `sigma_log_depth` | N × 4 × H × W | Component widths in log-depth units before applying the continuous correction |
| `chosen` | N × H × W | Index of the selected component, 0–3 |
| `pose_enc` | 1 × N × 9 | Original camera encoding for Omega or LoopMap |
| `depth_conf` | 1 × N × H × W | Omega's original confidence, retained without recalibration |
| `focal_px` | scalar | Depth Pro 2 focal length in pixels at the saved resolution |
| `native_depth` | N × H × W | Uncapped Depth Pro 2 depth, including possible infinite sky values |

For Depth Pro 2 the correction baseline caps depth at 1,000 m. The decoder evaluates the full mixture density at each candidate's mean in normalized log-depth coordinates. A narrow component can win even when another component has more probability mass. The chosen index selects one corrected depth per pixel.
