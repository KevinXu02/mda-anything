# Four Depth Heads

**[Three checkpoints on Hugging Face](https://huggingface.co/KevinXu02/four-depth-heads)** · [Inference](INFERENCE.md) · [Training](TRAINING.md) · [Data](DATA.md) · [Results and latency](RESULTS.md) · [Agent guide](AGENTS.md)

At an object boundary, a depth estimate can land in empty space between a chair and the wall behind it. This project adds a small trainable module to a frozen depth model. It predicts four possible depths, estimates how likely and how spread out each one is, then chooses the candidate where the combined density is highest. Every pixel keeps a depth.

Each head has **664,000 parameters**. You need one head, the matching upstream model and RGB images. MDA and reference depth are used only for training.

| Backbone | Head | Step | Boundary points between surfaces, before → after |
| --- | --- | ---: | ---: |
| [VGGT-Omega 1B 416 reproduction](https://huggingface.co/facebook/VGGT-Omega) | `omega` | 6,048 | 22.00% → 9.44% |
| [LoopMap](https://huggingface.co/facebook/loopmap) | `loopmap` | 11,520 | 8.00% → 3.24% |
| [Depth Pro 2 H+](https://huggingface.co/apple/DepthPro2) | `dp2` | 7,000 | 16.13% → 13.38% |

The table compares each head with its frozen model on sharp inputs from 27 ScanNet++ v2 scenes. DP2 uses a higher inference resolution on both sides. These scenes were reused during development. A point on the wrong surface can still pass this metric. [Results](RESULTS.md) also reports 3D boundary error, relative depth error, confidence filtering and runtime.

## Inference time

Median milliseconds per 512 × 336 RGB image on one RTX PRO 6000 Blackwell Server Edition. Each pair uses the same GPU-resident input and 30 trials. The DP2 timing here uses the native grid. [Full protocol, 16-frame clips and higher resolution](RESULTS.md#latency).

| Model | Native | With head | Extra |
| --- | ---: | ---: | ---: |
| VGGT-Omega | 23.76 | 24.92 | +1.15 |
| LoopMap | 61.06 | 62.27 | +1.21 |
| Depth Pro 2 H+ | 18.63 | 19.96 | +1.33 |

## Try one image

Use Python 3.11 or newer and a CUDA GPU with bfloat16 support. Install a compatible CUDA build of PyTorch and torchvision first. The tested environment used Python 3.12 and PyTorch 2.11.0 with CUDA 12.8. From this repository's root, install the recipe and one upstream package. For example, to use LoopMap:

```bash
python -m pip install -e .
git clone https://github.com/facebookresearch/loopmap.git ../loopmap
git -C ../loopmap checkout c9000a8307def5920f118fdb3dc70438f164d3f6
python -m pip install ../loopmap
python -m omega_recipe.download loopmap
```

Obtain the [original LoopMap weights](https://huggingface.co/facebook/loopmap) under their own terms. Supply their location and a local image.

```bash
python -m omega_recipe.infer --backbone loopmap \
  --weights models/loopmap/model.safetensors --head heads/loopmap.safetensors \
  --input photo.jpg --size 336 512 --output result.npz
```

```python
import numpy as np

with np.load("result.npz", allow_pickle=False) as result:
    before = result["raw_depth"][0]
    after = result["depth"][0]
    print(before.shape, after.shape)
```

See [inference examples](INFERENCE.md) for Omega, DP2, ordered clips and the output format. Download all three readouts with `python -m omega_recipe.download omega loopmap dp2`. The downloader pins a Hub revision and verifies each file against [SHA256SUMS](SHA256SUMS).

## Keep an existing downstream reader

Use [predict_native](INFERENCE.md#keep-the-upstream-output-format) for a single RGB clip at input resolution. The wrapper returns the original data structure with the refined depth. VGGT-Omega retains its original `depth_conf`, camera predictions and images. LoopMap retains its output dataclass and adaptive stopping metadata. DP2 retains the focal length and updates normalized inverse depth to agree with the new depth. Neither LoopMap nor DP2 provides a trained per-pixel depth confidence map. The four component weights describe alternatives within one pixel.

## Train on your data

```bash
python -m omega_recipe.sample_data demo examples/clips
python -m omega_recipe.sample_data check examples/clips
python -m unittest discover -s tests
```

The example generates two local clips with a thin foreground bar and a depth discontinuity. Replace these with your own [RGB-D clips](DATA.md) and follow the [training guide](TRAINING.md). The portable trainer uses one clip per update and implements the final losses and transfer rules. It omits the distributed training cache, intermediate checkpoints and original data manifests. A run on the sample clips tests the pipeline only.

## Terms and credits

Original recipe code is licensed under [Apache-2.0](LICENSE). The trained heads are for **noncommercial scientific research** under [separate terms](NOTICES.md). We acknowledge Meta's VGGT-Omega, LoopMap and DINOv3 research materials, Apple's Depth Pro 2 and the [MDA](https://github.com/biansy000/MDA) teacher. The DP2 readout is a model derivative that adds depth correction to a frozen H+ decoder.

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.
