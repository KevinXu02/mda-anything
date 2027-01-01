# MDA-Anything

**TL;DR** We distilled [MDA](https://biansy000.github.io/mda-site/) to make other depth models flying-point free (almost).

[Interactive comparisons and blog](https://kevinxu02.github.io/blog/four-depth-heads/) · [Weights](https://huggingface.co/KevinXu02/four-depth-heads) · [Inference](INFERENCE.md) · [Training](TRAINING.md) · [Results](RESULTS.md)

## Try it with your coding agent

MDA-Anything is an **agent-native codebase**. Replace `[MODEL]` with the model you use and paste this prompt into your agent.

```text
I want a flying-point-free version of [MODEL].
Use https://github.com/KevinXu02/mda-anything and read AGENTS.md.
If a trained head exists, run it on my images and show me the original
and refined depths side by side. Otherwise, adapt the training recipe
to my model and tell me what data and compute it needs.
```

We provide trained heads for [VGGT-Omega](https://github.com/facebookresearch/vggt-omega), [LoopMap](https://github.com/facebookresearch/loopmap) and [Depth Pro 2 H+](https://github.com/apple-aiml-research/ml-depth-pro-2). Each requires the matching original model. **A new model needs its own head.**

## Add it to an existing model

Install the add-on in the Python environment where you already run your model.

```bash
python -m pip install git+https://github.com/KevinXu02/mda-anything.git
```

After loading the model on your GPU in evaluation mode, add one call.

```python
from mda_anything import attach, detach

attach(model)
```

Keep your usual inference call. The first time you attach the add-on, it downloads the matching head from Hugging Face. You can call `detach(model)` to restore the original behavior.

| Model | Attach | Keep using |
| --- | --- | --- |
| VGGT-Omega 1B 416 | `attach(model)` | `model(images)` |
| LoopMap | `attach(mapper)` | `mapper.loop(images)` |
| Depth Pro 2 H+ | `attach(model)` | `model.infer(transform(image), f_px=f_px)` |

### Starting from scratch with LoopMap

Start with Python 3.11+ and CUDA PyTorch. Request access to [facebook/loopmap](https://huggingface.co/facebook/loopmap), then install both packages and sign in.

```bash
python -m pip install "mda-anything[loopmap] @ git+https://github.com/KevinXu02/mda-anything.git"
hf auth login
```

```python
from pathlib import Path
from loopmap import LoopMapper, load_images
from mda_anything import attach

mapper = LoopMapper.from_pretrained("facebook/loopmap", device="cuda")
attach(mapper)
images = load_images(sorted(Path("frames").glob("*.jpg")))
scene = mapper.loop(images).primary
print(scene.depth.shape, scene.points.shape)
```

[Other models, local weights and the command line](INFERENCE.md)

## Why distill a distribution?

At the edge of a bird’s beak, one pixel can contain both the bird and the water behind it. A depth estimate halfway between them puts a 3D point in empty space. That’s a flying point.

A standard depth label gives us one distance. MDA predicts several plausible depths and how likely each one is. Distilling only its most likely depth would throw away the ambiguity we want to learn.

We freeze the original model and train a **0.66M-parameter head** to predict four possible corrections to its depth. We sample from MDA’s distribution and use ground truth to keep the candidates close to real surfaces. At inference, we score all four candidates under the combined distribution and choose the highest-scoring one. The model runs without MDA.

## What to expect

The final fine-tuning runs took **45–65 minutes per model**, excluding data preparation and earlier training. The heads reduce flying points, but a thin object can still disappear or flicker when the model switches between surfaces. [See the comparisons](https://kevinxu02.github.io/blog/four-depth-heads/#hero) and [measurements, including latency](RESULTS.md).

The add-on keeps the original output format. VGGT-Omega keeps its camera and confidence predictions. LoopMap builds 3D points from the refined depth. Depth Pro 2 keeps its focal length and updates inverse depth.

For a new model, start with the [agent guide](AGENTS.md), [sample RGB-D loader](DATA.md) and [training recipe](TRAINING.md).

## Terms and credits

Original recipe code is licensed under [Apache-2.0](LICENSE). The trained heads are for **noncommercial scientific research** under [separate terms](NOTICES.md). We acknowledge Meta's VGGT-Omega, LoopMap and DINOv3 research materials, Apple's Depth Pro 2 and the [MDA](https://github.com/biansy000/MDA) teacher. The DP2 readout is a model derivative that adds depth correction to a frozen H+ decoder.

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.
