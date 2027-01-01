# Training the four-component readout

Start from a released head and tune it on your own RGB-D clips. The frozen student backbone provides the reference depth and decoder features. A frozen [MDA](https://github.com/biansy000/MDA) teacher provides a distribution from the sharp RGB input. Only the 664,000 readout parameters are optimized.

## Set up

Install the dependencies and original weights for your chosen student as described in [INFERENCE.md](INFERENCE.md). Training also needs a CUDA GPU with BF16 support and enough memory to hold both the backbone and MDA. Install the runtime dependencies of the [MDA checkout](https://github.com/biansy000/MDA/tree/69334f6551584c2765e6e5c58d1fdb3c4fe42ca3). Download its original [LogL2 checkpoint](https://huggingface.co/sy000/MDA) separately. Follow its terms of use. The training loader verifies the checkpoint SHA-256 before calling the upstream loader.

Run these commands from this repository's root. Replace the two local weight paths with the actual paths on your machine.

```sh
git clone https://github.com/biansy000/MDA.git ../MDA
git -C ../MDA checkout 69334f6551584c2765e6e5c58d1fdb3c4fe42ca3
export MDA_ROOT="$PWD/../MDA"
export MDA_CKPT=/path/to/DA3_MOG_Sky_LogL2.ckpt
export STUDENT=/path/to/loopmap/model.safetensors
```

## Try two updates

Create the [procedural clips](DATA.md) once. Use the matching head under `heads/` from the release. The two-step run checks that inputs, teacher, gradients and export work together.

```sh
python -m omega_recipe.sample_data demo examples/clips
python -m omega_recipe.train --backbone loopmap --weights "$STUDENT" \
  --initial heads/loopmap.safetensors --data examples/clips \
  --output runs/loopmap-demo --steps 2
```

To fine-tune, replace `examples/clips` with your clip directory. Set `--backbone` to `omega`, `loopmap` or `dp2`. Change both the student path and the head to match. For DP2 the student path is the directory containing `H/` and `focal/`. Use a new output directory per run. A head can also be initialized randomly by omitting `--initial`.

Each update uses one clip. Files are revisited in lexical order. Shuffle clip order when preparing a large collection. Use `--steps` to set a full one-cycle schedule or `--stop-at` to stop at a prefix of that schedule. The trainer exports `step-N.safetensors` every 500 steps by default and at the final step. `last.safetensors` is the final head. Loading a head starts a new optimizer and schedule.

## Checkpoint provenance

| Student | Initial readout | Schedule length | Released update | Edge multiplier |
| --- | --- | ---: | ---: | ---: |
| VGGT Omega | Earlier Omega readout | 14,688 | 6,048 | 1 |
| LoopMap | Released Omega | 14,688 | 11,520 | 1 |
| Depth Pro 2 H+ | Earlier DP2 readout | 7,000 | 7,000 | 2 |

For cross-backbone transfer, pass `--initial heads/omega.safetensors --transfer-omega`. This zeros only the first 256 input channels of the stem because the decoder feature bases differ. The RGB and geometry channels transfer intact. Never request this reset for same-backbone continuation.

DP2 used two stages. The first transferred the Omega readout with standard edge weights. The second continued the **complete** first-stage head at step 3,156 with twice the weight on valid edges. Use the following commands to follow this schedule with your own data. Set `DP2` and `CLIPS` to the backbone directory and clip directory.

```sh
python -m omega_recipe.train --backbone dp2 --weights "$DP2" --data "$CLIPS" \
  --initial heads/omega.safetensors --transfer-omega --dp2-warmup \
  --stop-at 3156 --output runs/dp2-first
python -m omega_recipe.train --backbone dp2 --weights "$DP2" --data "$CLIPS" \
  --initial runs/dp2-first/last.safetensors --output runs/dp2-final
```

The reference optimizer was AdamW with weight decay 0.02, peak learning rate 0.00012, 6% warmup and gradient norm clipping at 1. The seed was 18432. Omega and LoopMap used 512 × 336 RGB, 16-view groups, three shuffles of cached features per block and a global batch of 32 images. DP2 split updates evenly between full-frame windows and native-scale crops with variable batch sizes, averaging about 21 images per update. The source mixture by valid frame was 50.58% Hypersim, 17.47% Virtual KITTI 2, 6.94% Dynamic Replica and 25.01% TartanAir V2.

**Scope of this trainer.** The portable example uses a single GPU, pre-windowed clips and the native focal estimator. It samples blur per clip with probabilities 50% original, 20% 2× and 30% 4×. The reference jobs balanced those shares by valid frame count within each source and used known focal lengths for some DP2 training clips. This example omits distributed feature caching, dataset-specific calibration, automatic checkpoint selection and private data manifests. It implements the final objective and transfer rules. Earlier intermediate states and exact data order are outside this release. Expect different training trajectories.

## Loss

1. Blur only the student input with area downsampling and bicubic restoration. Run the teacher on sharp RGB with a 504-pixel long side. Return its predictions to the input grid by nearest-neighbor sampling.
2. Robustly fit GT and teacher depths separately to frozen student depth with scale and shift in linear Z. Exclude jumps from these fits. Subtract a shared smooth log-depth bias. At jumps, keep teacher modes supported by the aligned center or a 3 × 3 GT extreme within 0.05 log units. Renormalize supported modes and fall back to the aligned center when none survive.
3. Combine robust negative log likelihood at the GT center (40%) and at one sampled teacher depth (60%). Coverage uses the nearest candidate to the center (65%) and to a sampled teacher mean (35%). The mixture objective is `0.18 × likelihood loss + 1.35 × coverage + 0.35 × low-weight correction penalty`. Valid interior and edge pixels have base weights 0.22 and 1 before local range weighting. The DP2 final stage doubles the edge weight. The weighted sum is divided by the total pixel weight.
4. Add `5 × gradient loss + 0.1 × normal loss` in smooth regions. These terms supervise the selected depth after continuous correction. There is no extra penalty pushing predictions outwards.

See [teacher.py](omega_recipe/teacher.py), [objective.py](omega_recipe/objective.py) and [model.py](omega_recipe/model.py) for target construction, masking and mixture scoring.
