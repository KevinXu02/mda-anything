# Evaluation and runtime

## Depth boundaries

The comparisons use 27 ScanNet++ v2 scenes with 16 views each at 512 × 336. These scenes were reused while developing the method. Treat them as exploratory comparisons. The original and refined depths in a row use the same backbone output. There is no confidence filtering or sky relocation in this table. Depth is aligned for scoring with one positive scale per scene and method, minimizing absolute Z error. Smaller values are better.

| Model | Between surfaces (%) | Beyond surfaces (%) | Frame boundary error (mm) | AbsRel (%) |
| --- | ---: | ---: | ---: | ---: |
| VGGT-Omega | 22.00 | 4.63 | 77.80 | 4.311 |
| With head | 9.44 | 7.06 | 62.77 | 4.375 |
| LoopMap | 8.00 | 3.43 | 49.79 | 2.355 |
| With head | 3.24 | 3.81 | 40.52 | 2.396 |
| Depth Pro 2 H+ | 16.13 | 5.94 | 97.76 | 4.929 |
| With head | 13.38 | 6.29 | 84.03 | 4.917 |

At each evaluated depth jump, a predicted point within 20% of the jump distance from either reference surface counts as close to a surface. A prediction in the middle 60% falls between surfaces. A prediction beyond both outer tolerance limits counts as an overshoot. Moving to the wrong surface can still pass the first test. The MDA-style frame metric measures 3D boundary accuracy with calibrated cameras and registration. The head reduces between-surface errors in all three aggregate comparisons. Overshoots increase and thin foreground recovery remains imperfect.

Omega and LoopMap process ordered multi-view clips. DP2 uses the [centered 2× grid](INFERENCE.md) in both rows, then samples the original pixel centers. The 2× grid is an inference choice independent of training blur. These comparisons do not establish a ranking across different input protocols.

## Does Omega confidence still work?

We compared the original and adapted native dictionaries on the same 27 clips. The original confidence, cameras, images and camera/register tokens matched exactly. We ranked valid pixels by the original confidence within each scene. For this diagnostic only we applied one median GT-to-prediction scale ratio per scene and method, estimated on all valid pixels before filtering. Entries are mean scene AbsRel in percent.

| Depth | All | Highest-confidence 80% | Lowest-confidence 20% |
| --- | ---: | ---: | ---: |
| Original Omega | 4.285 | 3.684 | 6.687 |
| With head | 4.349 | 3.689 | 6.991 |

The retained group had lower mean error than the discarded group in all 27 scenes for the refined output. This supports reusing the ranking on these scenes. It does not establish calibrated uncertainty for the new depth or guarantee that a particular threshold transfers to other datasets. No confidence is synthesized for the LoopMap or DP2 interfaces.

## Latency

We timed one fixed RGB input per shape on an NVIDIA RTX PRO 6000 Blackwell Server Edition with PyTorch 2.11.0 and CUDA 12.8. Each path warmed up five times. We then alternated execution order in 30 paired trials, synchronizing CUDA before and after each call. Times are medians in milliseconds per whole call. Overhead is the difference of the unrounded medians. Inputs were already on GPU. Timings include model execution, feature extraction and depth selection where applicable. They exclude image reading, host transfers, loading weights, resizing and writing files.

| Model | Frames | Width × height | Native (ms) | With head (ms) | Extra (ms) |
| --- | ---: | --- | ---: | ---: | ---: |
| VGGT-Omega | 1 | 512 × 336 | 23.76 | 24.92 | +1.15 |
| VGGT-Omega | 16 | 512 × 336 | 184.68 | 197.24 | +12.56 |
| LoopMap | 1 | 512 × 336 | 61.06 | 62.27 | +1.21 |
| LoopMap | 16 | 512 × 336 | 1824.18 | 1836.91 | +12.73 |
| Depth Pro 2 H+ | 1 | 512 × 336 | 18.63 | 19.96 | +1.33 |
| Depth Pro 2 H+ | 16 | 512 × 336 | 168.04 | 180.68 | +12.64 |
| Depth Pro 2 H+ | 1 | 1024 × 672 | 44.41 | 48.40 | +3.99 |

The 512 × 336 timings use a single frame and one 16-view clip from the evaluation data. LoopMap runtime varies with its adaptive stopping decision. The separate 1024 × 672 DP2 example uses a synthetic image at the network resolution of the centered 2× evaluation. It excludes the cost of preparing and sampling that grid. The two lower-resolution DP2 timing rows use native input resolution. Measure again on your own hardware and inputs.

```bash
python -m omega_recipe.benchmark --backbone loopmap \
  --weights models/loopmap/model.safetensors --head heads/loopmap.safetensors \
  --input photo.jpg --size 336 512 --repeats 30
```

The command checks native output fields, shapes, dtypes and unchanged tensors before timing. It prints JSON with all paired measurements. Give multiple files after `--input` to benchmark one ordered clip.
