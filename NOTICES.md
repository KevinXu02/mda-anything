# Research materials and attribution

The authors of Four Depth Heads release their original recipe code under Apache-2.0. This code license grants no rights to the trained heads, third-party software, pretrained models or datasets. The accompanying license copies belong to their respective owners. Obtain each upstream model through its official access process. Use the heads for noncommercial scientific research only, subject to the following terms. No upstream backbone, teacher checkpoint, training image or depth label is distributed here.

## Checkpoints

- **omega.safetensors** adapts [VGGT-Omega](https://github.com/facebookresearch/vggt-omega) from Meta using the 1B 416 reproduction model. The [FAIR Noncommercial Research License v1 and Acceptable Use Policy](licenses/FAIR-NC.txt) apply.
- **loopmap.safetensors** adapts Meta's [LoopMap](https://github.com/facebookresearch/loopmap). The [same FAIR terms](licenses/FAIR-NC.txt) apply. This head was initialized from the Omega readout.
- **dp2.safetensors** is a model derivative for [Depth Pro 2 H+](https://github.com/apple-aiml-research/ml-depth-pro-2). The modification adds a learned four-component readout to the frozen depth decoder. It changes the depth estimate using decoder features, RGB and native depth. The original H+ and focal weights remain separate and unchanged. The [Apple model agreement](licenses/DepthPro2-model.txt) applies. The readout's initialization traces back to the Omega readout, so retain the [FAIR terms](licenses/FAIR-NC.txt) as well. See also the [Apple software license](licenses/DepthPro2-code.txt) and [acknowledgements including TIMM and DINOv3](licenses/DepthPro2-acknowledgements.txt).

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

We acknowledge the use of Meta's VGGT-Omega, LoopMap and DINOv3 research materials. Retain the relevant license texts and notices with any permitted redistribution. The upstream authors have not endorsed this project.

## Supervision and data

The training recipe uses [MDA](https://github.com/biansy000/MDA) and its [LogL2 checkpoint](https://huggingface.co/sy000/MDA). See the [MDA Apache-2.0 license](licenses/MDA-Apache-2.0.txt). The teacher builds on [Depth Anything 3 Giant](https://huggingface.co/depth-anything/DA3-GIANT), whose weights carry [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). No teacher parameters are required for inference.

The main training mix uses [Hypersim](https://github.com/apple-aiml-research/ml-hypersim), [Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/), [Dynamic Replica](https://dynamic-stereo.github.io/) and [TartanAir V2](https://tartanair.org/). Earlier Omega experiments also used [DL3DV](https://dl3dv-10k.github.io/DL3DV-10K/). Evaluation uses [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/). Follow each provider's own terms for access and use. The sample loader generates procedural clips locally.
