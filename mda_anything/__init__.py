"""Attach a trained MDA-Anything head to a loaded model for inference."""

import math
from contextvars import ContextVar
from functools import wraps

import torch

from omega_recipe.adapters import decode, readout, validate_backbone
from omega_recipe.download import fetch
from omega_recipe.frozen import depth_features
from omega_recipe.infer import replace_depth

__all__ = ["attach", "detach"]


def _target(model):
    # LoopMapper exposes the actual LoopMap network as .model.
    net = model.model if hasattr(model, "loop") and hasattr(model, "model") else model
    for cls in type(net).__mro__:
        if cls.__name__ == "DepthPro2":
            if tuple(net.encoder.reassembled_blocks) != (7, 15, 23, 31):
                raise ValueError("The released Depth Pro 2 head requires the H+ model.")
            return net, "dp2"
        if cls.__name__ in ("LoopMap", "VGGTOmega"):
            if not hasattr(getattr(net, "dense_head", None), "proj"):
                raise ValueError("The model needs its original dense depth decoder.")
            return net, "loopmap" if cls.__name__ == "LoopMap" else "omega"
    raise TypeError("Expected a LoopMapper, LoopMap, VGGTOmega or DepthPro2 H+ model.")


def _attach_dense(net, kind, head):
    # Refine before LoopMapper constructs 3D points. The native decoder may
    # project several chunks, all belonging to one dense_head call.
    chunks = ContextVar("mda_features", default=None)

    def begin(module, args):
        if net.training:
            raise RuntimeError("MDA-Anything is for eval mode only.")
        chunks.set([])

    def collect(module, args):
        current = chunks.get()
        if current is not None:
            current.append(args[0])

    @torch.no_grad()
    def refine(module, args, kwargs, output):
        features = chunks.get()
        chunks.set(None)
        if output is None:
            return  # Preserve exceptions raised inside the upstream decoder.
        images = kwargs["images"] if "images" in kwargs else args[1]
        if images.ndim != 5 or images.shape[0] != 1:
            raise ValueError("Pass one scene at a time, with batch size 1.")
        rgb = images[0].float()
        if kind == "omega":
            depth, conf = output
        else:
            depth = output
            conf = torch.full_like(depth[..., 0], math.exp(2))
        if not features:
            raise RuntimeError("The decoder did not expose its projection features.")
        f = torch.cat(features) if len(features) > 1 else features[0]
        if f.shape != (len(rgb), 256, rgb.shape[-2] // 4, rgb.shape[-1] // 4):
            raise ValueError("Unsupported dense feature grid. Use the documented backbone.")
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            x = depth_features(depth[0, ..., 0], conf[0], f, rgb)
            refined = decode({"depth": depth}, x, head(x))["depth"].to(depth.dtype)
        return (refined, conf) if kind == "omega" else refined

    dense = net.dense_head
    handles = [
        dense.register_forward_pre_hook(begin),
        dense.proj.register_forward_pre_hook(collect),
        dense.register_forward_hook(refine, with_kwargs=True, always_call=True),
    ]

    def remove():
        for handle in handles:
            handle.remove()

    return remove


def _attach_dp2(net, head):
    from depth_pro_2.model import _normalization
    from omega_recipe.depthpro import capture_normalized

    original = net.infer
    was_local = "infer" in vars(net)

    @wraps(original)
    @torch.inference_mode()
    def infer(x, f_px=None):
        if net.training:
            raise RuntimeError("MDA-Anything is for eval mode only.")
        if not torch.is_tensor(x) or x.ndim not in (3, 4):
            raise ValueError("Expected a normalized image or clip from the DP2 transform.")
        single = x.ndim == 3
        clip = x.unsqueeze(0) if single else x
        mean, std = _normalization(clip.device)
        rgb = clip * std + mean
        base, features, native = capture_normalized(net, original, clip, rgb, f_px)
        with torch.autocast(device_type=clip.device.type, enabled=False):
            depth = decode(base, features, head(features))["depth"]
        result = replace_depth(native, depth, clip.shape[-2:])
        if single:
            for key in ("depth", "inverse_depth"):
                result[key] = result[key][0]
        return result

    net.infer = infer

    def remove():
        if was_local:
            net.infer = original
        else:
            del net.infer

    return remove


def attach(model, *, checkpoint=None):
    """Enable refinement in place and return the same eval-mode model or mapper.

    Load the matching released head from the Hub, or give a local checkpoint.
    Attach after moving the model to its inference device.
    """
    net, kind = _target(model)
    if net.training:
        raise ValueError("Call model.eval() before attach().")
    if hasattr(net, "_mda_attachment"):
        if checkpoint is not None:
            raise ValueError("Call detach() before changing the head.")
        return model
    path = fetch(kind) if checkpoint is None else checkpoint
    validate_backbone(path, kind)
    head = readout(next(net.parameters()).device, path).eval().requires_grad_(False)
    net._mda_attachment = (
        _attach_dp2(net, head) if kind == "dp2" else _attach_dense(net, kind, head)
    )
    return model


def detach(model):
    """Remove the add-on from this instance and restore native inference."""
    net, _ = _target(model)
    remove = getattr(net, "_mda_attachment", None)
    if remove is not None:
        remove()
        del net._mda_attachment
    return model
