import operator


def blur_rgb(rgb, factor):
    """Match MDA launch_blur.py. Input [N,3,H,W] torch tensor, no clipping."""
    from torch.nn import functional as F

    factor = operator.index(factor)
    if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point():
        raise ValueError("Expected floating point RGB [N,3,H,W]")
    h, w = rgb.shape[-2:]
    if factor < 1 or factor > min(h, w):
        raise ValueError("Blur factor must fall between 1 and min(H,W)")
    if factor == 1:
        return rgb
    low = F.interpolate(rgb, size=(h // factor, w // factor), mode="area")
    return F.interpolate(low, size=(h, w), mode="bicubic", align_corners=False)
