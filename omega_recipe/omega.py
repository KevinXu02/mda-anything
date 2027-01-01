"""Load the unmodified, separately obtained VGGT-Omega checkpoint."""

import torch


class Predictor:
    def __init__(self, checkpoint, device="cuda"):
        from vggt_omega.models import VGGTOmega

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = state.get("model", state.get("state_dict", state))
        net = VGGTOmega(autocast=torch.device(device).type == "cuda")
        net.load_state_dict(state, strict=True)
        self.model = net.to(device).eval().requires_grad_(False)
