"""Image-only segmentation models; tensor-only state loading."""
from __future__ import annotations

import hashlib
from pathlib import Path
import torch
from torch import nn
from .backbone import UNet2D
from .features import INPUT_MODES, channels


class CyclicTemporalStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal1 = nn.Conv3d(2, 16, (5, 1, 1), bias=True)
        self.relu1 = nn.ReLU(inplace=False)
        self.temporal2 = nn.Conv3d(16, 16, (3, 1, 1), bias=True)
        self.relu2 = nn.ReLU(inplace=False)
        self.projection = nn.Conv2d(20, 64, 1, bias=True)

    @staticmethod
    def pad(x, n):
        return torch.cat((x[:, :, -n:], x, x[:, :, :n]), dim=2)

    def summarize(self, x):
        volume = x.reshape(x.shape[0], 2, 32, *x.shape[2:])
        learned = self.relu1(self.temporal1(self.pad(volume, 2)))
        learned = self.relu2(self.temporal2(self.pad(learned, 1))).mean(dim=2)
        return torch.cat((learned, volume.mean(dim=2), volume.std(dim=2, correction=0)), dim=1)

    def forward(self, x):
        return self.projection(self.summarize(x))


class SegmentationModel(nn.Module):
    def __init__(self, architecture="conventional", input_mode="full", in_channels=None):
        super().__init__()
        if architecture not in ("conventional", "cyclic"):
            raise ValueError("architecture must be conventional or cyclic")
        if input_mode not in INPUT_MODES or (architecture == "cyclic" and input_mode != "full"):
            raise ValueError("unsupported architecture/input mode; cyclic weights require Full")
        expected_channels = 64 if input_mode == "full" else channels(input_mode)
        if in_channels is not None and in_channels != expected_channels:
            raise ValueError("in_channels must agree with the explicit input-mode contract")
        self.architecture = architecture
        self.input_mode, self.in_channels = input_mode, expected_channels
        self.backbone = UNet2D(in_channels=expected_channels, out_channels=1, base_channels=32)
        self.stem = nn.Identity() if architecture == "conventional" else CyclicTemporalStem()

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.in_channels or min(x.shape[2:]) < 16:
            raise ValueError("input channel count must match the model; released models use H=W=80")
        return self.backbone(self.stem(x))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(weights, architecture="conventional", device="cpu", expected_sha256=None, input_mode="full"):
    if expected_sha256 is not None and sha256(weights) != expected_sha256:
        raise ValueError("weight checksum does not match the model manifest")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError("weights must contain only a nonempty tensor state dictionary")
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
            raise ValueError("weights contain unexpected metadata or nonfinite tensors")
    model = SegmentationModel(architecture, input_mode)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def configure_inference():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

