"""Pluggable, frozen CNN backbones that produce a per-frame feature vector."""
from __future__ import annotations

from typing import Callable
import torch
from torch import nn


def _resnet(name: str) -> tuple[nn.Module, int]:
    import torchvision
    from torchvision.models import resnet18, resnet50, ResNet18_Weights, ResNet50_Weights

    if name == "resnet18":
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        dim = 512
    elif name == "resnet50":
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        dim = 2048
    else:
        raise ValueError(name)
    m.fc = nn.Identity()
    return m, dim


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_preprocess(profile: str = "centercrop") -> Callable:
    """Return a PIL.Image -> normalized 3xHxW tensor preprocessing pipeline.

    ``centercrop`` preserves the historical ImageNet ResNet-18 protocol
    (Resize(256) -> CenterCrop(224)).  ``full_frame`` keeps the whole image,
    resizing only the shorter edge to 224 so the aspect ratio is preserved.
    """
    from torchvision import transforms

    common = [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    if profile == "centercrop":
        return transforms.Compose(
            [transforms.Resize(256), transforms.CenterCrop(224), *common]
        )
    if profile == "full_frame":
        return transforms.Compose([transforms.Resize(224), *common])
    raise ValueError(
        f"Unknown preprocess profile '{profile}'. "
        "Supported: 'centercrop', 'full_frame'."
    )


def build_backbone(
    name: str = "resnet18", preprocess_profile: str = "centercrop"
) -> tuple[nn.Module, int, Callable]:
    """Return (model, feature_dim, preprocess_fn).

    preprocess_fn takes a PIL.Image and returns a normalized 3xHxW float tensor.
    ``preprocess_profile`` selects the spatial preprocessing; the default keeps
    the historical CenterCrop protocol so existing (e.g. SDD) runs are unchanged.
    """
    if name in ("resnet18", "resnet50"):
        model, dim = _resnet(name)
        preprocess = build_preprocess(preprocess_profile)
    else:
        raise ValueError(
            f"Unknown backbone '{name}'. Supported: resnet18, resnet50."
        )

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dim, preprocess
