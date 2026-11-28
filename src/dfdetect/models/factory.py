"""Build the three evaluated classifiers.

Spatial is EfficientNet-B0 from timm with one logit. Temporal and ring are
torchvision ResNet-18 with the final layer replaced by one logit. Pass
``pretrained=False`` in tests and CI so ImageNet weights are not downloaded.
The evaluated training run used ``pretrained=True``.
"""

from __future__ import annotations

import timm
import torch.nn as nn
from torchvision import models

from dfdetect.streams import Stream, get_stream


def build_model(stream: str | Stream, *, pretrained: bool) -> nn.Module:
    """Construct one stream on CPU. The caller moves it to the device."""
    spec = stream if isinstance(stream, Stream) else get_stream(stream)
    if spec.name == "spatial":
        return timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=1)
    return _resnet18(pretrained=pretrained)


def _resnet18(*, pretrained: bool) -> nn.Module:
    if pretrained:
        try:
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        except AttributeError:
            model = models.resnet18(pretrained=True)
    else:
        try:
            model = models.resnet18(weights=None)
        except TypeError:
            model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model
