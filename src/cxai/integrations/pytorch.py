"""Explicit PyTorch cuts with no hooks, state changes or implicit preprocessing."""

from dataclasses import dataclass

from torch import Tensor, nn

from cxai.components.spatial import GAP
from cxai.framework import Decomposition


@dataclass(frozen=True)
class ImageFeatures:
    module: nn.Module
    channels_first: bool = True

    def __call__(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError("pass one preprocessed C × H × W image")
        if any(m.training for m in self.module.modules()):
            raise ValueError("feature extractor must remain in evaluation mode")
        out = self.module(x.unsqueeze(0))
        if out.ndim != 4 or out.shape[0] != 1:
            raise ValueError("feature extractor must return a batch of spatial fields")
        return out[0].movedim(0, -1)


def decompose(
    model: nn.Module,
    *,
    target: int,
    layer: str | None = None,
    classifier: nn.Linear | None = None,
) -> Decomposition:
    """Select one logit following global average pooling.

    Pass a torchvision ResNet with layer="layer4", or a convolutional feature
    extractor and its explicit linear classifier. Inputs are CHW, states HWD.
    The classifier parameters are fixed at decomposition time.
    """
    if any(m.training for m in model.modules()):
        raise ValueError("call model.eval() first")
    if classifier is None:
        if layer != "layer4" or not all(
            hasattr(model, n)
            for n in (
                "conv1",
                "bn1",
                "relu",
                "maxpool",
                "layer1",
                "layer2",
                "layer3",
                "layer4",
                "avgpool",
                "fc",
            )
        ):
            raise ValueError(
                "use a ResNet at layer4 or supply a feature extractor and classifier"
            )
        if not isinstance(
            model.avgpool, nn.AdaptiveAvgPool2d
        ) or model.avgpool.output_size not in (1, (1, 1)):
            raise ValueError("expected global average pooling")
        classifier = model.fc
        features = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        )
        features.training = False
    else:
        if layer is not None:
            raise ValueError(
                "supply either a named ResNet layer or explicit features and classifier"
            )
        features = model
    if (
        not isinstance(classifier, nn.Linear)
        or not 0 <= target < classifier.out_features
    ):
        raise ValueError("expected a linear classifier and a valid target index")
    weight = classifier.weight[target].detach().clone()
    bias = (
        float(classifier.bias[target].detach()) if classifier.bias is not None else 0.0
    )
    return Decomposition(ImageFeatures(features), GAP(weight, bias))
