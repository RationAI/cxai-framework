"""CPU adapter for the pinned NSFR release's YOLOv5 checkpoint.

The historical pickle stores modules from an old YOLO installation. Map the
known layer types to inference-only implementations and restrict deserialization
to this one checkpoint. Do not install the old training stack in the library.
"""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Conv(nn.Module):
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def forward(self, x):
        out = self.cv2(self.cv1(x))
        return out + x if self.add else out


class C3(nn.Module):
    def forward(self, x):
        return self.cv3(torch.cat([self.m(self.cv1(x)), self.cv2(x)], 1))


class SPP(nn.Module):
    def forward(self, x):
        z = self.cv1(x)
        return self.cv2(torch.cat([z, *(pool(z) for pool in self.m)], 1))


class Focus(nn.Module):
    def forward(self, x):
        return self.conv(
            torch.cat([x[:, :, i::2, j::2] for j in range(2) for i in range(2)], 1)
        )


class Concat(nn.Module):
    def forward(self, x):
        return torch.cat(x, self.d)


class Detect(nn.Module):
    def forward(self, x):
        outputs = []
        for i, conv in enumerate(self.m):
            logits = conv(x[i])
            b, _, h, w = logits.shape
            scores = (
                logits.reshape(b, self.na, self.no, h, w)
                .permute(0, 1, 3, 4, 2)
                .sigmoid()
            )
            grid = torch.stack(
                torch.meshgrid(torch.arange(w), torch.arange(h), indexing="xy"), -1
            )
            scores[..., :2] = (2 * scores[..., :2] - 0.5 + grid) * self.stride[i]
            scores[..., 2:4] = (2 * scores[..., 2:4]).square() * self.anchor_grid[i]
            outputs.append(scores.reshape(b, -1, self.no))
        return torch.cat(outputs, 1)


class Model(nn.Module):
    def forward(self, x):
        results = []
        for layer in self.model:
            source = layer.f
            if source != -1:
                x = (
                    results[source]
                    if isinstance(source, int)
                    else [results[j] for j in source]
                )
            x = layer(x)
            results.append(x)
        return x


def load_detector():
    path = Path("src/weights/yolov5/best.pt")
    if (
        sha256(path.read_bytes()).hexdigest()
        != "3fd24245f2a094e89049adf3bf26fee7bd0bb75e8e7337fc15051c87e0a0e184"
    ):
        raise ValueError("Expected the NSFR e96faeb detector")
    allowed = [
        (c, "models.common." + c.__name__)
        for c in (Focus, Conv, SPP, C3, Bottleneck, Concat)
    ]
    allowed.extend(
        [
            (Model, "models.yolo.Model"),
            (Detect, "models.yolo.Detect"),
            nn.Sequential,
            nn.ModuleList,
            nn.Conv2d,
            nn.BatchNorm2d,
            nn.SiLU,
            nn.MaxPool2d,
            nn.Upsample,
            (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
            np.ndarray,
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
        ]
    )
    with torch.serialization.safe_globals(allowed):
        state = torch.load(path, map_location="cpu", weights_only=True)
    model = state["model"].float().eval()
    for module in model.modules():
        if isinstance(module, nn.Upsample):
            module.recompute_scale_factor = None
    return model


def objects(raw, limit):
    """Class-aware NMS and NSFR's normalized boxes, color, shape, existence."""
    scores, labels = raw[:, 5:].max(1)
    scores = scores * raw[:, 4]
    corners = raw[:, :2]
    half = raw[:, 2:4] / 2
    boxes = torch.cat((corners - half, corners + half), 1)
    selected = []
    for j in scores.argsort(descending=True):
        if scores[j] <= 0.25 or len(selected) == limit:
            break
        for i in selected:
            if labels[i] != labels[j]:
                continue
            overlap = (
                (
                    torch.minimum(boxes[i, 2:], boxes[j, 2:])
                    - torch.maximum(boxes[i, :2], boxes[j, :2])
                )
                .clamp(min=0)
                .prod()
            )
            union = raw[i, 2:4].prod() + raw[j, 2:4].prod() - overlap
            if overlap > 0.45 * union:
                break
        else:
            selected.append(int(j))
    rows = torch.zeros(limit, 11)
    for i, j in enumerate(selected):
        rows[i, :4] = boxes[j] / 128
        rows[i, 4 + labels[j] // 3] = rows[i, 7 + labels[j] % 3] = rows[i, 10] = scores[
            j
        ]
    return rows
