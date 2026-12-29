"""The detector: a small convolutional network that outputs centre, size and offset maps at a quarter of the resolution."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import boxes as B

STRIDE = 4


def conv(cin, cout, stride=1, kernel=3):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Block(nn.Module):
    """Two convolutions with a shortcut round them."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.first = conv(cin, cout, stride)
        self.second = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.shortcut = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.second(self.first(x)) + self.shortcut(x))


class Detector(nn.Module):
    """Down to a sixteenth of the resolution to see a whole head, and back up to a quarter to place it."""

    def __init__(self, classes=2, width=32, offsets=True):
        super().__init__()
        self.classes, self.width, self.offsets = classes, width, offsets
        self.stem = conv(3, width, 2)
        self.down1, self.down2, self.down3 = Block(width, width, 2), Block(width, 2 * width, 2), Block(2 * width, 4 * width, 2)
        self.deep = Block(4 * width, 4 * width, 1)
        self.up2, self.up1 = conv(6 * width, 2 * width), conv(3 * width, 2 * width)
        self.neck = conv(2 * width, 2 * width)
        self.heat, self.size, self.offset = nn.Conv2d(2 * width, classes, 1), nn.Conv2d(2 * width, 2, 1), nn.Conv2d(2 * width, 2, 1)
        nn.init.constant_(self.heat.bias, -2.19)                    # start by saying "nothing here": most cells hold no centre

    def forward(self, x):
        quarter = self.down1(self.stem(x))
        eighth = self.down2(quarter)
        sixteenth = self.deep(self.down3(eighth))
        eighth = self.up2(torch.cat([F.interpolate(sixteenth, scale_factor=2.0, mode="nearest"), eighth], 1))
        quarter = self.neck(self.up1(torch.cat([F.interpolate(eighth, scale_factor=2.0, mode="nearest"), quarter], 1)))
        offset = torch.sigmoid(self.offset(quarter)) if self.offsets else torch.full_like(quarter[:, :2], 0.5)
        return self.heat(quarter), torch.sigmoid(self.size(quarter)), offset


def loss(outputs, heat, wh, offset, mask, size_weight=5.0):
    """Focal loss on the centre maps (Lin et al., 2017, in CenterNet's form) plus absolute error of size and offset at the centres."""
    logits, size, shift = outputs
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    centre = heat.eq(1).float()
    found = -((1 - p) ** 2) * torch.log(p) * centre
    elsewhere = -((1 - heat) ** 4) * (p ** 2) * torch.log(1 - p) * (1 - centre)
    count = centre.sum().clamp(min=1)
    parts = {"centre": (found.sum() + elsewhere.sum()) / count, "size": ((size - wh).abs() * mask[:, None]).sum() / count,
             "offset": ((shift - offset).abs() * mask[:, None]).sum() / count}
    return parts["centre"] + size_weight * parts["size"] + parts["offset"], parts


def to_tensor(pictures, device="cpu"):
    """uint8 pictures (n, h, w, 3) as the network wants them."""
    return torch.from_numpy(np.ascontiguousarray(pictures)).to(device).permute(0, 3, 1, 2).contiguous().float().div(255).sub(0.5)


@torch.no_grad()
def detect(model, pictures, device="cpu", rows=64, **options):
    """Detections for many scenes: for each, (boxes, scores, labels). The maps are decoded on the CPU."""
    model.eval()
    out = []
    for start in range(0, len(pictures), rows):
        logits, size, shift = model(to_tensor(pictures[start:start + rows], device))
        heat, size, shift = torch.sigmoid(logits).cpu().numpy(), size.cpu().numpy(), shift.cpu().numpy()
        out.extend(B.decode(heat[i], size[i], shift[i], pictures.shape[1], STRIDE, **options) for i in range(len(heat)))
    return out


def save(model, path, **extra):
    torch.save({"state": model.state_dict(), "classes": model.classes, "width": model.width, "offsets": model.offsets, **extra}, path)


def load(path, device="cpu"):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = Detector(stored["classes"], stored["width"], stored["offsets"])
    model.load_state_dict(stored["state"])
    return model.to(device).eval(), stored
