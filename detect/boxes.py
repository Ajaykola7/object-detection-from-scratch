"""Boxes: how much two overlap, keeping the best of a crowd, and the maps a network learns to output.

A box is (x0, y0, x1, y1) in pixels. The detector is anchor-free in the manner of CenterNet (Zhou et al., 2019):
for every cell of a coarse grid it says how likely the cell holds the centre of an object of each class, how large
that object is, and where in the cell the centre lies.
"""

from __future__ import annotations

import numpy as np


def area(boxes):
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def iou(a, b):
    """Intersection over union of every box in a (n, 4) with every box in b (m, 4): an (n, m) table."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(bottom_right - top_left, 0, None).prod(2)
    union = area(a)[:, None] + area(b)[None] - shared
    return np.where(union > 0, shared / np.maximum(union, 1e-12), 0.0)


def nms(boxes, scores, threshold=0.5):
    """Non-maximum suppression: take the best box, drop every box that overlaps it by more than the threshold, repeat."""
    boxes, scores = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(int(best))
        order = rest[iou(boxes[best:best + 1], boxes[rest])[0] <= threshold]
    return np.array(keep, int)


def targets(truths, classes, size, stride):
    """What the network should output for a batch of scenes.

    heat (n, classes, g, g) is 1 at the cell holding an object's centre and falls off round it like a bell whose
    width follows the object's size; wh and offset are only read at the centre cells, which `mask` marks.
    """
    grid, count = size // stride, len(truths)
    heat = np.zeros((count, classes, grid, grid), np.float32)
    wh = np.zeros((count, 2, grid, grid), np.float32)
    offset = np.zeros((count, 2, grid, grid), np.float32)
    mask = np.zeros((count, grid, grid), np.float32)
    rows, cols = np.mgrid[0:grid, 0:grid]
    for index, (labels, boxes) in enumerate(truths):
        for label, (x0, y0, x1, y1) in zip(labels, boxes):
            cx, cy = (x0 + x1) / 2 / stride, (y0 + y1) / 2 / stride
            col, row = min(int(cx), grid - 1), min(int(cy), grid - 1)
            spread = max(0.7, 0.12 * min(x1 - x0, y1 - y0) / stride)
            bell = np.exp(-((cols - col) ** 2 + (rows - row) ** 2) / (2 * spread ** 2))
            heat[index, label] = np.maximum(heat[index, label], bell)
            wh[index, :, row, col] = (x1 - x0) / size, (y1 - y0) / size
            offset[index, :, row, col] = cx - col, cy - row
            mask[index, row, col] = 1
    return heat, wh, offset, mask


def decode(heat, wh, offset, size, stride, top=20, floor=0.05, peaks=True):
    """Boxes, scores and classes for one scene from its output maps (heat after the sigmoid).

    With `peaks` a cell counts only if no neighbour of the same class scores higher, which is what lets this kind of
    detector do without non-maximum suppression. Without it every cell is a candidate.
    """
    classes, grid, _ = heat.shape
    scores = heat
    if peaks:
        padded = np.pad(heat, ((0, 0), (1, 1), (1, 1)), constant_values=-1.0)
        highest = np.max([padded[:, dy:dy + grid, dx:dx + grid] for dy in range(3) for dx in range(3)], axis=0)
        scores = np.where(heat >= highest, heat, 0.0)
    flat = scores.reshape(-1)
    order = np.argsort(-flat, kind="stable")[:top]
    order = order[flat[order] > floor]
    label, row, col = np.unravel_index(order, heat.shape)
    cx, cy = (col + offset[0, row, col]) * stride, (row + offset[1, row, col]) * stride
    w, h = wh[0, row, col] * size, wh[1, row, col] * size
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1).reshape(-1, 4), flat[order], label


def suppress(boxes, scores, labels, threshold=0.5):
    """Non-maximum suppression within each class."""
    keep = [np.flatnonzero(labels == label)[nms(boxes[labels == label], scores[labels == label], threshold)] for label in np.unique(labels)]
    keep = np.sort(np.concatenate(keep)) if keep else np.zeros(0, int)
    return boxes[keep], scores[keep], labels[keep]
