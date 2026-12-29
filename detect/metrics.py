"""Average precision, the score detectors are judged by, written out step by step.

Detections of one class are walked through from the most to the least confident. Each is a hit if it overlaps a
not-yet-claimed true box of that class by at least the threshold, and a miss otherwise (so finding the same object
twice counts once as a hit and once as a miss). Precision and recall after each step trace a curve; average
precision is the area under it, taking at every recall the best precision reached at that recall or beyond.
"""

from __future__ import annotations

import numpy as np

from .boxes import iou

LOOSE_TO_STRICT = tuple(np.round(np.arange(0.5, 0.96, 0.05), 2))


def match(detections, truths, threshold):
    """Scores and hit-or-miss for the detections of one class over many scenes, and the number of true boxes.

    detections: for each scene (boxes, scores). truths: for each scene its true boxes.
    """
    scores, hits, total = [], [], 0
    for (boxes, score), truth in zip(detections, truths):
        total += len(truth)
        taken = np.zeros(len(truth), bool)
        overlap = iou(boxes, truth)
        for index in np.argsort(-np.asarray(score), kind="stable"):
            hit = False
            if len(truth):
                free = np.where(taken, -1.0, overlap[index])
                best = int(free.argmax())
                if free[best] >= threshold:
                    taken[best] = hit = True
            scores.append(score[index])
            hits.append(hit)
    return np.array(scores, float), np.array(hits, bool), total


def curve(scores, hits, total):
    """Recall and precision after each detection, most confident first."""
    order = np.argsort(-scores, kind="stable")
    found = np.cumsum(hits[order])
    return found / max(total, 1), found / np.arange(1, len(order) + 1)


def average_precision(scores, hits, total):
    if total == 0:
        return float("nan")
    recall, precision = curve(scores, hits, total)
    best_from_here = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    steps = np.diff(np.concatenate([[0.0], recall]))
    return float(np.sum(steps * best_from_here))


def score(detections, truths, classes, thresholds=LOOSE_TO_STRICT):
    """Average precision per class and threshold for whole scenes.

    detections: for each scene (boxes, scores, labels). truths: for each scene (labels, boxes).
    Returns {"ap": {class: {threshold: value}}, "ap50": mean over classes at 0.5, "ap": ..., "ap5095": mean over all}.
    """
    table = {}
    for label in range(classes):
        mine = [(boxes[labels == label], scores[labels == label]) for boxes, scores, labels in detections]
        true = [boxes[labels == label] for labels, boxes in truths]
        table[label] = {float(t): average_precision(*match(mine, true, t)) for t in thresholds}
    loose = float(thresholds[0])
    return {"by_class": table, "ap50": float(np.nanmean([table[c][loose] for c in table])),
            "ap5095": float(np.nanmean([[table[c][float(t)] for t in thresholds] for c in table]))}


def best_overlap(detections, truths):
    """For every true box, the overlap of the best detection of its class: 0 when it was not found at all."""
    out = []
    for (boxes, _, labels), (true_labels, true_boxes) in zip(detections, truths):
        table = iou(true_boxes, boxes)
        for index, label in enumerate(true_labels):
            same = table[index][labels == label]
            out.append(same.max() if len(same) else 0.0)
    return np.array(out)
