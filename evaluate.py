"""Score every trained detector on photographs it never saw.

    python3 evaluate.py

Reads weights/*.pt for the runs in train.py. Writes results/evaluation.json: average precision on single
photographs and on mosaics of four, per class and per overlap threshold; what turning the output maps into boxes
by peaks or by non-maximum suppression changes; two baselines; and speed. Everything is scored on the CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np
import torch

from detect import boxes as B
from detect import data, metrics
from detect.model import detect, load
from train import RUNS

ROOT = pathlib.Path(__file__).resolve().parent


def summary(detections, truths, classes):
    """The numbers kept for one detector on one set of scenes."""
    scores = metrics.score(detections, truths, classes)
    overlap = metrics.best_overlap(detections, truths)
    sides = np.concatenate([np.sqrt(B.area(boxes)) for _, boxes in truths])
    small = sides < np.median(sides)
    return {"ap50": scores["ap50"], "ap5095": scores["ap5095"],
            "by_class": {data.CLASSES[c]: {"ap50": row[0.5], "ap75": row[0.75], "ap5095": float(np.mean(list(row.values())))} for c, row in scores["by_class"].items()},
            "by_threshold": {str(t): float(np.mean([scores["by_class"][c][float(t)] for c in scores["by_class"]])) for t in metrics.LOOSE_TO_STRICT},
            "mean_overlap": float(overlap.mean()), "found_at_half": float((overlap >= 0.5).mean()),
            "found_at_half_smaller": float((overlap[small] >= 0.5).mean()), "found_at_half_larger": float((overlap[~small] >= 0.5).mean()),
            "boxes_per_scene": float(np.mean([len(d[0]) for d in detections]))}


def curves(detections, truths, classes, points=150):
    """Precision against recall at an overlap of one half, per class, thinned for plotting."""
    out = {}
    for label in range(classes):
        mine = [(boxes[labels == label], scores[labels == label]) for boxes, scores, labels in detections]
        recall, precision = metrics.curve(*metrics.match(mine, [boxes[labels == label] for labels, boxes in truths], 0.5))
        keep = np.unique(np.linspace(0, len(recall) - 1, points).astype(int)) if len(recall) else []
        out[data.CLASSES[label]] = {"recall": [float(recall[k]) for k in keep], "precision": [float(precision[k]) for k in keep]}
    return out


def decoding(model, scenes, device):
    """The same output maps turned into boxes four ways."""
    pictures, truths = scenes
    out = {"peaks, the 20 best": summary(detect(model, pictures, device), truths, model.classes)}
    raw = detect(model, pictures, device, top=100, peaks=False)
    out["every cell, the 100 best"] = summary(raw, truths, model.classes)
    for threshold in (0.3, 0.5, 0.7):
        kept = [B.suppress(*found, threshold) for found in raw]
        out[f"every cell, then suppression at {threshold}"] = summary(kept, truths, model.classes)
    return out


def average_box(things, train, scenes):
    """A detector that has learned nothing but the usual place: the mean training box, called a dog, on every photograph."""
    usual = np.mean([things[i][1][0] for i in train], axis=0)
    guesses = [(usual[None], np.ones(1), np.ones(1, int)) for _ in scenes[1]]
    return summary(guesses, scenes[1], len(data.CLASSES))


def cascade(root, names, things, test, size=data.SIZE):
    """OpenCV's ready-made cat-face cascade (Viola and Jones's method) on the test photographs at full size, cats only."""
    try:
        os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")
        import cv2
    except ImportError:
        return None
    finder = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalcatface.xml"))
    detections, truths = [], []
    for index in test:
        gray = cv2.imread(str(pathlib.Path(root) / "images" / f"{names[index]}.jpg"), cv2.IMREAD_GRAYSCALE)
        found, _, weights = finder.detectMultiScale3(gray, scaleFactor=1.05, minNeighbors=1, outputRejectLevels=True)
        found = np.asarray(found, float).reshape(-1, 4)
        scale = np.array([size / gray.shape[1], size / gray.shape[0]] * 2)
        boxes = np.column_stack([found[:, 0], found[:, 1], found[:, 0] + found[:, 2], found[:, 1] + found[:, 3]]) * scale
        detections.append((boxes, np.asarray(weights, float).reshape(-1)))
        labels, true = things[index]
        truths.append(true[labels == 0])
    return {f"cat_ap{int(100 * t)}": metrics.average_precision(*metrics.match(detections, truths, t)) for t in (0.3, 0.5)}


@torch.no_grad()
def speed(model, pictures, repeats=5):
    """Photographs a second through the network and the decoding, on the CPU, one at a time and 64 at a time."""
    out = {}
    for rows in (1, 64):
        batch = pictures[:rows]
        detect(model, batch, "cpu")
        begin = time.perf_counter()
        for _ in range(repeats):
            detect(model, batch, "cpu")
        out[f"{rows} at a time"] = repeats * rows / (time.perf_counter() - begin)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    arguments = parser.parse_args()
    device = "cpu"
    if not any((ROOT / f"weights/{run}.pt").exists() for run in RUNS):
        raise SystemExit("no trained detector in weights/: run `python3 train.py --run main` first")
    try:
        stored = data.prepare(arguments.data)
    except FileNotFoundError as error:
        raise SystemExit(str(error))
    images, things = stored["images"], data.objects(stored)
    train, _, test = data.split(len(images))
    single = data.fixed_scenes(images, things, test, 1)
    mosaics = data.fixed_scenes(images, things, test, 4, 300, seed=1)
    results = {"photographs": {"train": int(len(train)), "test": int(len(test)), "mosaics": len(mosaics[1])},
               "heads": {"test_single": int(sum(len(t[0]) for t in single[1])), "test_mosaic": int(sum(len(t[0]) for t in mosaics[1]))}, "runs": {}}
    for run in RUNS:
        path = ROOT / f"weights/{run}.pt"
        if not path.exists():
            continue
        model = load(path, device)[0]
        found = {"single": detect(model, single[0], device), "mosaic": detect(model, mosaics[0], device)}
        results["runs"][run] = {"parameters": sum(p.numel() for p in model.parameters()),
                                "single": summary(found["single"], single[1], model.classes), "mosaic": summary(found["mosaic"], mosaics[1], model.classes)}
        row = results["runs"][run]
        print(f"{run}: single photographs AP50 {row['single']['ap50']:.3f}, AP50:95 {row['single']['ap5095']:.3f}; "
              f"mosaics AP50 {row['mosaic']['ap50']:.3f}, AP50:95 {row['mosaic']['ap5095']:.3f}", flush=True)
        if run == "main":
            results["curves"] = {"single": curves(found["single"], single[1], model.classes), "mosaic": curves(found["mosaic"], mosaics[1], model.classes)}
            results["decoding"] = decoding(model, mosaics, device)
            results["photographs_per_second_cpu"] = speed(model.cpu(), single[0])
            for name, row in results["decoding"].items():
                print(f"   {name}: AP50 {row['ap50']:.3f}, AP50:95 {row['ap5095']:.3f}, {row['boxes_per_scene']:.1f} boxes a scene")
    results["baselines"] = {"average box": average_box(things, train, single), "cat-face cascade": cascade(arguments.data, stored["names"], things, test)}
    print("average box:", {k: round(v, 3) for k, v in results["baselines"]["average box"].items() if isinstance(v, float)})
    print("cat-face cascade:", results["baselines"]["cat-face cascade"])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
