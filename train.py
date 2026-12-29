"""Train a detector of cat and dog heads.

    python3 train.py --run main        # or no-jitter, single-only, no-offset, quarter

Needs the Oxford-IIIT Pet dataset in ../datasets/oxford-pets (images/ and annotations/xmls/). Writes
weights/<run>.pt and results/training_<run>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch

from detect import boxes as B
from detect import data, metrics
from detect.model import STRIDE, Detector, detect, loss, save, to_tensor

ROOT = pathlib.Path(__file__).resolve().parent
RUNS = {
    "main": {},
    "no-jitter": {"jitter": False},          # photographs only mirrored, never cropped or relit
    "single-only": {"mosaic": 0.0},          # never shown a mosaic while training
    "no-offset": {"offsets": False},         # every centre taken to be the middle of its cell
    "quarter": {"share": 0.25},              # a quarter of the training photographs
}


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def rate(step, steps, peak, warmup=100):
    """Linear warm-up, then a cosine down to a twentieth of the peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))


def fit(model, images, things, pool, steps, rows, peak, device, rng, mosaic=0.5, jitter=False, report=None, every=250):
    """Train `model` on scenes drawn from the photographs in `pool`. `report(step)` is called now and then."""
    optimiser = torch.optim.AdamW(model.parameters(), peak, weight_decay=1e-4)
    history = []
    for step in range(steps):
        for group in optimiser.param_groups:
            group["lr"] = rate(step, steps, peak)
        pictures, truths = data.batch(images, things, pool, rows, rng, mosaic, jitter)
        wanted = [torch.from_numpy(t).to(device) for t in B.targets(truths, model.classes, images.shape[1], STRIDE)]
        model.train()
        total, parts = loss(model(to_tensor(pictures, device)), *wanted)
        optimiser.zero_grad()
        total.backward()
        optimiser.step()
        if (step + 1) % every == 0 or step + 1 == steps:
            row = {"step": step + 1, "loss": total.item(), **{k: v.item() for k, v in parts.items()}}
            if report:
                row.update(report(step + 1))
            history.append(row)
            if report:
                print("  ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=RUNS, default="main")
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--rows", type=int, default=32, help="scenes per step")
    parser.add_argument("--lr", type=float, default=2e-3)
    arguments = parser.parse_args()
    settings = {"mosaic": 0.5, "jitter": True, "offsets": True, "share": 1.0, **RUNS[arguments.run]}
    device = pick_device()
    try:
        stored = data.prepare(arguments.data)
    except FileNotFoundError as error:
        raise SystemExit(str(error))
    images, things = stored["images"], data.objects(stored)
    train, validation, _ = data.split(len(images))
    train = train[:int(round(settings["share"] * len(train)))]
    torch.manual_seed(0)
    model = Detector(len(data.CLASSES), offsets=settings["offsets"]).to(device)
    single = data.fixed_scenes(images, things, validation, 1)
    mosaics = data.fixed_scenes(images, things, validation, 4, 100, seed=1)

    def report(_):
        return {"validation_single": metrics.score(detect(model, single[0], device), single[1], model.classes)["ap5095"],
                "validation_mosaic": metrics.score(detect(model, mosaics[0], device), mosaics[1], model.classes)["ap5095"]}

    begin = time.time()
    history = fit(model, images, things, train, arguments.steps, arguments.rows, arguments.lr, device, np.random.default_rng(0),
                  settings["mosaic"], settings["jitter"], report)
    for folder in ("weights", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    save(model.cpu(), ROOT / f"weights/{arguments.run}.pt", run=arguments.run)
    record = {"run": arguments.run, "settings": settings, "photographs": int(len(train)), "steps": arguments.steps, "rows": arguments.rows,
              "parameters": sum(p.numel() for p in model.parameters()), "minutes": (time.time() - begin) / 60, "history": history}
    (ROOT / f"results/training_{arguments.run}.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
