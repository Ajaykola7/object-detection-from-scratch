"""Photographs of pets with a box round each head, and the scenes the detector is trained and tested on.

The Oxford-IIIT Pet dataset marks the head of the cat or dog in 3,686 photographs. Almost every photograph has
one head, which would make a poor test of a detector, so scenes are also built from four photographs at half size.
"""

from __future__ import annotations

import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "datasets/oxford-pets"
SIZE = 128
CLASSES = ("cat", "dog")


def parse(text):
    """The width and height of the photograph and its boxes (class, x0, y0, x1, y1) from one annotation file."""
    width = int(re.search(r"<width>(\d+)</width>", text).group(1))
    height = int(re.search(r"<height>(\d+)</height>", text).group(1))
    boxes = []
    for found in re.findall(r"<object>(.*?)</object>", text, re.S):
        name = re.search(r"<name>(\w+)</name>", found).group(1)
        corners = [float(re.search(rf"<{key}>(\d+)</{key}>", found).group(1)) for key in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append((CLASSES.index(name), *corners))
    return width, height, boxes


def prepare(root=DATA, size=SIZE):
    """Every annotated photograph resized to size x size, with its boxes in the resized pixels. Cached beside the data."""
    root = pathlib.Path(root)
    cache = root / f"heads_{size}.npz"
    if cache.exists():
        stored = np.load(cache)
        return {key: stored[key] for key in stored.files}
    from PIL import Image

    images, rows, names = [], [], []
    for path in sorted((root / "annotations/xmls").glob("*.xml")):
        photo = root / "images" / (path.stem + ".jpg")
        if not photo.exists():
            continue
        _, _, boxes = parse(path.read_text())
        picture = Image.open(photo).convert("RGB")
        width, height = picture.size
        for label, x0, y0, x1, y1 in boxes:
            rows.append((len(images), label, x0 * size / width, y0 * size / height, x1 * size / width, y1 * size / height))
        images.append(np.asarray(picture.resize((size, size), Image.BILINEAR)))
        names.append(path.stem)
    if not images:
        raise FileNotFoundError(f"no Oxford-IIIT Pet photographs with head boxes under {root}: it should hold images/ and "
                                "annotations/xmls/ (see Run it in the README), or pass another folder with --data")
    rows = np.array(rows, np.float32)
    data = {"images": np.stack(images), "image_of": rows[:, 0].astype(np.int64), "labels": rows[:, 1].astype(np.int64),
            "boxes": rows[:, 2:], "names": np.array(names)}
    np.savez_compressed(cache, **data)
    return data


def objects(data):
    """For each photograph, the classes and the boxes of what is in it."""
    out = [(np.zeros(0, np.int64), np.zeros((0, 4), np.float32)) for _ in range(len(data["images"]))]
    for index in range(len(out)):
        mine = data["image_of"] == index
        out[index] = (data["labels"][mine], data["boxes"][mine])
    return out


def split(count, seed=0, validation=300, test=586):
    """Photographs for training, for choosing settings, and for the final scores. No photograph is in two of them."""
    order = np.random.default_rng(seed).permutation(count)
    return order[test + validation:], order[test:test + validation], order[:test]


def tile(image, boxes, flip):
    """A photograph and its boxes, mirrored left to right if asked."""
    if not flip:
        return image, boxes
    boxes = boxes.copy()
    boxes[:, [0, 2]] = image.shape[1] - boxes[:, [2, 0]]
    return image[:, ::-1], boxes


def jitter(image, labels, boxes, rng):
    """A random window of the photograph (60% to 100% of each side) stretched back to full size, with its brightness
    and contrast shifted. A box whose centre falls outside the window is dropped; the rest are cut to the window."""
    size = image.shape[0]
    width, height = rng.uniform(0.6, 1.0, 2) * size
    x0, y0 = rng.uniform(0, size - width), rng.uniform(0, size - height)
    cols = np.clip((x0 + (np.arange(size) + 0.5) * width / size).astype(int), 0, size - 1)
    rows = np.clip((y0 + (np.arange(size) + 0.5) * height / size).astype(int), 0, size - 1)
    window = image[rows][:, cols].astype(np.float32)
    window = np.clip((window - 128) * rng.uniform(0.7, 1.3) + 128 + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    moved = (boxes - np.array([x0, y0, x0, y0])) * np.array([size / width, size / height, size / width, size / height])
    centre = (moved[:, :2] + moved[:, 2:]) / 2
    keep = ((centre >= 0) & (centre < size)).all(1)
    return window, labels[keep], np.clip(moved[keep], 0, size).astype(np.float32)


def scene(images, things, picks, flips, rng=None):
    """One picture, the classes in it and their boxes.

    One pick gives the photograph itself. Four picks give a two-by-two mosaic of the photographs at half size, so a
    scene holds four heads at half the scale. With `rng` every photograph is first jittered (see `jitter`).
    """
    size = images.shape[1]
    half = size // 2
    canvas = np.empty((size, size, 3), np.uint8)
    labels, boxes = [], []
    for place, (pick, flip) in enumerate(zip(picks, flips)):
        image, mine = tile(images[pick], things[pick][1], flip)
        names = things[pick][0]
        if rng is not None:
            image, names, mine = jitter(image, names, mine, rng)
        if len(picks) == 1:
            return np.ascontiguousarray(image), names, mine
        row, col = divmod(place, 2)
        canvas[row * half:(row + 1) * half, col * half:(col + 1) * half] = image.reshape(half, 2, half, 2, 3).mean((1, 3)).round()
        labels.append(names)
        boxes.append(mine / 2 + np.array([col, row, col, row], np.float32) * half)
    return canvas, np.concatenate(labels), np.concatenate(boxes).astype(np.float32)


def batch(images, things, pool, count, rng, mosaic=0.5, jittered=False):
    """`count` scenes from the photographs in `pool`. A share `mosaic` of them are mosaics; tiles are mirrored at
    random, and jittered too if asked."""
    pictures, truths = [], []
    for _ in range(count):
        tiles = 4 if rng.random() < mosaic else 1
        picks = rng.choice(pool, tiles, replace=False)
        image, labels, boxes = scene(images, things, picks, rng.random(tiles) < 0.5, rng if jittered else None)
        pictures.append(image)
        truths.append((labels, boxes))
    return np.stack(pictures), truths


def fixed_scenes(images, things, pool, tiles, count=None, seed=0):
    """The same scenes every time: each photograph of `pool` once (tiles=1), or `count` mosaics of four (tiles=4)."""
    if tiles == 1:
        groups = [[index] for index in pool]
    else:
        rng = np.random.default_rng(seed)
        groups = [rng.choice(pool, 4, replace=False) for _ in range(count)]
    pictures, truths = [], []
    for picks in groups:
        image, labels, boxes = scene(images, things, picks, [False] * len(picks))
        pictures.append(image)
        truths.append((labels, boxes))
    return np.stack(pictures), truths
