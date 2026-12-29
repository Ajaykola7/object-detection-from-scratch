"""The figure in the README, from results/evaluation.json.

    python3 scripts/plot.py        (after evaluate.py)

It holds measurements only: the photographs themselves are not this repository's to publish.
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLUE, RED, GREY, GREEN, ORANGE = "#1a73e8", "#d93025", "#5f6368", "#188038", "#f29900"
NAMES = {"main": "As built", "no-jitter": "No cropping or relighting", "single-only": "Never shown a mosaic", "no-offset": "Centres snapped to cells",
         "quarter": "A quarter of the photographs"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    if not arguments.results.exists():
        raise SystemExit(f"{arguments.results} is missing: run `python3 train.py --run main` and then `python3 evaluate.py` first")
    results = json.loads(arguments.results.read_text())
    runs = results["runs"]
    figure, ((curves, strict), (bars, boxes)) = plt.subplots(2, 2, figsize=(13, 9.2))

    for kind, style in (("single", "-"), ("mosaic", "--")):
        for name, colour in (("cat", ORANGE), ("dog", BLUE)):
            curve = results["curves"][kind][name]
            label = f"{name} heads, {'single photographs' if kind == 'single' else 'mosaics of four'}"
            curves.plot(100 * np.array(curve["recall"]), 100 * np.array(curve["precision"]), color=colour, ls=style, lw=2, label=label)
    curves.set_xlabel("heads found (recall, %)")
    curves.set_ylabel("detections that are right (precision, %)")
    curves.set_xlim(0, 100)
    curves.set_ylim(0, 102)
    curves.set_title("Precision against recall, boxes overlapping by half or more")
    curves.legend(frameon=False, fontsize=9, loc="lower left")

    thresholds = [float(t) for t in runs["main"]["single"]["by_threshold"]]
    for run, colour in (("main", BLUE), ("no-jitter", RED)):
        if run not in runs:
            continue
        for kind, style in (("single", "-"), ("mosaic", "--")):
            strict.plot(thresholds, [100 * v for v in runs[run][kind]["by_threshold"].values()], color=colour, ls=style, marker="o", ms=4, lw=2,
                        label=f"{NAMES[run]}, {'single' if kind == 'single' else 'mosaics'}")
    strict.set_xlabel("overlap a detection needs to count")
    strict.set_ylabel("average precision (%)")
    strict.set_ylim(0, 100)
    strict.set_title("The stricter the overlap, the lower the score")
    strict.legend(frameon=False, fontsize=9, loc="lower left")

    order = [run for run in NAMES if run in runs]
    where = np.arange(len(order))[::-1]
    bars.barh(where + 0.2, [100 * runs[r]["single"]["ap5095"] for r in order], 0.4, color=BLUE, label="single photographs")
    bars.barh(where - 0.2, [100 * runs[r]["mosaic"]["ap5095"] for r in order], 0.4, color="#a8c7fa", label="mosaics of four")
    for y, run in zip(where, order):
        bars.text(100 * runs[run]["single"]["ap5095"] + 0.8, y + 0.2, f"{100 * runs[run]['single']['ap5095']:.1f}", va="center", fontsize=8.5)
        bars.text(100 * runs[run]["mosaic"]["ap5095"] + 0.8, y - 0.2, f"{100 * runs[run]['mosaic']['ap5095']:.1f}", va="center", fontsize=8.5)
    bars.set_yticks(where)
    bars.set_yticklabels([NAMES[r] for r in order], fontsize=9)
    bars.set_xlim(0, 75)
    bars.set_xlabel("average precision over overlaps 0.5 to 0.95 (%)")
    bars.set_title("One thing changed at a time")
    bars.legend(frameon=False, fontsize=9, loc="lower right")

    ways = list(results["decoding"])
    where = np.arange(len(ways))[::-1]
    boxes.barh(where, [100 * results["decoding"][w]["ap50"] for w in ways], color=[BLUE] + ["#a8c7fa"] * (len(ways) - 1))
    for y, way in zip(where, ways):
        row = results["decoding"][way]
        boxes.text(2, y, f"{100 * row['ap50']:.1f}%, {row['boxes_per_scene']:.0f} boxes a scene", va="center", fontsize=9, color="white" if way == ways[0] else "black")
    boxes.set_yticks(where)
    boxes.set_yticklabels([w.replace(", then ", ",\nthen ") for w in ways], fontsize=8.5)
    boxes.set_xlim(0, 100)
    boxes.set_xlabel("average precision at overlap 0.5, on mosaics (%)")
    boxes.set_title("Turning the output maps into boxes")

    for axis in (curves, strict, bars, boxes):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
