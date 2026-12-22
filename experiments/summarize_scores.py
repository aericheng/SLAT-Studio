#!/usr/bin/env python3
"""Summarise reference_scores/clip_scores.csv: one row and one mark per input perturbation.

    python summarize_scores.py            # prints the table, writes reference_scores/robustness_summary.png

For each of the 16 perturbations (the clean variant is 1.0 by definition and is left out) it reports the mean, minimum and maximum over the six benchmark
objects of `clip_vs_clean`: the CLIP ViT-L/14 similarity between the renders generated from the
perturbed input and the renders generated from the clean input, paired view by view (see
clip_eval.py). 1.0 means the perturbation did not change the generated 3D asset as CLIP sees it.

Needs only the CSV in this repository, plus matplotlib for the figure. It does not run TRELLIS.
"""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "reference_scores" / "clip_scores.csv"
OUT = HERE / "reference_scores" / "robustness_summary.png"
BLUE, INK, INK2, GRID = "#257de0", "#1f1f1f", "#5c5c5c", "#e4e4e4"

LABELS = {
    "downscale_32": "downscale to 32 px", "downscale_64": "downscale to 64 px",
    "downscale_128": "downscale to 128 px", "canny_edges": "Canny edge map",
    "rot90": "rotate 90 deg", "rot180": "rotate 180 deg", "hflip": "horizontal flip",
    "blur_sigma1": "Gaussian blur, sigma 1", "blur_sigma3": "Gaussian blur, sigma 3",
    "blur_sigma5": "Gaussian blur, sigma 5", "jpeg_q10": "JPEG quality 10",
    "bg_black": "black background", "bg_natural": "uniform-noise background",
    "occlusion_0.05": "black square, side 5 % of height",
    "occlusion_0.15": "black square, side 15 % of height",
    "occlusion_0.30": "black square, side 30 % of height",
}


def load():
    by = defaultdict(list)
    stems = set()
    with open(CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stems.add(row["stem"])
            if row["variant"] != "clean":       # clean vs clean is 1.0 by definition
                by[row["variant"]].append(float(row["clip_vs_clean"]))
    rows = [(v, statistics.mean(xs), min(xs), max(xs), len(xs)) for v, xs in by.items()]
    rows.sort(key=lambda r: r[1])
    return rows, len(stems)


def main():
    rows, n_obj = load()
    print(f"{len(rows)} perturbations x {n_obj} objects, clip_vs_clean (1.0 = unchanged)")
    print(f"{'variant':<16} {'mean':>6} {'min':>6} {'max':>6}")
    for v, m, lo, hi, _ in rows:
        print(f"{v:<16} {m:>6.3f} {lo:>6.3f} {hi:>6.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=130)
    ys = range(len(rows))
    for y, (v, m, lo, hi, _) in zip(ys, rows):
        ax.plot([lo, hi], [y, y], color=BLUE, linewidth=2, alpha=0.35, solid_capstyle="round", zorder=2)
        ax.plot([m], [y], "o", color=BLUE, markersize=7, zorder=3)
        ax.text(hi + 0.006, y, f"{m:.3f}", va="center", ha="left", color=INK, fontsize=8)
    ax.set_yticks(list(ys), [LABELS.get(r[0], r[0]) for r in rows])
    ax.set_xlim(0.70, 1.03)
    ax.set_xlabel("CLIP similarity to the output from the clean input (1.0 = unchanged)", color=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK, length=0)
    ax.set_title(f"TRELLIS v1 image-to-3D under input perturbations\n"
                 f"dot: mean over {n_obj} objects, line: min to max", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT, facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
