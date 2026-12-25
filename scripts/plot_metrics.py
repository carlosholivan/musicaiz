"""Draws the OA that each metric of ``musicaiz.evaluate`` loses with each damage, from the results of ``describe_metrics.py``.

    pip install -e .[plots]
    python scripts/describe_metrics.py --save chorales.json
    python scripts/describe_metrics.py path/to/POP909/*/???.mid --save pop909.json
    python scripts/plot_metrics.py chorales.json pop909.json docs/images/metrics_sensitivity.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

LEVEL = 0.3
BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DAMAGES = {
    "pitches up to an octave away": "far wrong pitches", "pitches a semitone away": "near wrong pitches",
    "bars in another order": "bars reordered",
}


def losses(file):
    data = json.loads(Path(file).read_text())
    rows = {(r["damage"], r["level"]): r for r in data["oa"]}
    damages = [d for d in dict.fromkeys(r["damage"] for r in data["oa"]) if d]
    names = data["names"]
    return names, damages, np.array([[rows["", 0.0][n][0] - rows[d, LEVEL][n][0] for d in damages] for n in names])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chorales")
    parser.add_argument("pop909")
    parser.add_argument("image")
    args = parser.parse_args()

    ramp = LinearSegmentedColormap.from_list("blues", BLUES)
    figure, axes = plt.subplots(1, 2, figsize=(12.6, 8.2), gridspec_kw={"wspace": 0.04})
    for axis, file, title in zip(axes, (args.chorales, args.pop909), ("Chorales of Bach", "POP909, pop songs")):
        names, damages, values = losses(file)
        axis.pcolormesh(np.clip(values, 0, 1), cmap=ramp, vmin=0, vmax=1, edgecolors="white", linewidth=2)
        for i, j in np.argwhere(values >= 0.05):
            axis.text(j + 0.5, i + 0.52, f"{values[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=9,
                      color="white" if values[i, j] > 0.45 else "#222")
        axis.set_xticks(np.arange(len(damages)) + 0.5, [DAMAGES.get(d, d) for d in damages], rotation=40, ha="left")
        axis.set_yticks(np.arange(len(names)) + 0.5, names if axis is axes[0] else [])
        axis.xaxis.tick_top()
        axis.tick_params(length=0, colors="#333", labelsize=10)
        axis.invert_yaxis()
        axis.set_xlabel(title, fontsize=11.5, color="#222", labelpad=10)
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.text(0.13, 1.08, f"OA that each metric loses when {LEVEL:.0%} of the notes or bars are damaged", fontsize=13,
                color="#222")
    figure.text(0.13, 1.045, "Darker means that the metric notices the damage more. Losses under .05 are not written",
                fontsize=10, color="#555")
    figure.savefig(args.image, dpi=130, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
