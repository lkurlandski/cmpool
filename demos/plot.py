"""
Plots the demos' peak memory vs input size (the JSON files of demos/scaling.py) as one figure.

Run: uv run --with matplotlib python demos/plot.py RESULTS_DIR   (writes RESULTS_DIR/memory.png)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = {  # name in the JSON: label, color, marker
    "naive": ("naive", "#f47230", "s"),
    "checkpoint": ("activation checkpointing", "#00b894", "^"),
    "cmpool": ("cmpool", "#257de0", "o"),
}
DEMOS = {  # name: title, x label
    "genome1d": ("1D: E. coli genome", "million bases"),
    "mammogram2d": ("2D: mammogram", "million pixels"),
    "ct3d": ("3D: chest CT", "million voxels"),
}
GPU_GIB = 45  # NVIDIA L40S
INK = "#333333"
MUTED = "#767676"


def main(results: Path) -> None:
    fig, axes = plt.subplots(1, len(DEMOS), figsize=(10, 3.7), sharey=True)
    for ax, (demo, (title, xlabel)) in zip(axes, DEMOS.items(), strict=True):
        rows = json.loads((results / f"{demo}.json").read_text())["results"]
        for method, (label, color, marker) in METHODS.items():
            mine = [r for r in rows if r["method"] == method]
            fits = [r for r in mine if r["peak_mib"] is not None]
            x = [r["size"] / 1e6 for r in fits]
            y = [r["peak_mib"] / 1024 for r in fits]
            ax.plot(x, y, color=color, marker=marker, markersize=6, linewidth=2,
                    markeredgecolor="white", label=label, zorder=3)  # fmt: skip
            if len(fits) < len(mine):  # extend the last segment up to the GPU's memory
                x_oom = x[-1] + (GPU_GIB - y[-1]) * (x[-1] - x[-2]) / (y[-1] - y[-2])
                ax.plot([x[-1], x_oom], [y[-1], GPU_GIB], color=color, linewidth=2, linestyle=":")
                ax.plot(x_oom, GPU_GIB, color=color, marker="X", markersize=9, zorder=4,
                        markeredgecolor="white", clip_on=False)  # fmt: skip
            if method == "cmpool":
                ax.annotate(f"{y[-1]:.1f} GiB", (x[-1], y[-1]), xytext=(0, 7), ha="right",
                            textcoords="offset points", fontsize=9, color=INK)  # fmt: skip
        ax.axhline(GPU_GIB, color=MUTED, linewidth=1)
        ax.set_title(title, fontsize=11, color=INK, pad=20)
        ax.set_xlabel(xlabel, fontsize=9, color=INK)
        ax.set_xlim(left=0)
        ax.set_ylim(0, GPU_GIB)
        ax.set_yticks(range(0, GPU_GIB, 10))
        ax.grid(True, axis="y", color="#e5e5e5", linewidth=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbbbbb")
        ax.tick_params(colors=INK, labelsize=9)
        ax.annotate("GPU memory limit", (1, GPU_GIB), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8,
                    color=MUTED)  # fmt: skip
    axes[0].set_ylabel("peak GPU memory (GiB)", fontsize=9, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, marker="X", linestyle=":", markersize=8))
    fig.legend(handles, [*labels, "out of memory (extrapolated)"], loc="lower center", ncol=4,
               frameon=False, fontsize=9)  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(results / "memory.png", dpi=180)
    print(f"wrote {results / 'memory.png'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
