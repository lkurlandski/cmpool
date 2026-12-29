"""
Plot benchmark results: per case, peak memory (top) and step time (bottom) vs input size.

Reads the JSON files `bench.py --out` wrote into a directory (one per case and op; several
files for one case and op are merged) and writes one PNG per case, with one column per op. If the
1D, 2D and 3D cases are all there, it also writes the README's figure, summary.png.
Axes are log scale; a method that ran out of memory gets an "OOM" mark at the GPU's memory.

Run: uv run --with matplotlib python demos/benchmarks/plot.py RESULTS_DIR [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from matplotlib.ticker import FuncFormatter
from matplotlib.ticker import NullLocator

# Categorical slots 1-3 of the reference palette, in fixed order; markers differ too.
# Checkpointing is dashed: its numbers often equal naive's, and naive shows through.
STYLE = {
    "cmpool": {"color": "#257de0", "marker": "o", "linestyle": "-", "label": "cmpool"},
    "naive": {"color": "#f47230", "marker": "s", "linestyle": "-", "label": "naive"},
    "checkpoint": {
        "color": "#00b894",
        "marker": "^",
        "linestyle": (0, (3, 3)),
        "label": "checkpointing",
    },
}
NAMES = {"cmpool": "cmpool", "naive": "naive", "checkpoint": "checkpointing"}
OPS = ["max", "topk", "mean", "attention"]
OP_TITLES = {"max": "max", "topk": "top-4", "mean": "mean", "attention": "attention"}
CASES = {
    "gated1d": ("1D: gated conv, R=S=512, 1 input channel", "input length", 1),
    "conv2d": ("2D: 4 strided convs, R=60, S=16, 3 input channels", "input side", 2),
    "conv3d": ("3D: 4 strided convs, R=60, S=16, 1 input channel", "input side", 3),
    # demos/scaling.py: sizes are input elements per sample, labelled as in 1D
    "genome1d": ("1D demo: Basset on E. coli genomes (cut)", "input bases", 1),
    "mammogram2d": ("2D demo: ResNet-18 on a mammogram (cut)", "input pixels", 1),
    "ct3d": ("3D demo: r3d_18 on a CT scan (cut)", "input voxels", 1),
}
# The README's figure. Naive's max and mean cost about the same, so only its max is drawn.
SUMMARY_CASES = {"gated1d": "1D", "conv2d": "2D", "conv3d": "3D"}
SUMMARY_SERIES = [
    ("max", "naive", {"color": "#f47230", "marker": "s", "label": "naive pooling"}),
    ("mean", "cmpool", {"color": "#00b894", "marker": "^", "label": "cmpool.Reduce (mean)"}),
    ("max", "cmpool", {"color": "#257de0", "marker": "o", "label": "cmpool.MaxPool"}),
]
INK = "#333333"
GRID = "#e5e5e5"


def size_label(size: float, ndim: int) -> str:
    if ndim == 1:
        for unit, scale in (("G", 2**30), ("M", 2**20), ("K", 2**10)):
            if size >= scale:
                return f"{size / scale:.3g}{unit}"
        return f"{size:g}"
    return f"{size:g}" + ("²" if ndim == 2 else "³")


def mib_label(mib: float, _: object = None) -> str:
    return f"{mib / 1024:g} GiB" if mib >= 1024 else f"{mib:g} MiB"


def time_label(seconds: float, _: object = None) -> str:
    return f"{seconds:g} s" if seconds >= 1 else f"{seconds * 1000:g} ms"


def load(results_dir: Path) -> tuple[dict, dict]:
    """
    Returns rows[(case, op)][method] -> sorted list of rows, and meta per case.
    """
    rows: dict = defaultdict(lambda: defaultdict(list))
    meta: dict = {}
    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text())
        args = data["meta"]["args"]
        meta[args["case"]] = data["meta"]
        for row in data["results"]:
            rows[(args["case"], args["op"])][row["method"]].append(row)
    for by_method in rows.values():
        for method_rows in by_method.values():
            method_rows.sort(key=lambda r: r["size"])
    return rows, meta


def plot_case(case: str, rows: dict, meta: dict, gpu_mib: float, out: Path) -> None:
    title, xlabel, ndim = CASES[case]
    ops = [op for op in OPS if (case, op) in rows]
    fig, axes = plt.subplots(
        2, len(ops), figsize=(max(3.6 * len(ops), 5.4), 6.2), sharex="col", squeeze=False
    )
    for j, op in enumerate(ops):
        mem_ax, time_ax = axes[0, j], axes[1, j]
        oom_at: dict = defaultdict(list)  # size -> methods that first ran out of memory there
        for method, style in STYLE.items():
            method_rows = rows[(case, op)].get(method, [])
            ok = [r for r in method_rows if r["time_s"] is not None]
            sizes = [r["size"] for r in ok]
            line = {"color": style["color"], "marker": style["marker"], "markersize": 6,
                    "linewidth": 2, "linestyle": style["linestyle"],
                    "markeredgecolor": "white", "markeredgewidth": 1.5}  # fmt: skip
            mem_ax.plot(sizes, [r["peak_mib"] for r in ok], label=style["label"], **line)
            time_ax.plot(sizes, [r["time_s"] for r in ok], **line)
            oom = [r["size"] for r in method_rows if r["oom"]]
            if oom:
                oom_at[oom[0]].append(NAMES[method])
        for size, methods in oom_at.items():
            mem_ax.plot([size], [gpu_mib], marker="x", color=INK, markersize=8,
                        markeredgewidth=2, linestyle="none")  # fmt: skip
            mem_ax.annotate("OOM: " + ", ".join(methods), (size, gpu_mib),
                            textcoords="offset points", xytext=(4, 7), ha="right",
                            fontsize=8, color=INK)  # fmt: skip
        mem_ax.axhline(gpu_mib, color="#999999", linewidth=1)
        if j == 0:
            mem_ax.annotate(f"GPU memory ({gpu_mib / 1024:.0f} GiB)", (0.02, gpu_mib),
                            xycoords=("axes fraction", "data"), textcoords="offset points",
                            xytext=(0, -11), fontsize=8, color="#666666")  # fmt: skip
        mem_ax.set_title(OP_TITLES[op], color=INK, fontsize=11)
        for ax in (mem_ax, time_ax):
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.grid(True, which="major", color=GRID, linewidth=1)
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color("#bbbbbb")
            ax.tick_params(colors=INK, labelsize=8)
        mem_ax.set_ylim(top=gpu_mib * 2.5)
        mem_ax.yaxis.set_major_locator(FixedLocator([4.0**k for k in range(2, 10)]))
        mem_ax.yaxis.set_minor_locator(NullLocator())
        mem_ax.yaxis.set_major_formatter(FuncFormatter(mib_label))
        time_ax.yaxis.set_major_formatter(FuncFormatter(time_label))
        sizes = sorted({r["size"] for rs in rows[(case, op)].values() for r in rs})
        time_ax.xaxis.set_major_locator(FixedLocator(sizes))
        time_ax.xaxis.set_minor_locator(NullLocator())
        time_ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: size_label(v, ndim)))
        time_ax.tick_params(axis="x", labelrotation=30)
        time_ax.set_xlabel(xlabel, color=INK, fontsize=9)
    axes[0, 0].set_ylabel("peak device memory", color=INK, fontsize=9)
    axes[1, 0].set_ylabel("training step time", color=INK, fontsize=9)
    args = meta["args"]
    precision = "fp32" if args["fp32"] else "bf16 autocast"
    fig.suptitle(
        f"{title}\nbatch {args['batch_size']}, {precision}, {meta['gpu']}, torch {meta['torch']}",
        color=INK, fontsize=11,
    )  # fmt: skip
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_summary(rows: dict, gpu_mib: float, out: Path) -> None:
    """
    Peak memory (top) and step time (bottom) of max and mean pooling, one column per case.
    """
    fig, axes = plt.subplots(2, len(SUMMARY_CASES), figsize=(10, 5.8), sharex="col", sharey="row")
    for j, (case, title) in enumerate(SUMMARY_CASES.items()):
        mem_ax, time_ax = axes[:, j]
        ndim = CASES[case][2]
        for op, method, style in SUMMARY_SERIES:
            method_rows = rows[(case, op)][method]
            ok = [r for r in method_rows if r["time_s"] is not None]
            sizes = [r["size"] for r in ok]
            line = {"linewidth": 2, "markersize": 7, "markeredgecolor": "white",
                    "markeredgewidth": 1.2, **style}  # fmt: skip
            mem_ax.plot(sizes, [r["peak_mib"] for r in ok], **line)
            time_ax.plot(sizes, [r["time_s"] for r in ok], **line)
            oom = [r["size"] for r in method_rows if r["oom"]]
            if oom:
                mem_ax.plot(oom[0], gpu_mib, marker="X", color=style["color"], markersize=10,
                            markeredgecolor="white", linestyle="none", zorder=4)  # fmt: skip
                mem_ax.annotate("out of memory", (oom[0], gpu_mib), textcoords="offset points",
                                xytext=(5, 8), ha="right", fontsize=9, color=INK)  # fmt: skip
        mem_ax.axhline(gpu_mib, color="#666666", linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=1)
        mem_ax.set_title(title, color=INK, fontsize=12)
        for ax in (mem_ax, time_ax):
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.grid(True, axis="y", which="major", color=GRID, linewidth=1)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#bbbbbb")
            ax.tick_params(colors=INK, labelsize=9)
        sizes = [r["size"] for r in rows[(case, "max")]["cmpool"]]
        time_ax.xaxis.set_major_locator(FixedLocator(sizes[::-2]))
        time_ax.xaxis.set_minor_locator(NullLocator())
        time_ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _, n=ndim: size_label(v, n)))
        time_ax.set_xlabel("input size", color=INK, fontsize=10)
    mem_ax, time_ax = axes[:, 0]
    mem_ax.annotate(f"GPU memory ({gpu_mib / 1024:.0f} GiB)", (0.02, gpu_mib),
                    xycoords=("axes fraction", "data"), textcoords="offset points",
                    xytext=(0, -13), fontsize=9, color="#666666")  # fmt: skip
    mem_ax.set_ylim(top=gpu_mib * 3)
    mem_ax.yaxis.set_major_locator(FixedLocator([4.0**k for k in range(3, 9)]))
    mem_ax.yaxis.set_minor_locator(NullLocator())
    mem_ax.yaxis.set_major_formatter(FuncFormatter(mib_label))
    time_ax.yaxis.set_minor_locator(NullLocator())
    time_ax.yaxis.set_major_formatter(FuncFormatter(time_label))
    mem_ax.set_ylabel("peak GPU memory", color=INK, fontsize=10)
    time_ax.set_ylabel("training step time", color=INK, fontsize=10)
    handles, labels = mem_ax.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, help="default: the results directory")
    parser.add_argument("--gpu-mib", type=float, default=46068, help="GPU memory, for OOM marks")
    args = parser.parse_args()
    rows, meta = load(args.results_dir)
    out_dir = args.out_dir or args.results_dir
    for case in CASES:
        if case in meta:
            out = out_dir / f"{case}.png"
            plot_case(case, rows, meta[case], args.gpu_mib, out)
            print(f"wrote {out}")
    if all((case, op) in rows for case in SUMMARY_CASES for op in ("max", "mean")):
        plot_summary(rows, args.gpu_mib, out_dir / "summary.png")
        print(f"wrote {out_dir / 'summary.png'}")


if __name__ == "__main__":
    main()
