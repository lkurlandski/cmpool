"""
Summarizes the demos' results (demos/run_all.sh) as one Markdown table per demo.

Each row is a run's last record: its final test AUC and accuracy (means over targets), the test AUC
after each epoch, peak device memory in training and evaluation, mean time per training step, and
time per epoch (training plus evaluation).

Usage: python -m demos.summarize RESULTS_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean


def describe_input(record: dict) -> str:
    if record.get("crop"):
        return f"cropped to {record['crop']:,}"
    if record.get("downscale", 1) > 1:
        return f"downscaled {record['downscale']}x"
    return "full"


def main(results: Path) -> None:
    for path in sorted(results.glob("*.jsonl")):
        last: dict[str, dict] = {}
        aucs: dict[str, list[float]] = {}
        for line in path.read_text().splitlines():
            record = json.loads(line)
            last[record["name"]] = record
            if "test_mean_auc" in record:
                if record["epoch"] == 1:  # a rerun appends to the same file
                    aucs[record["name"]] = []
                aucs[record["name"]].append(record["test_mean_auc"])
        print(f"\n## {path.stem}\n")
        print(
            "| run | input | batch | tile | epochs | test AUC | accuracy | AUC by epoch "
            "| train GiB | eval GiB | s/step | min/epoch |"
        )
        print("|---" * 12 + "|")
        for name, r in last.items():
            tile = r["tile_size"] if r["method"] == "cmpool" else "-"
            if r.get("oom"):
                cells = [f"OOM (epoch {r['epoch']}, step {r['step']})"] + [""] * 7
            else:
                auc = f"{r['test_mean_auc']:.3f}" if "test_mean_auc" in r else "-"
                accuracy = (
                    f"{mean(r['test_accuracy'].values()):.3f}" if "test_accuracy" in r else "-"
                )
                curve = " ".join(f"{a:.3f}" for a in aucs.get(name, [])) or "-"
                eval_gib = f"{r['eval_peak_gib']:.1f}" if "eval_peak_gib" in r else "-"
                minutes = (r["epoch_seconds"] + r.get("eval_seconds", 0)) / 60
                epochs = f"{r['epoch']}" if "steps" not in r else f"{r['steps']} steps"
                cells = [
                    epochs,
                    auc,
                    accuracy,
                    curve,
                    f"{r['train_peak_gib']:.1f}",
                    eval_gib,
                    f"{r['step_seconds']:.2f}",
                    f"{minutes:.0f}" if "steps" not in r else "-",
                ]
            row = [name, describe_input(r), str(r["batch_size"]), str(tile), *cells]
            print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
