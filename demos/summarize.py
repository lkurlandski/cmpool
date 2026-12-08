"""
Summarizes the demos' results (demos/run_all.sh) as one Markdown table per demo.

Each row is a run's last record: its final test AUC (mean over targets), peak device memory in
training, mean time per training step, and time per epoch (training plus evaluation).

Usage: python -m demos.summarize RESULTS_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def describe_input(record: dict) -> str:
    if record.get("max_length"):
        return f"cropped to {record['max_length'] / 1e6:.1f} Mb"
    if record.get("downscale", 1) > 1:
        return f"downscaled {record['downscale']}x"
    return "full"


def main(results: Path) -> None:
    for path in sorted(results.glob("*.jsonl")):
        last: dict[str, dict] = {}
        for line in path.read_text().splitlines():
            record = json.loads(line)
            last[record["name"]] = record
        print(f"\n## {path.stem}\n")
        print("| run | input | batch | tile | epochs | test AUC | peak GiB | s/step | min/epoch |")
        print("|---|---|---|---|---|---|---|---|---|")
        for name, r in last.items():
            tile = r["tile_size"] if r["method"] == "cmpool" else "-"
            if r.get("oom"):
                cells = [f"OOM (epoch {r['epoch']}, step {r['step']})", "", "", "", ""]
            else:
                auc = f"{r['test_mean_auc']:.3f}" if "test_mean_auc" in r else "-"
                minutes = (r["epoch_seconds"] + r.get("eval_seconds", 0)) / 60
                epochs = f"{r['epoch']}" if "steps" not in r else f"{r['steps']} steps"
                cells = [
                    epochs,
                    auc,
                    f"{r['train_peak_gib']:.1f}",
                    f"{r['step_seconds']:.2f}",
                    f"{minutes:.0f}" if "steps" not in r else "-",
                ]
            row = [name, describe_input(r), str(r["batch_size"]), str(tile), *cells]
            print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
