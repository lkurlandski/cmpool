# Demos

Real-data demos of cmpool, one per number of spatial dims, plus the library benchmarks
(`benchmarks/`). Each demo trains a published architecture on a public dataset, with cmpool and
with the usual alternatives (naive: the whole input on the device; checkpoint: per-stage
activation checkpointing), and reports test AUC, peak device memory and time.

| Demo | Task | Data | Body |
|---|---|---|---|
| `genome1d` | antimicrobial resistance (5 drugs) from the whole E. coli genome, about 5 M bases | BV-BRC (8,664 genomes) | Basset conv tower |
| `mammogram2d` | malignant vs benign from the full mammogram, about 16 Mpx | CBIS-DDSM (3,032 images) | ImageNet ResNet-18 |
| `ct3d` | malignant-looking nodule from the whole chest CT, about 45 M voxels | LIDC-IDRI (769 of 1,018 scans labelled) | Kinetics 3D ResNet-18 |

Install the demos' extra dependencies with `uv sync --group demos`, and choose where the data
goes (about 42, 94 and 120 GB after conversion). From the repository root:

```
export CMPOOL_DEMOS_DIR=/path/to/space  # data in $CMPOOL_DEMOS_DIR/<demo>, results in .../results
demos/genome1d/prepare.sh               # downloads and converts; rerun after a failure
demos/mammogram2d/prepare.sh
demos/ct3d/prepare.sh
uv run --group demos python -m demos.genome1d.train --gpu 0     # one run; --help for options
uv run --group demos python -m demos.scaling --demo ct3d --gpu 0 --out DIR/ct3d.json
demos/run_all.sh 0                      # every run below, on GPU 0 (about 19 h on an L40S)
uv run --group demos python -m demos.summarize $CMPOOL_DEMOS_DIR/results
```

`scaling.py` measures peak memory and step time of every method on one sample cut to growing
sizes (`benchmarks/plot.py` draws the curves): cmpool's memory stays flat while naive's and
checkpointing's grow with the input.

## Results

<!-- Pending: the runs on one NVIDIA GH200 (96 GB). Per demo, from `demos/run_all.sh`:
     the table from `python -m demos.summarize RESULTS_DIR`, the scaling figure
     (`RESULTS_DIR/scaling/<demo>.png`), and two or three findings: cmpool's memory vs naive
     and checkpoint at full size (OOM or not), max vs attention, and the accuracy cost of the
     naive run on a cropped or downscaled input. -->

Pending.

To adapt a demo to another task, copy its `train.py`: a body (an `nn.Sequential` of stages)
and a `common.Spec`; any data in the `index.csv` layout of `common.py` works.

Each `prepare.sh` downloads the raw data, converts it to one `.npy` array per sample plus an
`index.csv` (the layout in `common.py`), and deletes the raw files; it can be rerun after a
failure and skips what is done. Licences: BV-BRC data is public; CBIS-DDSM and LIDC-IDRI are
CC BY 3.0 (cite them as their scripts say).
