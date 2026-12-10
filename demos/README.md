# Demos

Real-data demos of cmpool, one per number of spatial dims, plus the library benchmarks
(`benchmarks/`). Each demo trains a published architecture on a public dataset, with cmpool and
with the usual alternatives (naive: the whole input on the device; checkpoint: per-stage
activation checkpointing).

| Demo | Task | Data | Body |
|---|---|---|---|
| `genome1d` | antimicrobial resistance (5 drugs) from the whole E. coli genome, about 5 M bases | BV-BRC (8,664 genomes) | Basset conv tower |
| `mammogram2d` | malignant vs benign from the full mammogram, about 16 Mpx | CBIS-DDSM (3,032 images) | ImageNet ResNet-18 |
| `ct3d` | malignant-looking nodule from the whole chest CT, about 63 M voxels | LIDC-IDRI (769 of 1,018 scans labelled) | Kinetics 3D ResNet-18 |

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
sizes.

## Results

**cmpool trains on inputs of any size in a fixed amount of GPU memory.** The other methods need
more memory as the input grows, until they run out:

![Peak GPU memory vs input size](results/memory.png)

One training step on the largest sample of each dataset:

| Input shape | Naive | Checkpointing | cmpool |
|---|---|---|---|
| 8 x 1 x 6,149,589 (genomes) | out of memory | 25.7 GiB, 4.3 s | **3.2 GiB, 1.0 s** |
| 4 x 1 x 6871 x 5251 (mammograms) | 31.6 GiB, 1.1 s | 8.4 GiB, 1.4 s | **1.3 GiB**, 3.0 s |
| 2 x 1 x 764 x 512 x 512 (CT scans) | out of memory | out of memory | **10.8 GiB, 8.1 s** |

All three methods compute the same result, so the choice is only about memory and time. Use
cmpool when the input does not fit; when checkpointing fits, it can be faster (mammograms).

Max pooling, bf16, NVIDIA L40S (45 GiB), torch 2.15. Reproduce with `demos/scaling.py` (one run
per demo) and `demos/plot.py`.

To adapt a demo to another task, copy its `train.py`: a body (an `nn.Sequential` of stages)
and a `common.Spec`; any data in the `index.csv` layout of `common.py` works.

Each `prepare.sh` downloads the raw data, converts it to one `.npy` array per sample plus an
`index.csv` (the layout in `common.py`), and deletes the raw files; it can be rerun after a
failure and skips what is done. Licences: BV-BRC data is public; CBIS-DDSM and LIDC-IDRI are
CC BY 3.0 (cite them as their scripts say).
