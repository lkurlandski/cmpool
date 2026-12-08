# Demos

Real-data demos of cmpool, one per number of spatial dims, plus the library benchmarks
(`benchmarks/`). Each demo trains a published architecture on a public dataset, with cmpool and
with the usual alternatives (naive: the whole input on the device; checkpoint: per-stage
activation checkpointing), and reports test AUC, peak device memory and time.

| Demo | Task | Data | Body |
|---|---|---|---|
| `genome1d` | antimicrobial resistance (5 drugs) from the whole E. coli genome, about 5 M bases | BV-BRC (8,664 genomes) | Basset conv tower |
| `mammogram2d` | malignant vs benign from the full mammogram, about 16 Mpx | CBIS-DDSM (3,032 images) | ImageNet ResNet-18 |
| `ct3d` | suspicious nodule from the whole chest CT, about 45 M voxels | LIDC-IDRI (1,018 scans) | Kinetics 3D ResNet-18 |

Install the demos' extra dependencies with `uv sync --group demos`. From the repository root:

```
demos/genome1d/prepare.sh          # data, to /scratch/$USER/cmpool-demos/<demo> by default
demos/mammogram2d/prepare.sh       # (about 46, 94 and 95 GB after conversion)
demos/ct3d/prepare.sh
uv run --group demos python -m demos.genome1d.train --gpu 0     # one run; --help for options
demos/run_all.sh 0                 # every run of the experiments, on GPU 0 (about 17 h)
uv run --group demos python -m demos.summarize /scratch/$USER/cmpool-demos/results
```

Each `prepare.sh` downloads the raw data, converts it to one `.npy` array per sample plus an
`index.csv` (the layout in `common.py`), and deletes the raw files; it can be rerun after a
failure and skips what is done. Licences: BV-BRC data is public; CBIS-DDSM and LIDC-IDRI are
CC BY 3.0 (cite them as their scripts say).
