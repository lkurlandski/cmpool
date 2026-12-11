# Demos

The demos train published architectures on real data in 1D, 2D, and 3D. Each one compares
`cmpool` with naive pooling, which runs the body on the whole input at once, and with activation
checkpointing of each stage of the body. To measure the core operations on synthetic bodies
instead, see the [benchmarks](benchmarks/README.md).

| Demo | Task | Data | Body |
|---|---|---|---|
| `genome1d` | Resistance to 5 antibiotics from the whole E. coli genome, about 5M bases | BV-BRC, 8,664 genomes | Basset conv tower |
| `mammogram2d` | Malignant vs. benign from the full mammogram, about 16M pixels | CBIS-DDSM, 3,032 images | ImageNet ResNet-18 |
| `ct3d` | Malignant-looking nodule from the whole chest CT, about 63M voxels | LIDC-IDRI, 769 labelled scans | Kinetics 3D ResNet-18 |

## Results

`cmpool` trains on inputs of any size in a fixed amount of GPU memory. Naive pooling and
checkpointing need more memory as the input grows, until they run out.

![Peak GPU memory vs input size](results/memory.png)

We measured one training step on the largest sample of each dataset, with max pooling and bf16
precision, on an NVIDIA L40S (45 GiB).

| Input Shape | Naive | Checkpointing | `cmpool` |
|---|---|---|---|
| 8 x 1 x 6,149,589 (genomes) | out of memory | 25.7 GiB, 4.3 s | **3.2 GiB, 1.0 s** |
| 4 x 1 x 6871 x 5251 (mammograms) | 31.6 GiB, 1.1 s | 8.4 GiB, 1.4 s | **1.3 GiB**, 3.0 s |
| 2 x 1 x 764 x 512 x 512 (CT scans) | out of memory | out of memory | **10.8 GiB, 8.1 s** |

All three methods compute the same result, so the choice between them comes down to memory and
time. Use `cmpool` when the input doesn't fit. When checkpointing fits, it can be faster, as it is
for the mammograms.

## Running the Demos

The demos need a few extra dependencies and a lot of disk space: about 42 GB for the genomes,
94 GB for the mammograms, and 120 GB for the CT scans. Run everything from the repository root.
Install the dependencies and choose where the data and results go.

```
uv sync --group demos
export CMPOOL_DEMOS_DIR=/path/to/space
```

Each `prepare.sh` downloads its dataset, converts it to one `.npy` array per sample plus an
`index.csv`, and deletes the raw files. If it fails partway, run it again, and it will skip what's
already done.

```
demos/genome1d/prepare.sh
demos/mammogram2d/prepare.sh
demos/ct3d/prepare.sh
```

Each demo's `train.py` trains its model. Pass `--help` to see the options, e.g., the pooling layer
or the method.

```
uv run --group demos python -m demos.genome1d.train --gpu 0
```

`scaling.py` takes the largest sample of a dataset, cuts it to a series of growing sizes, and
measures the peak memory and step time of every method on each size. `plot.py` draws the figure
above from its results.

```
uv run --group demos python -m demos.scaling --demo genome1d --gpu 0 --out results/genome1d.json
uv run --with matplotlib python demos/plot.py results
```

`run_all.sh` runs every experiment on one GPU, which takes about 19 hours on an L40S, and
`summarize.py` collects their results into one table per demo.

```
demos/run_all.sh 0
uv run --group demos python -m demos.summarize $CMPOOL_DEMOS_DIR/results
```

## Adapting a Demo

To use a demo on your own task, copy its `train.py`. It defines the body as an `nn.Sequential`
of stages and the rest of the demo as a `common.Spec`. Any data in the `index.csv` layout described
in `common.py` will work.

## Licences

BV-BRC data is public. CBIS-DDSM and LIDC-IDRI are licensed under CC BY 3.0. If you use them,
please cite them:

- CBIS-DDSM: Lee et al., Sci. Data 4, 170177 (2017); TCIA, doi:10.7937/K9/TCIA.2016.7O02S9CY.
- LIDC-IDRI: Armato et al., Med. Phys. 38(2), 915-931 (2011); TCIA,
  doi:10.7937/K9/TCIA.2015.LO9QL9SX.
