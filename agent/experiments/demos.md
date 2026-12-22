# Real-data demos: setup, findings and experiment plan

Written 2026-12-08 when the demos were implemented (D70, D73, D74, D75). Datasets and tasks follow
the second revision of `step7b-demos-proposal.md`; this note records what was built, what the
light tests found, and the planned runs. Results go in a later section once the runs are done.

## Data

All under `/scratch/$USER/cmpool-demos/<demo>/`, prepared by `demos/<demo>/prepare.sh`
(download, convert to one `.npy` per sample plus `index.csv`, delete the raw files; rerunnable).
The common layout and loading are in `demos/common.py`.

| Demo | Data | Samples (train / test) | Label | Sample size | On disk |
|---|---|---|---|---|---|
| genome1d | BV-BRC E. coli assemblies with laboratory AMR phenotypes (API at www.bv-brc.org; ftp.bvbrc.org is unreachable from this server) | 8,664 genomes (good quality, 4-6.5 Mb, <= 2000 contigs), split 80/20 by hash of the genome id | resistant / susceptible for ampicillin (56% R), ciprofloxacin (25%), cefotaxime (19%), gentamicin (12%), trimethoprim/sulfamethoxazole (34%); 4,100-7,300 genomes per drug, untested drugs masked | about 5.1 M bases, uint8 codes | about 46 GB |
| mammogram2d | CBIS-DDSM full-field mammograms (TCIA) | 2,391 / 641 (CBIS-DDSM's split) | malignant if any biopsied finding is (45%) | 16.5 Mpx on average, 37 Mpx at most, uint16 | 94 GB |
| ct3d | LIDC-IDRI chest CT (TCIA), XML reads | 769 of 1,018 scans labelled, split 80/20 by hash of the patient | malignant if a nodule's median rating is above 3 (42%); see notes | 63 M voxels on average, 200 M at most, int16 HU | 120 GB (all 1,018 scans) |

Notes:

- CBIS-DDSM distributes an image with both a mass and a calcification twice (Mass-* and
  Calc-* series); they are merged (3,103 series, 3,032 images), and an image in both splits
  stays in test only. One series came back from TCIA without DICOM files; `tcia.sh` now
  rejects such zips and the rerun fetched it.
- LIDC labels (D75) follow the usual nodule-level convention of LIDC malignancy studies: the
  radiologists' marks are grouped into nodules, nodules marked by fewer than 3 of the 4
  radiologists are dropped, and the median rating decides: above 3 malignant, below 3 benign,
  exactly 3 indeterminate (e.g. arXiv:2003.06801, arXiv:1803.07192; LUNA16 uses the same 3-of-4
  consensus). A scan is malignant if it has a malignant nodule, benign if it has neither a
  malignant nor an indeterminate one (scans without kept nodules included), else left out:
  321 malignant, 448 benign, 249 left out. Grouping is our own (no pylidc): marks of different
  radiologists whose centers are closer than the larger mark's radius (at least 3 mm) are one
  nodule. It gives 1,390 nodules with 3-4 radiologists (LUNA16: 1,186 on its 888 thin-slice
  scans), 19 groups hold two marks of one radiologist, and the labels barely change with the
  pixel spacing assumed (0.5-0.9 mm: one scan). Seven scans have several XML files (copies of
  the same reads, one corrected resubmission); one file is used each. `scans.csv` keeps the
  spacing and nodule counts per scan, for relabelling without the DICOM. CT spacing varies
  (0.6-5 mm slices) and is not resampled.
- Genomes: contigs joined by 100 unknown bases; codes 0 unknown, 1-4 A, C, G, T.

## Models

One body per demo, a published architecture, with a linear head on the pooled features
(`demos/common.py` `Classifier`). BatchNorm is frozen (eval mode, affine parameters trained), as
cmpool requires and as Streaming CNN and IPS also do.

| Demo | Body | Geometry | Pool | Tile | Batch, lr, epochs |
|---|---|---|---|---|---|
| genome1d | Basset conv tower (Kelley et al. 2016) on one-hot bases, no BatchNorm (from scratch) | R 168, S 48, unpadded, `C_out` 200 | max (also attention) | 2^18 | 8, 1e-3, 5 |
| mammogram2d | ImageNet ResNet-18 through `layer4`, grayscale stem | R 435, S 32, padded (traced), `C_out` 512 | attention (also max, `algorithm="tiles"`) | 1024^2 | 4, 1e-4, 5 |
| ct3d | Kinetics r3d_18 through `layer2`, grayscale stem, lung window | R 25 x 51 x 51, S 2 x 4 x 4, padded (traced), `C_out` 128 | attention (also max) | 128^3 | 2, 1e-4, 5 |

All runs use AdamW and bf16 autocast. Baselines: **naive** (each sample's whole input on the
device, body run on it) and **checkpoint** (`checkpoint_sequential`, one segment per stage:
Basset's three conv blocks, ResNet's stem and `layerN`s).

## Findings from the light tests

Measured on GPU 3 with small subsets (8-60 samples), times from a few steps; good to about
+-30%.

1. **The default tiles are too large for these bodies.** Tiles were chosen on cheap synthetic
   bodies (D72). For real wide bodies a tile of a few times the receptive field is far better:
   - 1D Basset, batch 8: 2^20 (default) 12.7 GiB, 1.08 s/step; 2^19 6.4 GiB, 1.03 s;
     **2^18 3.2 GiB, 0.98 s**. Attention: 21.8 GiB at 2^20, 5.5 GiB at 2^18, 2.7 GiB at 2^17,
     all about 3 s/step.
   - 2D ResNet-18 to `layer4`, attention, batch 2 on 12 Mpx: 2048^2 (default) 2.7 GiB, 0.3 s;
     **1024^2 0.74 GiB, 0.7 s**; 512^2 0.26 GiB but 24 s (the halo of a 435 receptive field
     dominates).
   - 3D r3d_18 to `layer2`, attention, batch 1, 250 x 512 x 512: 384^3 (default) 23 GiB (the
     whole volume is about one tile), **128^3 1.2 GiB**. Through `layer3` (R 107 in-plane),
     128^3 took 71 s per step: too deep for this tile, so the body stops at `layer2`.
2. **Max pooling over deep 2D bodies costs more than naive.** The recompute runs `B * C_out`
   windows of the receptive field. ResNet-18 through `layer3` (256 x 211^2 px per sample, about
   the image size): 7.4 GiB vs naive's 5.2 at batch 2; through `layer4` (512 x 435^2): out of
   memory. A 1x1 projection to 64 channels brought `layer3` to 1.9 GiB. Hence 2D trains
   attention and mean pooling (D75: mean is ResNet's own global average pooling). Since D77-D79
   2D trains max by tile checkpointing instead of mean: light test (8 samples, batch 4, full
   size) 1.47 GiB, 2.1 s per step. In 3D (128 x
   25 x 51 x 51 windows) max is affordable: 10.8 GiB at batch 2, 3x faster than attention.
   This is a cost of cmpool's max algorithm, not of max pooling: max is also a reduction, and
   computed like the dense reductions (per-tile checkpointing: a no-grad partial max per tile,
   then each tile's forward again and its backward) it would need one tile's activations, like
   mean (1.5 GiB here), at the dense reductions' time (two forwards and a full backward). Two
   ways to offer it: `Reduce(op="max")` / a strategy option on `MaxPool`, or merging
   overlapping winner windows (design.md, M8b idea), which caps the recompute at about the
   input and keeps max's speed. Both are library changes, not made here.
3. **Library bug found and fixed**: traced (padded) bodies on uint16 input with ragged
   lengths failed (`masked_fill` is not implemented for uint16/32/64 in torch). The fill past
   each sample's end now uses `torch.where` (`_tiling.fill_beyond`); regression test in
   `tests/test_padded.py`.
4. **Exactness holds on the real bodies.** 2D, ragged batch, fp32 with TF32 off: cmpool vs naive
   logits agree to 1e-7, gradients to 2e-6. In bf16 the losses of cmpool and naive runs drift
   apart by about 0.02 over 10 steps (rounding noise, not a bug). 1D max: identical losses.
5. **Memory vs input size** (`demos/scaling.py`, test subsets' largest sample cut to 1/32-1
   of its size, the demos' batch sizes): cmpool's peak memory is flat (1D 3.2 GiB from 0.35 Mb
   on, 2D 1.3 GiB, 3D 2.3 GiB) while naive and checkpointing grow linearly: 1D naive 2.7-21 GiB
   then OOM at 2.8 Mb, checkpointing to 24 GiB at 5.6 Mb; 2D naive to 31 GiB and checkpointing
   to 8.3 GiB at 36 Mpx; 3D naive to 28 GiB then OOM at the full 68 M voxels, checkpointing to
   35 GiB. Time grows linearly for all; cmpool's is 1x (1D) to 2-9x (2D, 3D) naive's.
6. **Light-test numbers** (batch as in the table above unless noted; peak training memory,
   time per step):

| Demo | cmpool | naive | checkpoint |
|---|---|---|---|
| genome1d, max, batch 8, full genomes | 3.2 GiB, 0.98 s | OOM (batch 4: 39.9 GiB, 1.27 s) | 21.7 GiB, 3.4 s |
| genome1d, max, batch 8, cropped to 2 Mb | | 31.6 GiB, 0.97 s (3 Mb: OOM) | |
| genome1d, attention, batch 8 | 5.5 GiB, 3.0 s | | |
| mammogram2d, attention, batch 4 | 1.5 GiB, 2.1 s | 19.1 GiB, 0.81 s | 6.1 GiB, 0.76 s |
| ct3d, attention, batch 2 | 2.3 GiB, 8.6 s (192^3: 7.9 GiB, 6.2 s) | OOM | 30.5 GiB, 2.2 s |
| ct3d, max, batch 2 | 10.8 GiB, 2.7 s | | |

Reading: cmpool cuts memory 7-13x against naive and 3-13x against checkpointing. In 1D max
pooling it is also the fastest way to see whole genomes (as fast as naive on 40% of each
genome). Dense pooling over deep 2D/3D bodies costs 2.5-4x checkpointing's time (each tile's
forward runs twice, and halos add work).

## Experiment plan (`demos/run_all.sh`)

Per demo, at the batch sizes above:

0. **Memory and time vs input size** for every method (`demos/scaling.py`), plotted with
   `demos/benchmarks/plot.py` into `RESULTS_DIR/scaling/<demo>.png`.
1. **cmpool, full size, trained** 5 epochs, test AUC after each epoch.
2. **cmpool with a second pool, trained**: 1D attention, 2D and 3D max (2D by tile
   checkpointing, D79). Every demo thus compares max and attention.
3. **naive and checkpoint, full size, 50-step measurement runs**: memory and time only. cmpool
   is exact, so trained to the end they would reach (1)'s accuracy up to rounding; the
   measurement shows their cost (or OOM).
4. **naive at the largest size that fits, trained** 5 epochs: genomes cropped to the first
   2 Mb (2^21 bases), images and volumes downscaled 2x per dim (mean of 2^ndim blocks). The
   accuracy cost of shrinking the input to make it fit, which is cmpool's case.

Reported per run (`demos/summarize.py`): test AUC (mean over targets in 1D), accuracy, peak
training and evaluation memory, time per step and per epoch.

## Time estimate (one L40S)

From the light-test step times, the full split sizes and 5 epochs; evaluation adds 2-5 min per
epoch.

| Demo | Run | Estimate |
|---|---|---|
| all | scaling (0) | 15 min |
| genome1d | cmpool-max | 1.3 h |
| | cmpool-attention | 3.9 h |
| | naive, checkpoint measurements | 5 min |
| | naive-max-2Mb | 1.3 h |
| mammogram2d | cmpool-attention | 1.9 h |
| | cmpool-max (tiles) | 1.9 h |
| | measurements (2) | 5 min |
| | naive-attention-half | 0.3 h |
| ct3d (769 scans) | cmpool-attention | 5.7 h |
| | cmpool-max | 2.1 h |
| | measurements (2) | 5 min |
| | naive-attention-half | 0.3 h |
| **Total** | | **about 19 h** (genome1d 6.6, mammogram2d 4.2, ct3d 8.2) |

The 3D times are scaled by 63/45: the full set's scans average 63 M voxels, the light-test
subset's 45 M.

The largest items are the attention runs in 1D and 3D (8 h together). Cheaper variants if
needed: 3 epochs for the dense-pooling runs (saves about 4.5 h), or 3D tile 192^3 (6.2 instead
of 8.6 s/step, 7.9 instead of 2.3 GiB). With the maintainer's permission to use three GPUs at
once (`demos/run_all.sh GPU DEMO` per GPU), the wall time is the longest demo, about 8 h.

## Open points

- Streaming inference (`pool.stream()`) has no demo since the synthetic 1D demo was removed
  (D73); it is to be shown with the multi-GPU work for single very large inputs (D75).
- No gigapixel dataset (CAMELYON16 and the like): the demos show common off-the-shelf networks
  with less memory, and users adapt them to larger inputs (D75).
- No published-baseline comparison (Streaming CNN, IPS).
