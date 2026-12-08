# Real-data demos: setup, findings and experiment plan

Written 2026-12-08 when the demos were implemented (D70, D73, D74). Datasets and tasks follow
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
| ct3d | LIDC-IDRI chest CT (TCIA), XML reads | 1,018 scans, split 80/20 by hash of the patient | malignant if some radiologist rated some nodule 4 or 5 (56%) | 45 M voxels on average (512^2 x 100-500 slices), int16 HU | about 95 GB |

Notes:

- CBIS-DDSM distributes an image with both a mass and a calcification twice (Mass-* and
  Calc-* series); they are merged (3,103 series, 3,032 images), and an image in both splits
  stays in test only. One series came back from TCIA without DICOM files; `tcia.sh` now
  rejects such zips and the rerun fetched it.
- LIDC: "any rating >= 4" is a lenient label (388 scans have two such ratings, 571 one). CT
  spacing varies (0.6-5 mm slices) and is not resampled.
- Genomes: contigs joined by 100 unknown bases; codes 0 unknown, 1-4 A, C, G, T.

## Models

One body per demo, a published architecture, with a linear head on the pooled features
(`demos/common.py` `Classifier`). BatchNorm is frozen (eval mode, affine parameters trained), as
cmpool requires and as Streaming CNN and IPS also do.

| Demo | Body | Geometry | Pool | Tile | Batch, lr, epochs |
|---|---|---|---|---|---|
| genome1d | Basset conv tower (Kelley et al. 2016) on one-hot bases, no BatchNorm (from scratch) | R 168, S 48, unpadded, `C_out` 200 | max (also attention) | 2^18 | 8, 1e-3, 5 |
| mammogram2d | ImageNet ResNet-18 through `layer4`, grayscale stem | R 435, S 32, padded (traced), `C_out` 512 | attention | 1024^2 | 4, 1e-4, 5 |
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
   memory. A 1x1 projection to 64 channels brought `layer3` to 1.9 GiB. Hence attention is the
   2D pool; max pooling is measured once (expected OOM) to document the limit. In 3D (128 x 25
   x 51 x 51 windows) max is affordable: 10.8 GiB at batch 2, 3x faster than attention. Window
   merging (design.md, M8b idea) would address this.
3. **Library bug found and fixed**: traced (padded) bodies on uint16 input with ragged
   lengths failed (`masked_fill` is not implemented for uint16/32/64 in torch). The fill past
   each sample's end now uses `torch.where` (`_tiling.fill_beyond`); regression test in
   `tests/test_padded.py`.
4. **Exactness holds on the real bodies.** 2D, ragged batch, fp32 with TF32 off: cmpool vs naive
   logits agree to 1e-7, gradients to 2e-6. In bf16 the losses of cmpool and naive runs drift
   apart by about 0.02 over 10 steps (rounding noise, not a bug). 1D max: identical losses.
5. **Light-test numbers** (batch as in the table above unless noted; peak training memory,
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

1. **cmpool, full size, trained** 5 epochs, test AUC after each epoch.
2. **cmpool with the other pool, trained** (1D attention, 3D max). Not 2D (max is OOM).
3. **naive and checkpoint, full size, 50-step measurement runs**: memory and time only. cmpool
   is exact, so trained to the end they would reach (1)'s accuracy up to rounding; the
   measurement shows their cost (or OOM). 2D also measures cmpool max for 5 steps (expected
   OOM).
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
| genome1d | cmpool-max | 1.3 h |
| | cmpool-attention | 3.9 h |
| | naive, checkpoint measurements | 5 min |
| | naive-max-2Mb | 1.3 h |
| mammogram2d | cmpool-attention | 1.9 h |
| | measurements (3) | 5 min |
| | naive-attention-half | 0.3 h |
| ct3d | cmpool-attention | 5.4 h |
| | cmpool-max | 1.9 h |
| | measurements (2) | 5 min |
| | naive-attention-half | 0.3 h |
| **Total** | | **about 17 h** (genome1d 6.8, mammogram2d 2.3, ct3d 7.7) |

The largest items are the two attention runs in 1D and 3D (9.3 h together). Cheaper variants if
needed: 3 epochs for them (saves about 3.7 h), or 3D tile 192^3 (6.2 instead of 8.6 s/step, 7.9
instead of 2.3 GiB). With the maintainer's permission to use three GPUs at once
(`demos/run_all.sh GPU DEMO` per GPU), the wall time is the longest demo, about 8 h.

## Open points

- Streaming inference (`pool.stream()`) no longer has a demo: the synthetic 1D demo that showed
  it was removed (D73). It could be added to genome1d's evaluation (classify a genome from its
  FASTA in chunks) if wanted.
- No published-baseline comparison (Streaming CNN, IPS); the proposal left that open.
