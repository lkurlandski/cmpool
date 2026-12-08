# Step 7b: real-world demos (proposal only)

Written during the unattended run of 2026-12-07. Nothing downloaded or implemented; the
maintainer picks. Facts on sizes and licences come from the sources linked at the end, read on
2026-12-07; confirm each before downloading.

## What the demos are for

1. Show users a complete pipeline for each kind of input (1D, 2D, 3D) on real data, in
   `demos/` (D8, D29).
2. Give the paper (MLSys or JOSS) an evaluation: accuracy, memory and time against baselines,
   on tasks where the input does not fit or barely fits.
3. Show which "Ideas" in the roadmap matter (e.g. score-based patch selection, D63).

Server limits that shape the choice (`docs/workflow.md`): `/scratch` up to 200 GB, one GPU
(L40S, 45 GiB), 16 CPU threads. Training runs over ~10 minutes go in the background.

## Candidates

| # | Dim | Task, data | Size, licence | What it shows |
|---|---|---|---|---|
| A | 2D | Megapixel MNIST: a few MNIST digits on a large noisy canvas, label from the digits (as in IPS [3]) | Generated locally from MNIST (torchvision download, ~50 MB); canvas size is a parameter | Sparse evidence in a huge image; accuracy vs canvas size at fixed memory; direct comparison with IPS's published setup |
| B | 1D | Synthetic needle task: a few class-specific motifs planted in a long random sequence | Generated, no download | Exactness and memory at lengths naive cannot fit (2^26+); top-k vs max vs attention |
| C | 2D | CAMELYON16: lymph-node whole-slide images, slide-level tumor label | 399 slides; CC0; AWS open data and Google Drive. Total size not stated for 16 alone (CAMELYON16+17 together are ~3 TB): **over the 200 GB limit unless a subset or a lower-resolution level** | The flagship: end-to-end training on gigapixel slides, where Streaming CNN and IPS report results |
| D | 2D | PANDA: prostate biopsies, ISUP grade | ~10.6k slides, ~347 GB; CC BY-NC-SA 4.0 (non-commercial); Kaggle | Many moderately large images (~20k^2); grid pooling; larger than the limit as a whole |
| E | 1D | BODMAS malware family classification from raw bytes (MalConv-style) | 57,293 malware binaries (benign files not released); raw binaries on request by email; licence unclear (a derivative cites BSD-2) | The original MalConv2 setting [1] on a public, citable set; needs a request and handling of live malware |
| F | 3D | LIDC-IDRI chest CT, nodule presence or malignancy per scan | ~1,010 patients, ~125 GB DICOM; CC BY 3.0 with a citation requirement; TCIA | 3D volumes (~512^2 x 100-500 slices): moderate size, so the gain is larger batches or deeper bodies, not feasibility |

Not proposed: SOREL-20M (8 TB of malware, malware only, custom terms of use), MedMNIST 3D
(volumes up to 64^3, too small to need cmpool), long-range text or audio benchmarks (inputs of
thousands to a few million positions fit naively).

## Baselines (for the paper)

- **Naive**: the same body with a full forward; runs out of memory first. Already in
  `bench.py`.
- **Per-layer checkpointing**: already in `bench.py`.
- **Streaming CNN** [5]: whole-network tiling with exact gradients (DIAGNijmegen/StreamingCNN
  and pathology-streaming-pipeline; licence to check). Natural for C and D, where it reports
  results.
- **IPS** [3]: top-M patches chosen by a separate scorer (benbergner/ips; licence to check).
  Natural for A (its own benchmark) and C.

For a fair comparison, use the baselines' published numbers where the setup matches, and rerun
them only where it does not.

## Recommendation

1. **A and B first.** No download, no licence question, minutes to hours of training, fully
   controlled (ground truth is known, so accuracy, winner locations and exactness can all be
   checked). A gives a direct line to IPS's numbers.
2. **C as the real-world flagship**, on a subset that fits in 200 GB (e.g. the training slides
   at one lower resolution level, converted once), or with permission to exceed the limit.
   CC0 makes it the easiest real dataset to publish results on.
3. **E only if the maintainer wants the malware line** (request by email, live malware on the
   server). The library is generic; the paper's origin is the only reason to include it.
4. D and F are optional: D's licence is non-commercial and its size is over the limit; F's
   volumes are not large enough to show the main benefit.

Questions for the maintainer: which of A-F; for C, a subset or permission for more scratch
space; whether the paper needs Streaming CNN and IPS reruns or published numbers suffice.

## Sources

- CAMELYON: https://camelyon17.grand-challenge.org/Data/ (CC0),
  https://pmc.ncbi.nlm.nih.gov/articles/PMC6007545 (1,399 slides, ~3 TB for 16+17).
- PANDA: https://panda.grand-challenge.org/data (licence),
  https://kaiko-ai.github.io/eva/0.3/datasets/panda (size).
- BODMAS: https://whyisyoung.github.io/BODMAS (raw binaries on request).
- LIDC-IDRI: https://wiki.cancerimagingarchive.net/x/rgAe (TCIA collection),
  https://imaging.cancer.gov/informatics/lidc_idri.htm.
- SOREL-20M: https://arxiv.org/abs/2012.07634.
- IPS: https://arxiv.org/abs/2210.13007, code https://github.com/benbergner/ips.
- Streaming CNN: https://github.com/DIAGNijmegen/StreamingCNN,
  https://github.com/DIAGNijmegen/pathology-streaming-pipeline.

Numbers in brackets refer to `docs/prior-work.md`.

## Revision after the maintainer's answer (2026-12-08)

The maintainer's answer: real datasets, real tasks, real architectures. No synthetic tasks
(A and B are dropped). A few epochs, not state-of-the-art training. Each demo reports memory and
time as well as accuracy. Server limits may be exceeded only under the maintainer's
supervision.

One demo per number of dims. Each uses a published architecture as the body and compares cmpool
with naive and per-layer checkpointing at the same resolution (where those fit), plus naive at
the largest resolution that fits:

| Dim | Data and task | Body (architecture) | Pools | Size on disk |
|---|---|---|---|---|
| 2D | CAMELYON16 (C): slide-level tumor vs normal, 270 train / 129 test slides | ImageNet-pretrained torchvision ResNet-18 up to `layer3` or `layer4`, BatchNorm frozen (eval), padded convs, so `traced=True` (as in Streaming CNN [5]) | max, top-k, attention | 700-900 GB raw TIFF, **over the 200 GB limit**. Plan: download in batches to /scratch, convert each slide once to one pyramid level (level 2, about 2 um/px, uint8 memmap), delete the raw TIFF. Converted set: about 100-200 GB |
| 3D | LIDC-IDRI (F): scan-level "has a nodule rated malignant (>= 4) by a radiologist", about 1,010 CT scans at full resolution (512^2 x 100-500 slices) | torchvision `r3d_18` (3D ResNet-18, Kinetics-pretrained) stem and first stages, BatchNorm frozen | max, attention | about 125 GB DICOM, converted to int16 memmaps (about 100 GB); within the limit |
| 1D | Raw-byte malware classification, MalConv's own setting [1]: family classification on BODMAS (E, binaries on request by email) or on a subset of SOREL-20M's disarmed binaries (public S3; behavior tags as labels) | MalConv (embedding, gated conv, R = S = 512) as in Raff et al. 2021 | max (the paper's), attention | a subset of 20-50k files, under 100 GB |

Notes:

1. **Frozen BatchNorm.** Real CNNs use BatchNorm; cmpool needs eval-mode BatchNorm (statistics
   frozen, affine parameters still trained), as Streaming CNN and IPS also do. The demos say so.
2. **1D needs a choice.** Benign binaries are not redistributable, so a public 1D task is
   malware family classification (malware only). BODMAS needs an email request; SOREL-20M has
   its own terms of use. Both mean storing live or disarmed malware on the server. No real
   non-malware 1D task at this length was found: genome-scale DNA classification exists in
   papers (e.g. tuberculosis drug resistance) but without a standard raw-sequence dataset and
   architecture.
3. **Order**: 2D first (the flagship and the largest gain), then 3D, then 1D if the malware
   data is acceptable.
4. **Reported per demo**: test accuracy or AUC after a few epochs; peak device memory; time per
   epoch; for naive and checkpointing, the largest resolution that fits (or OOM).
5. **Downloads**: only after the maintainer's go-ahead, and CAMELYON16 only while the
   maintainer supervises the overrun of the disk limit.

Sources for the revision: CAMELYON16 size, https://kaiko-ai.github.io/eva/0.3/datasets/camelyon16
(about 700 GB) and https://owkin.github.io/FLamby/fed_camelyon.html (900 GB).
