# Prior work

How each part of cmpool relates to existing work. Survey done 2026-12-07; references at the end.
The aim is honest credit: which ideas cmpool takes from where, and what it adds.

## Summary

- The core idea, a no-grad search for max-pool winners followed by a with-grad recompute of only
  their input windows, is from Raff et al. [1], who used it for global max pooling over bytes in
  MalConv2 (1D, one winner per channel, unpadded convs). cmpool generalizes their method into a
  library; it does not claim the idea.
- The other parts rest on well-known techniques: tiling with halos [11-14], gradient
  checkpointing [9], online softmax and chunked attention [15-17], k-max and adaptive pooling
  [19, 20], streaming conversion of conv models [21], and program capture with torch.fx [22].
- We found no packaged library that runs the winner recompute for arbitrary user bodies. The
  closest working systems either tile the whole network and keep its full output map (Streaming
  CNN [5]), or select fixed, non-overlapping patches with a separate scorer (IPS [3]).

What cmpool adds, as far as we can tell, is the combination: one exact operation (values, winner
indices and gradients equal to running the body on the whole input) for any local body, in 1D,
2D and 3D, with top-k, adaptive grids, dense reductions and streaming on the same tiling; body
geometry inferred and checked from the code rather than declared; and padded bodies handled
exactly at each sample's edges.

## 1. Max pooling by search and recompute

**Raff et al. [1]** (MalConv2) observed that global max pooling over a convolution's output
depends, for its gradient, only on the winning positions. They run the conv over the whole input
in chunks without gradients, keep each channel's winner, then re-run the conv with gradients on
just the winners' receptive fields. Memory no longer grows with sequence length; they report 116x
less memory and up to 25.8x faster training than MalConv [2], on inputs over 200 million bytes.
cmpool's `MaxPool` is this algorithm. The generalization is ours: N-d tiles with halos for
strided multi-layer bodies, top-k winners, adaptive grids, ragged batches, padded bodies, and the
checks that the body is local. Raff et al.'s Global Channel Gating is out of scope here
(`CLAUDE.md`).

**Two-pass patch selection.** Several pathology and high-resolution vision methods also score
everything cheaply first and train on a selection:

- Campanella et al. [4] (MIL with max pooling over tiles): each epoch runs inference on every
  tile of every slide, then trains on the top-ranked tiles. The ranking comes from the previous
  model state and tiles are fixed crops, so the gradient is that of a related problem, not of
  max pooling over the current model's outputs.
- Iterative Patch Selection (IPS) [3]: a no-grad pass over patches keeps the top-M by a learned
  attention score; the selected patches are then re-embedded with gradients and pooled by
  cross-attention. Peak memory is constant (they report 1.7 GB where a comparable CNN needs
  24.6 GB at 2k x 2k). This is close to cmpool's top-k: the difference is that IPS selects
  among fixed, non-overlapping patches by a separate scorer, while cmpool selects positions of
  the body's own output map, whose receptive fields overlap, and returns exactly what the full
  computation would.
- Attention sampling [6] and differentiable patch selection [7] choose patches from a
  low-resolution view or a scorer network, with sampling or perturbed top-k to train the
  selection. They change the model and its estimator; cmpool keeps the model and is exact.

## 2. Training whole networks on huge inputs

- Streaming CNN (Pinckaers et al. [5]) runs the forward and backward passes of the conv part of a
  network tile by tile, with exact gradients, exploiting the same locality. It keeps the conv
  part's full output map and passes it to the rest of the network, so any head works, but memory
  still grows with input size (more slowly). cmpool covers only bodies followed by a pooling it
  implements, and in exchange keeps memory independent of input size.
- Segmented fused-tiled execution [8] tiles and checkpoints training pipelines in a compiler;
  whole-slide training with CUDA unified memory [10] spills activations to host memory.
- PatchGD [18] updates the model from a few patches per step while keeping a stored feature map
  of the rest, which approximates the full gradient; cmpool's gradients are exact.
- Gradient checkpointing [9] (`torch.utils.checkpoint`) trades compute for memory, but the
  activations it keeps at segment boundaries still grow with the input; per-layer checkpointing
  is a baseline in our benchmarks (`demos/benchmarks/README.md`).

## 3. Dense reductions

`Reduce` (sum, mean, logsumexp, `AttentionPool`) runs each tile under `torch.utils.checkpoint`
[9] and combines per-tile partials with plain autograd. For attention the partials are a running
max, a sum of exponentials and a weighted sum: the online softmax of Milakov and Gimelshein [15],
as used in chunked attention by Rabe and Staats [16] (who also checkpoint each chunk) and in
FlashAttention [17]. `AttentionPool` is a single learned query over positions, the pooling of
attention-based multiple instance learning [23] and CLAM [24]. Those methods usually pool
features precomputed by a frozen encoder; with cmpool the body trains end to end.

## 4. Tiling, halos and geometry

- Receptive field and stride arithmetic follow the standard derivation (Araujo et al. [11]).
  cmpool extends it with per-side padding, `ceil_mode` and branch merges (`_geometry.py`).
- Running a conv stack on overlapping input tiles whose halos cover the receptive field is the
  scheme of fused-layer accelerators [12], patch-based inference on microcontrollers
  (MCUNetV2 [13]) and spatially parallel training with halo exchange [14]. MONAI's
  sliding-window inference [25] tiles segmentation inference with overlap and blending. cmpool
  uses tiles so that each output is computed exactly once and equals the untiled output,
  including at padded sample edges (`traced=True`), which blending-based tiling does not aim for.
- Static analysis of the body with torch.fx [22] infers the geometry and rejects non-local ops.
  We know of no other tool that checks locality before tiling; tilers generally trust the user.

## 5. Pooling variants

- `k=` returns the top-k values per channel, as in k-max pooling [19], but sorted by value
  (descending) rather than kept in input order.
- `output_size=` is adaptive max pooling (`F.adaptive_max_pool*d`), the single-level form of
  spatial pyramid pooling [20], computed per sample so ragged inputs get their own bins.
- Bodies with bounded receptive fields followed by global pooling are a strong model family on
  their own: BagNet [26] approximates ImageNet CNNs with local-patch features and spatial
  aggregation.

## 6. Streaming inference

Converting conv models to streaming form usually means carrying per-layer state between chunks,
as in Rybakov et al.'s keyword-spotting library [21]. cmpool's `Stream` instead buffers one tile
of input, runs the body on each full tile, keeps only the halo the next tile shares with it,
and folds the outputs into the running pool. It needs no change to the body, at the cost of
recomputing the halo overlap.

## Name

Checked 2026-12-07: `cmpool` is not on PyPI. GitHub has a few empty or personal repositories
named `cmpool`, one a C memory-chunk allocator ("C memory pool"), none in machine learning.
No clash; the name stays (D66). Alternatives considered (all free on PyPI): tilepool,
flatpool, recompool, winnerpool, vastpool, longpool, farpool, maxtile, constpool, anysize.

## References

1. E. Raff, W. Fleshman, R. Zak, H. S. Anderson, B. Filar, M. McLean. Classifying Sequences of
   Extreme Length with Constant Memory Applied to Malware Detection. AAAI 2021.
   https://doi.org/10.1609/aaai.v35i11.17131, arXiv:2012.09390.
2. E. Raff, J. Barker, J. Sylvester, R. Brandon, B. Catanzaro, C. Nicholas. Malware Detection by
   Eating a Whole EXE. AAAI 2018 Workshops. arXiv:1710.09435.
3. B. Bergner, C. Lippert, A. Mahendran. Iterative Patch Selection for High-Resolution Image
   Recognition. ICLR 2023. arXiv:2210.13007.
4. G. Campanella et al. Clinical-grade computational pathology using weakly supervised deep
   learning on whole slide images. Nature Medicine 25, 1301-1309, 2019.
5. H. Pinckaers, B. van Ginneken, G. Litjens. Streaming convolutional neural networks for
   end-to-end learning with multi-megapixel images. IEEE TPAMI 44(3), 2022.
   https://doi.org/10.1109/TPAMI.2020.3019563, arXiv:1911.04432.
6. A. Katharopoulos, F. Fleuret. Processing Megapixel Images with Deep Attention-Sampling
   Models. ICML 2019. arXiv:1905.03711.
7. J.-B. Cordonnier et al. Differentiable Patch Selection for Image Recognition. CVPR 2021.
   arXiv:2104.03059.
8. Y. Xu, G. Sabin, S. Raje, A. Sukumaran-Rajam, A. Rountev, P. Sadayappan. Training of Deep
   Learning Pipelines on Memory-Constrained GPUs via Segmented Fused-Tiled Execution. CC 2022.
   https://doi.org/10.1145/3497776.3517766.
9. T. Chen, B. Xu, C. Zhang, C. Guestrin. Training Deep Nets with Sublinear Memory Cost.
   arXiv:1604.06174, 2016.
10. C.-L. Chen et al. An annotation-free whole-slide training approach to pathological
    classification of lung cancer types using deep learning. Nature Communications 12, 1193,
    2021. https://doi.org/10.1038/s41467-021-21467-y.
11. A. Araujo, W. Norris, J. Sim. Computing Receptive Fields of Convolutional Neural Networks.
    Distill, 2019. https://doi.org/10.23915/distill.00021.
12. M. Alwani, H. Chen, M. Ferdman, P. Milder. Fused-Layer CNN Accelerators. MICRO 2016.
    https://doi.org/10.1109/MICRO.2016.7783725.
13. J. Lin, W.-M. Chen, H. Cai, C. Gan, S. Han. MCUNetV2: Memory-Efficient Patch-based
    Inference for Tiny Deep Learning. NeurIPS 2021. arXiv:2110.15352.
14. N. Dryden et al. Improving Strong-Scaling of CNN Training by Exploiting Finer-Grained
    Parallelism. IPDPS 2019. arXiv:1903.06681.
15. M. Milakov, N. Gimelshein. Online normalizer calculation for softmax. arXiv:1805.02867,
    2018.
16. M. N. Rabe, C. Staats. Self-attention Does Not Need O(n^2) Memory. arXiv:2112.05682, 2021.
17. T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Re. FlashAttention: Fast and Memory-Efficient Exact
    Attention with IO-Awareness. NeurIPS 2022. arXiv:2205.14135.
18. D. Gupta et al. Patch Gradient Descent: Training Neural Networks on Very Large Images.
    arXiv:2301.13817, 2023; TMLR 2024 as "Pushing the Limits of Gradient Descent for Efficient
    Learning on Large Images".
19. N. Kalchbrenner, E. Grefenstette, P. Blunsom. A Convolutional Neural Network for Modelling
    Sentences. ACL 2014. arXiv:1404.2188.
20. K. He, X. Zhang, S. Ren, J. Sun. Spatial Pyramid Pooling in Deep Convolutional Networks for
    Visual Recognition. ECCV 2014; TPAMI 2015. arXiv:1406.4729.
21. O. Rybakov, N. Kononenko, N. Subrahmanya, M. Visontai, S. Laurenzo. Streaming keyword
    spotting on mobile devices. Interspeech 2020. arXiv:2005.06720.
22. J. Reed, Z. DeVito, H. He, A. Ussery, J. Ansel. torch.fx: Practical Program Capture and
    Transformation for Deep Learning in Python. MLSys 2022. arXiv:2112.08429.
23. M. Ilse, J. M. Tomczak, M. Welling. Attention-based Deep Multiple Instance Learning.
    ICML 2018. arXiv:1802.04712.
24. M. Y. Lu et al. Data-efficient and weakly supervised computational pathology on whole-slide
    images. Nature Biomedical Engineering 5, 555-570, 2021.
    https://doi.org/10.1038/s41551-020-00682-w.
25. MONAI Consortium. MONAI: An open-source framework for deep learning in healthcare.
    arXiv:2211.02701, 2022. `monai.inferers.sliding_window_inference`.
26. W. Brendel, M. Bethge. Approximating CNNs with Bag-of-local-Features models works
    surprisingly well on ImageNet. ICLR 2019. arXiv:1904.00760.
