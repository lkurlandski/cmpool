# What cmpool promises (2026-12-24)

The question below was decided on 2026-12-25 (D108): replaced layers are noticed with
`traced=False`, too. The table under it shows the behavior before that. The list was made from the public
arguments, the docstrings and `docs/limitations.md`. Promises that had no test were tried with
`changes.py` (38 changes to a body, between calls and before backward, with six kinds of pools) and
`calls.py` (input, dtypes, the pool's attributes, process-wide settings).

## Found and fixed

**Silent, in 0.4.0.** The docs say to make a new pool after changing the body, but a new pool reused
the old analysis. With `traced=False`, a layer replaced by `nn.GroupNorm` was accepted; with
`traced=True`, a changed flag was ignored; with `strict=False`, the probes did not run again. A new
pool now forgets what was found out about its body. Cost: each pool analyzes again (3 ms for 10
layers, 43 ms for 300). A new pool with `traced=True` also switches the body between train and eval
mode for a moment, as only the first one did before, so don't make pools of a body that another
thread is using.

Documented, as nothing said so: with "tiles" and `Reduce`, a layer's setting, a hook, dropout's `p`
or the input's memory (through NumPy) changed before backward gives wrong gradients. The guide even
said that `p` can change at any time.

## The promises

| # | cmpool promises | Tested by |
|---|---|---|
| 1 | Values, indices and gradients equal plain torch, for any tile size | nearly every file; random bodies |
| 2 | Bodies that aren't local, or can't be proven so, raise | `test_analysis`, `test_rejections`, `test_operations` |
| 3 | Input past a sample's end changes nothing | `test_functional`, `test_padded`, `test_dropout` |
| 4 | Memory doesn't grow with the input | GPU tests in four files |
| 5 | Streams equal the pool, for any chunks | `test_streaming` |
| 6 | Active dropout is one thinned network | `test_dropout` |
| 7 | Every rank gets the full result; mismatched calls raise | `test_distributed` |
| 8 | Compiled equals eager, with few compiled versions | five files, partly on the GPU |
| 9 | Bad arguments raise clear errors | `test_functional`, `test_rejections`, `test_tiling` |
| 10 | Any dtype, memory layout and device of the input that the body takes | new tests for layouts; complex input only tried |
| 11 | Second-order gradients; errors under `torch.func.grad` and checkpoint debugging | new tests (only `process_group` before) |
| 12 | Default dtype, anomaly mode and saved tensor hooks don't matter | new tests; threads and default device had some |
| 13 | A parameter or the input changed before backward raises, or changes nothing | new tests for the input |
| 14 | Values may change between calls: training, `load_state_dict`, `functional_call`, pruning | `changes.py`, partly `test_analysis` |
| 15 | A changed body needs a new pool | new tests; **but what the old pool does is uneven, see below** |

Not promised, though it works: setting the pool's attributes (`pool.k = 3`), and complex or bool
bodies with `Reduce`.

## Decided (D108): what an old pool does with a changed body

What happened before D108, if a pool was used after its body changed:

| Changed after the pool was made | `traced=False` | `traced=True` |
|---|---|---|
| Layer replaced, valid and of the same geometry | works | works |
| Layer replaced, other geometry | raises | raises |
| Layer replaced by one that isn't allowed | **silent** | raises |
| `forward` of a torch layer replaced, not local | **silent** | raises |
| Flag or number that `forward` reads | works | **silent** |
| Dilation and padding of a layer, so that the size stays | **silent** | **silent** |
| `spectral_norm` added, in train mode | **silent** | **silent** |

The last session's idea was to promise less: the body is fixed once the pool exists, and the code
that notices replaced layers (`refresh`) goes. I no longer recommend the second half. These trials
found nothing wrong with that code, and without it, errors would become silent.

**Recommendation: keep the rule in the docs ("make a new pool"), and notice replaced layers and
forwards with `traced=False`, too.** The check exists already, so this is a small change
(now in `src/`). Tried in a copy: both silent rows raise, and all 2,602 CPU tests pass. It
costs 22 us per call for 10 layers and 0.5 ms for 300. A replaced `forward` of a torch layer then
always raises, as in a new pool, even if it is local.

The other three rows stay silent and documented. Noticing them needs a copy of every setting of
every module, which would also reject harmless changes, e.g., a step counter.

## Torch's own (D96)

If one of several checkpoints raises in backward, Python can abort when it exits ("gilstate_tss_set:
failed to set current tstate"), after all results are done. Plain torch 2.15 on Python 3.13 does it
in every run; torch 2.14 on Python 3.10 did not in three. With cmpool, it follows an error such as
"a parameter changed between the forward and backward passes".

    ys = [checkpoint(f, x, use_reentrant=False) for _ in range(5)]  # f raises when run again
    torch.stack(ys).amax(0).sum().backward()  # catch the error, then exit
