"""
Static analysis of bodies (torch.fx): prove a body local and infer its geometry.

The body is traced with torch.fx and its graph is interpreted abstractly. Each
value derived from the input records which of its axes are the batch axis,
spatial axes or feature axes, and the geometry (receptive field and stride) of
its spatial positions relative to the input. Only allowlisted operations are
accepted; anything else raises a `ValueError` naming the module path, the reason
and a fix. Values not derived from the input (parameters, constants) are
evaluated for real, so their shapes can be checked when they meet the input.

Padded layers are accepted only with `traced=True`. The pool then runs
a copy of the traced graph (`Analysis.graph`) instead of the body's `forward`:
in front of each padded op it sets the op's input past each sample's end to the
op's pad value (`_mask_end`), so a tile that runs past a sample's end behaves as
if the sample ended there. That needs every padded op in the graph, so opaque
parts (`@local`, strict=False) must be unpadded. The traced graph is a snapshot
(the `torch.jit.trace` contract), so `_check_contract` and `refresh` reject or
refresh what would make it differ from `forward`.
"""

from __future__ import annotations

import builtins
import itertools
import operator
import os
import threading
import traceback
import warnings
import weakref
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from typing import Any
from typing import NoReturn
from typing import TypeVar

import torch
from torch import Tensor
from torch import fx
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import batchnorm
from torch.nn.modules import conv
from torch.nn.modules import dropout
from torch.nn.modules import module as module_hooks
from torch.nn.modules import padding as padding_layers
from torch.nn.modules import pooling
from torch.nn.utils import parametrizations
from torch.nn.utils import parametrize
from torch.nn.utils import prune
from torch.nn.utils.spectral_norm import SpectralNorm
from torch.nn.utils.weight_norm import WeightNorm
from torch.utils._python_dispatch import TorchDispatchMode

from cmpool._dropout import CHANNELWISE
from cmpool._dropout import SeededDropout
from cmpool._geometry import Geometry
from cmpool._geometry import compose
from cmpool._geometry import crop
from cmpool._geometry import identity
from cmpool._geometry import merge_branches

__all__ = [
    "Analysis",
    "Dropout",
    "analyze",
    "forget",
    "hook_kinds",
    "local",
    "refresh",
    "replaced",
]


################################################################################
# Declarations
################################################################################

_DECLARED = "__cmpool_geometry__"

ModuleType = TypeVar("ModuleType", bound=type[nn.Module])


def local(
    *, receptive_field: int | Sequence[int], stride: int | Sequence[int] = 1
) -> Callable[[ModuleType], ModuleType]:
    """
    Class decorator: declare that a module is a valid body part with this geometry.

    Static analysis does not look inside declared modules; it trusts the
    declaration. Use it for blocks the analysis cannot follow (custom ops,
    untraceable control flow). The module must map (B, C_in, *n) to
    (B, C_out, *m) like any body, without padding (cmpool cannot see inside it
    to handle padding at each sample's end). The declaration applies to this
    exact class, not to subclasses.

    NOT DETECTED: a wrong declaration gives silently wrong results; the pool
    does not probe a body the analysis proves valid. Check it with
    `pool.check(x)` (probes) or `cmpool.verify` (reference comparison).
    Train-mode BatchNorm and Dropout inside the module are rejected, also with
    `traced=True`: cmpool cannot see where the dropout masks belong.

    Args:
        receptive_field: Receptive field per spatial dim (an int means 1D).
        stride: Total stride per spatial dim (an int is broadcast).

    Example:
        @cmpool.local(receptive_field=7, stride=2)
        class Block(nn.Module): ...
    """
    geometry = Geometry(receptive_field, stride)

    def decorate(cls: ModuleType) -> ModuleType:
        if not (isinstance(cls, type) and issubclass(cls, nn.Module)):
            raise TypeError(f"@cmpool.local decorates nn.Module subclasses, got {cls!r}.")
        setattr(cls, _DECLARED, geometry)
        return cls

    return decorate


def _declared(module: nn.Module) -> Geometry | None:
    return vars(type(module)).get(_DECLARED)


################################################################################
# Analysis
################################################################################


@dataclass(frozen=True)
class Dropout:
    """
    A dropout layer the traced graph calls.

    Attributes:
        path: Its path in the body.
        layer: The module.
        problem: Why the graph cannot run it in train mode, or None.
    """

    path: str
    layer: nn.Module
    problem: str | None


@dataclass(frozen=True)
class Analysis:
    """
    Result of `analyze`.

    Attributes:
        geometry: Receptive field and stride of the body.
        mode_sensitive: (path, module) of every BatchNorm the body calls and
            every Dropout inside a declared module (every BatchNorm and Dropout
            in the body if not `proven`), and of everything that applies
            `spectral_norm`. They must be in eval mode whenever the body is pooled.
        dropouts: The other dropout layers. In train mode they need `graph`.
        proven: Static analysis proved the body valid. If False (only with
            `strict=False`), the geometry is the user's and probes must check it.
        padding: The padded layers, as "path (type)", in graph order.
        graph: The traced graph with a mask in front of each padded op, called
            as `graph(x, ends, masks)` with `ends` the (B, ndim) int64 end of
            each sample relative to the start of `x` (module docstring), and
            `masks` the `_dropout.Masks` for active dropout, else None. Set
            when `proven`.
        refs: (path, module, forward) of every module the trace called, to tell
            when the body changed since (`refresh`). Modules are weak refs.
    """

    geometry: Geometry
    mode_sensitive: tuple[tuple[str, nn.Module], ...]
    dropouts: tuple[Dropout, ...] = ()
    proven: bool = True
    padding: tuple[str, ...] = ()
    graph: fx.GraphModule | None = None
    refs: tuple[tuple[str, weakref.ref, Any], ...] = ()


_CACHE = "_cmpool_cache"  # the attribute of a body that holds its `_Cache`


class _Cache:
    """
    What the analysis found out about one body.

    NOTE: an attribute of the body, not a dict with weak keys: the traced graph
    refers to the body if that is a single layer, so a global dict would keep
    both alive forever. Copies and pickles of the body get an empty dict instead.
    """

    def __init__(self, body: nn.Module) -> None:
        self.body = weakref.ref(body)
        self.analyses: dict[int | None, Analysis | _Unproven] = {}  # by requested ndim
        self.contract_checked = False

    def __reduce__(self) -> tuple[type[dict], tuple[()]]:
        return dict, ()


def _cache(body: nn.Module) -> _Cache:
    cache = vars(body).get(_CACHE)
    # `copy.copy` shares the attributes of the original.
    if not isinstance(cache, _Cache) or cache.body() is not body:
        cache = vars(body)[_CACHE] = _Cache(body)
    return cache


def forget(body: nn.Module) -> None:
    """
    Drop what the analysis found out about `body`, which may have changed since.
    """
    vars(body).pop(_CACHE, None)


class _Unproven(ValueError):
    """
    The body uses something static analysis cannot follow (as opposed to
    something known to be invalid). `strict=False` turns it into a warning,
    which states only `problem` (the fix offers strict=False).
    """

    def __init__(self, message: str, problem: str, padding: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.problem = problem
        self.padding = tuple(padding)  # padded layers seen before the problem


def analyze(
    body: nn.Module,
    *,
    ndim: int | None = None,
    geometry: Geometry | None = None,
    strict: bool = True,
    traced: bool = False,
) -> Analysis:
    """
    Prove that `body` is a valid body and infer its geometry.

    The result is cached per body until `forget`, which every new pool calls, so
    changes to a body need a new pool (but each call checks `replaced`).

    Args:
        body: The body module.
        ndim: Number of spatial dims. None infers it from the body's conv and
            pooling layers (or from `geometry`).
        geometry: Expected geometry. If given, it must match the inferred one.
        strict: If False, a body that uses operations the analysis cannot
            follow is accepted with a warning (but bodies with known-invalid
            operations are still rejected). `geometry` is then required, and
            the result is not `proven`.
        traced: The caller runs `Analysis.graph` instead of `forward`. Required
            for padded bodies; checks once per body that the traced graph does
            not depend on train/eval mode and that tracing writes no module
            attributes (both would make the graph differ from `forward`).

    Returns:
        An `Analysis`.

    Raises:
        ValueError: If the body cannot be proven valid, naming the offending
            layer and a fix, or if `geometry` does not match.
    """
    if not isinstance(body, nn.Module):
        raise TypeError(f"body must be an nn.Module, got {type(body).__name__}.")
    if ndim is None and geometry is not None:
        ndim = geometry.ndim
    # Keyed by the requested ndim (None: inferred), so a cache hit never retraces.
    if traced and not strict:
        raise ValueError(
            "traced=True needs a body that static analysis can follow, so it cannot be "
            "combined with strict=False."
        )
    cache = _cache(body)
    cached = cache.analyses
    # NOTE: not in inference mode: tensors that forward makes from constants become part of
    # the graph, and inference tensors could not be used in training later.
    with _TRACING, torch.inference_mode(False):
        _trace_and_interpret(body, ndim, cached)
    analysis = cached[ndim]
    if isinstance(analysis, _Unproven):
        if strict:
            raise ValueError(str(analysis))
        if geometry is None:
            raise ValueError(
                f"{analysis}\nWith strict=False, pass geometry= as well: static analysis "
                f"could not infer it."
            )
        padded = list(analysis.padding) + _padded_modules(body)
        if padded or geometry.padded:
            where = padded[0] if padded else f"geometry={geometry}"
            raise ValueError(
                f"{where} pads, but static analysis cannot follow the body ({analysis.problem}) "
                f"Padding is handled at each sample's end in the traced graph, so every "
                f"padded layer must be visible to static analysis. Make the body analyzable, "
                f"or remove the padding."
            )
        warnings.warn(
            f"Static analysis could not prove the body valid, so cmpool relies on empirical "
            f"probes (strict=False). {analysis.problem}",
            stacklevel=2,
        )
        modules = tuple(
            (f"body.{name}" if name else "body", module)
            for name, module in body.named_modules()
            if isinstance(module, (batchnorm._BatchNorm, dropout._DropoutNd))
        )
        return Analysis(geometry, modules + _spectral_norms(body), proven=False)
    if geometry is not None and geometry != analysis.geometry:
        raise ValueError(
            f"geometry={geometry} does not match {analysis.geometry}, which static analysis "
            f"inferred from the body. Leave geometry out to use the inferred one."
        )
    if analysis.padding and not traced:
        raise ValueError(
            f"{analysis.padding[0]} pads its input. Padded bodies need traced=True: cmpool then "
            f"runs the body as its traced graph, which applies the padding at each sample's "
            f"real end. Pass traced=True to the pool (and read its rules), or use padding=0."
        )
    if traced:
        with _TRACING, torch.inference_mode(False):
            if not cache.contract_checked:
                _check_contract(body)
                cache.contract_checked = True
    return analysis


def _trace_and_interpret(
    body: nn.Module, ndim: int | None, cached: dict[int | None, Analysis | _Unproven]
) -> None:
    """
    Fill in `cached[ndim]`, and the entry for the inferred ndim if `ndim` is None.
    """
    if ndim in cached:
        return
    root = _Root(body)
    tracer = _Tracer()
    try:
        with _ReadOnlyState(body):
            graph = tracer.trace(root)
    except _StateWrite:
        raise
    except Exception as error:
        problem = f"torch.fx could not trace the body, so it cannot be analyzed: {error}"
        cached[ndim] = _Unproven(
            f"{problem}\nMake its forward traceable (no Python control flow on tensor values "
            f"or shapes), or wrap the untraceable part in a module declared with "
            f"@cmpool.local, or pass strict=False and geometry= to rely on probes.",
            problem,
        )
    else:
        inferred = _infer_ndim(root, graph) if ndim is None else ndim
        if inferred not in cached:
            try:
                with _ReadOnlyState(body):
                    found = _Interpreter(root, inferred).run(graph)
            except _Unproven as error:
                cached[inferred] = error
            else:
                graph_module = _masked_graph(root, graph)
                sensitive = found.mode_sensitive + _spectral_norms(body)
                cached[inferred] = replace(
                    found, graph=graph_module, refs=tracer.refs(), mode_sensitive=sensitive
                )
        cached[ndim] = cached[inferred]


# While fx traces, it replaces nn.Module.__call__ and __getattr__ for the whole process, and
# two traces at once would leave them replaced for good. `_Tracer` ignores other threads.
_TRACING = threading.RLock()


def replaced(body: nn.Module, analysis: Analysis) -> bool:
    """
    Whether a module that `body` calls, or a `forward`, was replaced since `analysis`.
    """
    root = _Root(body)
    for path, ref, forward in analysis.refs:
        module = ref()
        try:
            current = root.get_submodule(path)
        except AttributeError:
            return True
        if current is not module or _forward_of(current) != forward:
            return True
    return False


def refresh(body: nn.Module, analysis: Analysis) -> Analysis:
    """
    The analysis to run `body` with `traced=True` now: `analysis` itself, or a
    fresh one if a module or tensor the traced graph uses was replaced, or a
    `forward` it traced was reassigned, since `analysis` was made.

    Raises:
        ValueError: If the body module or all modules have hooks, which the
            traced graph would not run.
    """
    for kind in hook_kinds(body):
        raise ValueError(
            f"The body module (or every module) has {kind} hooks. With traced=True cmpool "
            f"runs the body's traced graph, which calls the body's submodules but not the "
            f"body itself, so these hooks would not run. Register them on submodules, or "
            f"leave traced=False if the body is unpadded."
        )
    root = _Root(body)
    if replaced(body, analysis):
        return _reanalyze(body, analysis)
    graph = analysis.graph
    assert graph is not None
    for node in graph.graph.nodes:
        # Tensors that forward makes from constants live only in the graph.
        if node.op != "get_attr" or str(node.target).startswith("_tensor_constant"):
            continue
        if _fetch(graph, node.target) is not _fetch(root, node.target):
            return _reanalyze(body, analysis)
    return analysis


def hook_kinds(module: nn.Module) -> list[str]:
    """
    The kinds of hooks that calling `module` runs, its own or global ones.
    """
    hooks = {
        "forward": module._forward_hooks or module_hooks._global_forward_hooks,
        "forward pre": module._forward_pre_hooks or module_hooks._global_forward_pre_hooks,
        "backward": module._backward_hooks or module_hooks._global_backward_hooks,
        "backward pre": module._backward_pre_hooks or module_hooks._global_backward_pre_hooks,
    }
    return [kind for kind, found in hooks.items() if found]


def has_spectral_norm(module: nn.Module) -> bool:
    """
    Whether `module` is the parametrization of `spectral_norm`, or a layer with
    the older hook-based one. In train mode each call updates its buffers.
    """
    return isinstance(module, parametrizations._SpectralNorm) or any(
        isinstance(hook, SpectralNorm) for hook in module._forward_pre_hooks.values()
    )


def _spectral_norms(body: nn.Module) -> tuple[tuple[str, nn.Module], ...]:
    """(path of the layer, module whose mode counts) of each `spectral_norm`."""
    return tuple(
        (f"body.{name}".partition(".parametrizations.")[0].rstrip("."), module)
        for name, module in body.named_modules()
        if has_spectral_norm(module)
    )


def _reanalyze(body: nn.Module, analysis: Analysis) -> Analysis:
    forget(body)
    return analyze(body, ndim=analysis.geometry.ndim, traced=True)


def _forward_of(module: nn.Module) -> Any:
    """
    What `module(x)` runs: an instance-level forward or the class's.
    """
    # NOTE: not its id, which Python can give to another function once this one is freed.
    own = vars(module).get("forward")
    return own if own is not None else type(module).forward


def _check_contract(body: nn.Module) -> None:
    """
    Raise if the traced graph would differ from `forward`: it depends on
    train/eval mode, or tracing writes module attributes (counters, cached
    activations), which running the graph would not do.
    """
    modules = dict(body.named_modules())
    # NOTE: `kept` holds the old values: Python can give a freed object's id to a new one,
    # which would hide the change.
    kept: list[Any] = []
    before = {name: _attributes(m, kept) for name, m in modules.items()}
    training = {name: m.training for name, m in modules.items()}
    graphs = []
    try:
        for mode in (True, False):
            body.train(mode)
            graphs.append(str(_Tracer().trace(_Root(body))))
    finally:
        for name, m in modules.items():
            m.training = training[name]
    if graphs[0] != graphs[1]:
        raise ValueError(
            "The body's traced graph differs between train and eval mode (its forward branches "
            "on self.training outside a BatchNorm/Dropout module). With traced=True the graph "
            "is traced once, so the branch would stay fixed. Move the mode-dependent part into "
            "a module static analysis knows, or remove it."
        )
    for name, m in modules.items():
        after = _attributes(m, kept)
        changed = sorted(k for k in before[name].keys() | after.keys()
                         if before[name].get(k) != after.get(k))  # fmt: skip
        if changed:
            path = f"body.{name}" if name else "body"
            for hook in m._forward_pre_hooks.values():
                if isinstance(hook, (WeightNorm, prune.BasePruningMethod)):
                    raise ValueError(
                        f"{path} ({type(m).__name__}) is not a torch layer, but has the older "
                        f"torch.nn.utils.weight_norm or pruning, which sets its "
                        f"{changed[0]!r} in a hook at every call. The traced graph that "
                        f"traced=True runs would not do that. Apply it to a torch layer, e.g. "
                        f"nn.Conv1d, or make pruning permanent (torch.nn.utils.prune.remove)."
                    )
            raise ValueError(
                f"{path} ({type(m).__name__}) changes its attribute {changed[0]!r} in forward. "
                f"With traced=True cmpool runs the body's traced graph, so this would happen "
                f"only once, at tracing. Move the side effect out of forward."
            )


def _attributes(module: nn.Module, kept: list[Any]) -> dict[str, Any]:
    """
    Identity of each attribute (and of the items of mutable containers), which
    are valid as long as the caller keeps `kept`.
    """
    out = {}
    for key, value in vars(module).items():
        if key in ("training", _CACHE):
            continue
        items = None
        kept.append(value)
        if isinstance(value, (list, tuple, set, dict)):
            kept.append(list(value.values() if isinstance(value, dict) else value))
        if isinstance(value, (list, tuple, set)):
            items = tuple(id(v) for v in value)
        elif isinstance(value, dict):
            items = tuple((k, id(v)) for k, v in value.items())
        out[key] = (id(value), items)
    return out


def _padded_modules(body: nn.Module) -> list[str]:
    """
    Padded layers among a body's modules, as "path (type)".
    """
    out = []
    for name, module in body.named_modules():
        padded = isinstance(module, (padding_layers._ConstantPadNd,
                                     padding_layers._ReflectionPadNd,
                                     padding_layers._ReplicationPadNd,
                                     padding_layers._CircularPadNd))  # fmt: skip
        if isinstance(module, conv._ConvNd):
            padded = module.padding not in ("valid", (0,) * len(module.kernel_size))
        elif isinstance(module, (pooling._MaxPoolNd, pooling._AvgPoolNd)):
            ndim = _layer_ndim(module)
            padded = any(_tuple(module.padding, ndim)) or module.ceil_mode
        if padded:
            out.append(f"{f'body.{name}' if name else 'body'} ({type(module).__name__})")
    return out


class _Root(nn.Module):
    """
    Wrapper so that the body is traced as the submodule "body", which makes
    paths in error messages read "body.3".
    """

    def __init__(self, body: nn.Module) -> None:
        super().__init__()
        self.body = body

    def forward(self, x: Tensor) -> Tensor:
        return self.body(x)


class _StateWrite(ValueError):
    """
    The body writes to a buffer or parameter.
    """


class _ReadOnlyState(TorchDispatchMode):
    """
    Raises before an operation writes to a buffer or parameter of `body`.

    Every tile would see another value, so outputs would depend on the tiles, and
    the analysis itself would change the user's module.
    """

    def __init__(self, body: nn.Module) -> None:
        super().__init__()
        self.body = body

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        if func._schema.is_mutable:
            for i, argument in enumerate(func._schema.arguments):
                if argument.alias_info is None or not argument.alias_info.is_write:
                    continue
                value = args[i] if i < len(args) else kwargs.get(argument.name)
                for written in _leaves(value):
                    if isinstance(written, Tensor):
                        self._check(written)
        return func(*args, **kwargs)

    def _check(self, written: Tensor) -> None:
        memory = written.untyped_storage()._cdata
        state = itertools.chain(self.body.named_parameters(), self.body.named_buffers())
        for name, tensor in state:
            if tensor.untyped_storage()._cdata == memory:
                source = _user_line()
                raise _StateWrite(
                    f"The body writes to a buffer or parameter ({name!r}) in its forward. cmpool "
                    f"runs the body many times per call, so every tile would see another value. "
                    f"Move the update out of forward, or change a copy (clone it first)."
                    + (f"\n  at {source}" if source else "")
                )


class _Proxy(fx.Proxy):
    """
    Records `h += y` as the in-place op it is. fx.Proxy lacks these methods, so
    Python would fall back to `h = h + y`, which leaves other names of h alone.
    These are all the augmented assignments that change a tensor in place.
    """

    def __getattr__(self, k: str) -> fx.proxy.Attribute:
        return _Attribute(self, k)

    def __iadd__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.iadd, (self, other), {})

    def __isub__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.isub, (self, other), {})

    def __imul__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.imul, (self, other), {})

    def __itruediv__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.itruediv, (self, other), {})

    def __ifloordiv__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.ifloordiv, (self, other), {})

    def __imod__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.imod, (self, other), {})

    def __ipow__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.ipow, (self, other), {})

    def __iand__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.iand, (self, other), {})

    def __ior__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.ior, (self, other), {})

    def __ixor__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.ixor, (self, other), {})

    def __ilshift__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.ilshift, (self, other), {})

    def __irshift__(self, other: Any) -> Any:
        return self.tracer.create_proxy("call_function", operator.irshift, (self, other), {})


class _Attribute(fx.proxy.Attribute, _Proxy):
    """
    An attribute of a proxy, e.g. `h.mT`: a view, so `h.mT += y` changes h too.
    """


class _Tracer(fx.Tracer):
    """
    fx tracer that treats @cmpool.local modules as leaves and records the
    path of the module whose forward created each node.
    """

    # Like parameters, buffers stay live in the graph: `self.b * 2` is computed at every
    # call, not once while tracing.
    proxy_buffer_attributes = True

    def __init__(self) -> None:
        super().__init__()
        self._path = ""
        self._refs: dict[str, tuple[str, weakref.ref, Any]] = {}
        self._thread = threading.get_ident()

    def refs(self) -> tuple[tuple[str, weakref.ref, Any], ...]:
        return tuple(self._refs.values())

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return _declared(m) is not None or super().is_leaf_module(m, module_qualified_name)

    def getattr(self, attr: str, attr_val: Any, parameter_proxy_cache: dict[str, Any]) -> Any:
        if threading.get_ident() != self._thread:  # a module used by another thread
            return attr_val
        if isinstance(attr_val, Tensor) and not isinstance(attr_val, nn.Parameter):
            # NOTE: torch.func.functional_call puts plain tensors in place of parameters. fx
            # would store them as constants, and later calls would go on using them.
            for name, tensor in self.root.named_parameters():
                if tensor is attr_val:
                    if name not in parameter_proxy_cache:
                        proxy = self.create_proxy("get_attr", name, (), {})
                        parameter_proxy_cache[name] = proxy
                    return parameter_proxy_cache[name]
        return super().getattr(attr, attr_val, parameter_proxy_cache)

    def call_module(self, m: nn.Module, forward: Callable, args: Any, kwargs: Any) -> Any:
        if threading.get_ident() != self._thread:
            return forward(*args, **kwargs)
        outer = self._path
        self._path = self.path_of_module(m)
        self._refs[self._path] = (self._path, weakref.ref(m), _forward_of(m))
        try:
            return super().call_module(m, forward, args, kwargs)
        finally:
            self._path = outer

    def proxy(self, node: fx.Node) -> fx.Proxy:
        return _Proxy(node, self)

    def create_node(self, *args: Any, **kwargs: Any) -> fx.Node:
        node = super().create_node(*args, **kwargs)
        node.meta["cmpool_path"] = self._path or "body"
        source = _user_line()
        if source is not None:
            node.meta["cmpool_source"] = source
        return node


_TORCH_DIR = os.path.dirname(torch.__file__)


def _user_line() -> str | None:
    """The innermost frame outside torch and this file: the user's code."""
    for frame in reversed(traceback.extract_stack()):
        if not frame.filename.startswith(_TORCH_DIR) and frame.filename != __file__:
            return f"{frame.filename}:{frame.lineno}: {frame.line}"
    return None


_SPATIAL_LAYERS = (conv._ConvNd, pooling._MaxPoolNd, pooling._AvgPoolNd)


def _infer_ndim(root: nn.Module, graph: fx.Graph) -> int:
    for node in graph.nodes:
        if node.op == "call_module":
            module = root.get_submodule(node.target)
            declared = _declared(module)
            if declared is not None:
                return declared.ndim
            if _is_parametrized_custom(module):
                raise ValueError(
                    f"{node.target} ({type(module).__name__}) {_PARAMETRIZED_REASON}. "
                    f"{_PARAMETRIZED_FIX}"
                )
            if isinstance(module, _SPATIAL_LAYERS):
                return _layer_ndim(module)
        elif node.op == "call_function" and node.target in _FUNCTIONAL_NDIM:
            return _FUNCTIONAL_NDIM[node.target]
    raise ValueError(
        "Cannot tell how many spatial dims the body has: it has no conv or pooling layer. "
        "Pass geometry=cmpool.Geometry(...) explicitly."
    )


_PARAMETRIZED_REASON = (
    "is not a torch layer, but has a parametrization (torch.nn.utils.parametrize), and torch.fx "
    "does not look into such modules"
)
_PARAMETRIZED_FIX = (
    "Parametrize a torch layer instead, e.g. nn.Conv1d, or wrap the module in one declared with "
    "@cmpool.local(receptive_field=..., stride=...), or pass strict=False and geometry= to rely "
    "on empirical probes instead."
)


def _is_parametrized_custom(module: nn.Module) -> bool:
    """
    Whether `module` is not torch's own and `register_parametrization` changed its class.
    """
    # The new class is a subclass of the original one.
    return parametrize.is_parametrized(module) and not (
        type(module).__mro__[1].__module__.startswith("torch.nn")
    )


def _layer_ndim(module: nn.Module) -> int:
    if isinstance(module, conv._ConvNd):
        return len(module.kernel_size)
    return int(type(module).__name__[-2])  # MaxPool2d -> 2


################################################################################
# Abstract values
################################################################################

_BATCH = "batch"
_FEATURE = "feature"


@dataclass(frozen=True)
class _Tensor:
    """
    A tensor derived from the input. `axes` labels each axis: _BATCH, _FEATURE,
    or the index of a spatial dim.
    """

    axes: tuple[int | str, ...]
    geometry: Geometry


@dataclass(frozen=True)
class _Size:
    """
    A number or constant tensor derived from the input's shape; `varies` if it
    depends on a spatial size or the batch size, which differ between tiles and
    the whole input. `at` gives its value for a number of channels, or _UNKNOWN.
    """

    varies: bool
    at: Callable[[int], Any]


@dataclass(frozen=True)
class _Parts:
    """
    The result of splitting a tensor along a feature axis: every part has the
    same abstract value.
    """

    part: _Tensor


class _Unknown:
    """
    A constant that could not be evaluated.
    """


_UNKNOWN = _Unknown()
_DERIVED = (_Tensor, _Size, _Parts)


def _leaves(value: Any) -> list[Any]:
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in _leaves(item)]
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in _leaves(item)]
    if isinstance(value, slice):
        return _leaves((value.start, value.stop, value.step))
    return [value]


def _writes_in_place(node: fx.Node, root: nn.Module) -> bool:
    if node.op == "call_module":
        return bool(getattr(root.get_submodule(str(node.target)), "inplace", False))
    if node.op == "call_method":
        return str(node.target).endswith("_") and node.target != "requires_grad_"
    return node.target in _IN_PLACE_OPERATORS or bool(node.kwargs.get("inplace", False))


def _describe(axes: Sequence[int | str]) -> str:
    names = [a if isinstance(a, str) else f"spatial {a}" for a in axes]
    return "(" + ", ".join(names) + ")"


def _is_index_list(item: Any) -> bool:
    """Whether `item` picks positions along one axis: a list or 1D tensor of ints."""
    if isinstance(item, Tensor):
        return item.dim() == 1 and not item.is_floating_point() and item.dtype != torch.bool
    return isinstance(item, (list, tuple)) and all(type(i) is int for i in item)


def _bind(
    args: Sequence[Any], kwargs: dict[str, Any], names: Sequence[str], **defaults: Any
) -> list[Any]:
    """
    Values of the parameters `names`, from positional args, kwargs, then defaults.
    """
    out = []
    for i, name in enumerate(names):
        if i < len(args):
            out.append(args[i])
        elif name in kwargs:
            out.append(kwargs[name])
        else:
            out.append(defaults[name])
    return out


################################################################################
# Allowlist
################################################################################

# fmt: off
_POINTWISE_NAMES = {
    "abs", "neg", "negative", "exp", "exp2", "expm1", "log", "log1p", "log2", "log10", "sqrt",
    "rsqrt", "square", "sin", "cos", "tan", "sinh", "cosh", "tanh", "asin", "acos", "atan",
    "asinh", "acosh", "atanh", "sigmoid", "relu", "sign", "sgn", "floor", "ceil", "round",
    "trunc", "frac", "reciprocal", "erf", "erfc", "erfinv", "clamp", "clip", "clamp_min",
    "clamp_max", "add", "sub", "subtract", "mul", "multiply", "div", "divide", "true_divide",
    "floor_divide", "remainder", "fmod", "pow", "float_power", "maximum", "minimum", "fmax",
    "fmin", "where", "lerp", "addcmul", "addcdiv", "logaddexp", "logaddexp2", "atan2", "hypot",
    "eq", "ne", "lt", "le", "gt", "ge", "logical_and", "logical_or", "logical_not",
    "logical_xor", "nan_to_num", "masked_fill", "copysign", "xlogy", "logit", "sinc",
}
_POINTWISE_FUNCTIONS: set[Any] = {
    getattr(torch, name) for name in _POINTWISE_NAMES if hasattr(torch, name)
} | {
    F.relu, F.relu6, F.leaky_relu, F.elu, F.selu, F.celu, F.gelu, F.silu, F.mish, F.sigmoid,
    F.tanh, F.hardtanh, F.hardsigmoid, F.hardswish, F.logsigmoid, F.softplus, F.softsign,
    F.tanhshrink, F.softshrink, F.hardshrink, F.threshold,
    operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv,
    operator.mod, operator.pow, operator.neg, operator.pos, operator.abs, operator.eq,
    operator.ne, operator.lt, operator.le, operator.gt, operator.ge, operator.and_,
    operator.or_, operator.xor, operator.invert, operator.iadd, operator.isub, operator.imul,
    operator.itruediv, operator.ifloordiv, operator.imod, operator.ipow, operator.iand,
    operator.ior, operator.ixor,
}
_IN_PLACE_OPERATORS = (
    operator.iadd, operator.isub, operator.imul, operator.itruediv, operator.ifloordiv,
    operator.imod, operator.ipow, operator.iand, operator.ior, operator.ixor, operator.ilshift,
    operator.irshift,
)
_DIVISIONS = {"div", "divide", "true_divide", "truediv", "itruediv", "remainder", "fmod", "mod",
              "imod"}
_POWERS = {"pow", "float_power", "ipow"}
# Operations with an infinite derivative somewhere, often at 0, by the value that their inputs
# get past each sample's end (`_masked_graph`): one where all derivatives are finite.
_SINGULAR: dict[str, float] = dict.fromkeys(
    {"sqrt", "rsqrt", "log", "log1p", "log2", "log10", "logit", "xlogy", "asin", "acos", "atanh",
     "erfinv", "reciprocal", "addcdiv", "atan2", "hypot"} | _POWERS, 0.5
) | dict.fromkeys(_DIVISIONS, 1.0) | {"acosh": 2.0}
_CAST_NAMES = {
    "to", "type", "float", "double", "half", "bfloat16", "long", "int", "short", "bool", "byte",
    "char", "contiguous", "clone", "detach", "type_as", "requires_grad_",
}
_REDUCE_NAMES = {"sum", "mean", "amax", "amin", "logsumexp", "nansum", "nanmean", "prod", "all",
                 "any"}
_RANDOM_NAMES = {"rand", "randn", "randint", "randperm", "normal", "bernoulli", "multinomial",
                 "poisson", "rand_like", "randn_like", "randint_like", "uniform_", "normal_",
                 "bernoulli_", "exponential_", "random_"}
_FUNCTIONAL_NDIM: dict[Any, int] = {
    F.conv1d: 1, F.conv2d: 2, F.conv3d: 3,
    F.max_pool1d: 1, F.max_pool2d: 2, F.max_pool3d: 3,
    F.avg_pool1d: 1, F.avg_pool2d: 2, F.avg_pool3d: 3,
}
_POINTWISE_MODULES = (
    nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.ELU, nn.SELU, nn.CELU, nn.GELU, nn.SiLU, nn.Mish,
    nn.Sigmoid, nn.Tanh, nn.Hardtanh, nn.Hardsigmoid, nn.Hardswish, nn.LogSigmoid, nn.Softplus,
    nn.Softsign, nn.Tanhshrink, nn.Softshrink, nn.Hardshrink, nn.Threshold, nn.Identity,
)
_VIEW_MODULES = (nn.Identity, nn.Flatten, nn.Unflatten, dropout._DropoutNd)
# fmt: on

_GLOBAL_REASON = "mixes information across spatial positions, so outputs are not local"
_GLOBAL_FIX = (
    "Remove it from the body (apply it after the pool), or declare a block with "
    "@cmpool.local if you know it is local."
)
_NORM_REASON = "normalizes across spatial positions, so outputs depend on the whole input"
_NORM_FIX = (
    "Use LayerNorm over channels, or declare the block with @cmpool.local if you know it's local."
)
_RESAMPLE_REASON = "resamples its input, so output positions do not map to input windows"
_RESAMPLE_FIX = "Remove it from the body."
_COPY_PAD_REASON = (
    "pads by copying values (reflect/replicate), which cmpool does not support yet: at each "
    "sample's end the padding would have to copy that sample's values"
)
_CIRCULAR_REASON = (
    "pads circularly, so the first outputs read the last inputs and outputs are not local"
)
_PAD_MODE_FIX = "Pad with zeros or a constant (padding_mode='zeros', mode='constant')."
_SIZE_REASON = (
    "uses the input's spatial size or batch size (e.g. positional encodings or size-dependent "
    "slicing), so outputs depend on position, on the input size or on the other samples"
)
_UNKNOWN_FIX = (
    "If it is local, position-independent and deterministic, wrap it in a module declared "
    "with @cmpool.local(receptive_field=..., stride=...), or pass strict=False and geometry= "
    "to rely on empirical probes instead."
)
# fmt: off
_REJECTED_MODULES: tuple[tuple[tuple[type, ...], str, str], ...] = (
    ((nn.GroupNorm, nn.modules.instancenorm._InstanceNorm), _NORM_REASON, _NORM_FIX),
    ((pooling._AdaptiveMaxPoolNd, pooling._AdaptiveAvgPoolNd, nn.MultiheadAttention,
      nn.TransformerEncoderLayer, nn.TransformerDecoderLayer, nn.TransformerEncoder,
      nn.TransformerDecoder, nn.Transformer, nn.modules.rnn.RNNBase),
     _GLOBAL_REASON, _GLOBAL_FIX),
    ((conv._ConvTransposeNd, nn.Upsample), _RESAMPLE_REASON, _RESAMPLE_FIX),
    ((padding_layers._ReflectionPadNd, padding_layers._ReplicationPadNd), _COPY_PAD_REASON,
     _PAD_MODE_FIX),
    ((padding_layers._CircularPadNd,), _CIRCULAR_REASON, _PAD_MODE_FIX),
)
_REJECTED_FUNCTIONS: dict[Any, tuple[str, str]] = {
    F.group_norm: (_NORM_REASON, _NORM_FIX),
    F.instance_norm: (_NORM_REASON, _NORM_FIX),
    F.batch_norm: (
        "is functional batch norm, whose train/eval mode cannot be checked",
        "Use an nn.BatchNorm module.",
    ),
    F.dropout: ("is functional dropout, whose mode cannot be checked", "Use nn.Dropout."),
    F.dropout1d: ("is functional dropout, whose mode cannot be checked", "Use nn.Dropout1d."),
    F.dropout2d: ("is functional dropout, whose mode cannot be checked", "Use nn.Dropout2d."),
    F.dropout3d: ("is functional dropout, whose mode cannot be checked", "Use nn.Dropout3d."),
    F.alpha_dropout: ("is functional dropout, whose mode cannot be checked",
                      "Use nn.AlphaDropout."),
    F.interpolate: (_RESAMPLE_REASON, _RESAMPLE_FIX),
    F.scaled_dot_product_attention: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_max_pool1d: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_max_pool2d: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_max_pool3d: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_avg_pool1d: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_avg_pool2d: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_avg_pool3d: (_GLOBAL_REASON, _GLOBAL_FIX),
}
_NUMPY_NAMES = {"axis": "dim", "keepdims": "keepdim", "axis0": "dim0", "axis1": "dim1"}
_RESHAPE_NAMES = {"view", "reshape"}
_RESHAPE_FIX = (
    "Use permute/transpose, or flatten/unflatten over feature axes only, or pass "
    "strict=False and geometry= to rely on empirical probes instead."
)
# fmt: on


################################################################################
# Interpreter
################################################################################


class _Interpreter:
    """
    Runs a traced graph over abstract values (module docstring).
    """

    def __init__(self, root: nn.Module, ndim: int) -> None:
        self.root = root
        self.ndim = ndim
        self.env: dict[fx.Node, Any] = {}
        self.mode_sensitive: dict[int, tuple[str, nn.Module]] = {}
        self.dropouts: list[Dropout] = []  # one per call
        self.padding: list[str] = []
        # Per tensor node: the memory it lives in, and which view of it.
        self.memory: dict[fx.Node, tuple[fx.Node, fx.Node]] = {}

    def run(self, graph: fx.Graph) -> Analysis:
        for node in graph.nodes:
            if node.op == "placeholder":
                axes = (_BATCH, _FEATURE, *range(self.ndim))
                value: Any = _Tensor(axes, identity(self.ndim))
            elif node.op == "get_attr":
                value = _fetch(self.root, node.target)
            elif node.op == "output":
                return self._output(node)
            else:
                args = fx.node.map_arg(node.args, self.env.__getitem__)
                kwargs = fx.node.map_arg(node.kwargs, self.env.__getitem__)
                value = self._call(node, tuple(args), dict(kwargs))
            self.env[node] = value
            self._track_memory(node)
        raise AssertionError("graph without output")

    def _track_memory(self, node: fx.Node) -> None:
        """
        Record which memory `node` lives in. If it writes in place, give the
        other names of the same tensor its new value, and reject later uses of
        other views of that memory: they would see part of the change.
        """
        source = next((n for n in node.all_input_nodes if n in self.memory), None)
        # Sizes are plain numbers: `n = x.shape[1]; n += 1` changes no tensor.
        number = isinstance(self.env[node], (_Size, int, float))
        if source is None or number or not self._returns_input_memory(node):
            self.memory[node] = (node, node)
            return
        memory, view = self.memory[source]
        if not _writes_in_place(node, self.root):
            self.memory[node] = (memory, node)
            return
        self.memory[node] = (memory, view)
        position = {n: i for i, n in enumerate(node.graph.nodes)}
        for other, (other_memory, other_view) in self.memory.items():
            if other_memory is not memory or other is node:
                continue
            if other_view is view:
                self.env[other] = self.env[node]
            elif any(position[user] > position[node] for user in other.users):
                self._fail(
                    node,
                    "modifies a tensor in place, and another view of the same memory is used later",
                    "Use the out-of-place version of the operation, or clone the tensor first.",
                )

    def _covers_its_memory(self, node: fx.Node) -> bool:
        """
        Whether each position of `node` has the same window as the memory it is stored
        in, which other operations may read through other views. Not for a crop.
        """
        memory, _ = self.memory[node]
        module = self.root.get_submodule(str(memory.target)) if memory.op == "call_module" else None
        if module is not None and _declared(module) is not None:
            return False  # an opaque module may return a view of its input
        value, whole = self.env[node], self.env[memory]
        value, whole = (v.part if isinstance(v, _Parts) else v for v in (value, whole))
        return isinstance(whole, _Tensor) and whole.geometry == value.geometry

    def _returns_input_memory(self, node: fx.Node) -> bool:
        """Whether the result is, or may be, (a view of) the first input's memory."""
        if _writes_in_place(node, self.root):
            return True
        if node.op == "call_module":
            return isinstance(self.root.get_submodule(str(node.target)), _VIEW_MODULES)
        if node.op == "call_method":
            return node.target != "clone" and _METHODS.get(str(node.target)) in _VIEW_HANDLERS
        if node.target in (operator.getitem, builtins.getattr):
            return True
        name = getattr(node.target, "__name__", "")
        return _FUNCTIONS.get(node.target) in _VIEW_HANDLERS or (
            name in _CAST_NAMES and name != "clone"
        )

    def _output(self, node: fx.Node) -> Analysis:
        out = fx.node.map_arg(node.args[0], self.env.__getitem__)
        expected = (_BATCH, _FEATURE, *range(self.ndim))
        if not isinstance(out, _Tensor) or out.axes != expected:
            got = _describe(out.axes) if isinstance(out, _Tensor) else type(out).__name__
            raise ValueError(
                f"body must return one tensor of shape (B, C_out, *spatial) with "
                f"{self.ndim} spatial dims in order, but it returns {got}. Permute "
                f"the channels to channels-first before returning."
            )
        return Analysis(
            out.geometry,
            tuple(self.mode_sensitive.values()),
            tuple(self.dropouts),
            padding=tuple(self.padding),
        )

    def _where(self, node: fx.Node) -> str:
        if node.op == "call_module":
            where = str(node.target)
            what = type(self.root.get_submodule(where)).__name__
        else:
            where = node.meta.get("cmpool_path", "body")
            what = _target_name(node)
        return f"{where} ({what})"

    def _fail(self, node: fx.Node, reason: str, fix: str) -> NoReturn:
        at = ""
        if node.op != "call_module" and "cmpool_source" in node.meta:
            at = f"\n  at {node.meta['cmpool_source']}"
        message = f"{self._where(node)} {reason}. {fix}{at}"
        if fix in (_UNKNOWN_FIX, _RESHAPE_FIX, _PARAMETRIZED_FIX):
            raise _Unproven(message, f"{self._where(node)} {reason}.{at}", self.padding)
        raise ValueError(message)

    def _layer(self, node: fx.Node, x: _Tensor, layer: Geometry, fill: float,
               avg: tuple | None = None) -> _Tensor:  # fmt: skip
        """
        Apply one conv, pool or pad layer. A padded one gets a mask in front of
        it in the traced graph (`_masked_graph`): fill is its pad value, and
        `avg` the avg pool settings whose divisor needs fixing.
        """
        y = _Tensor(x.axes, compose(x.geometry, layer))
        if layer.padded:
            source = next((n for n in node.all_input_nodes if self.env.get(n) is x), None)
            if source is None:
                self._fail(node, "is called with arguments cmpool cannot follow", _UNKNOWN_FIX)
            node.meta["cmpool_mask"] = (source, _counts(x.geometry), fill, avg,
                                        _counts(y.geometry))  # fmt: skip
            self.padding.append(self._where(node))
        return y

    def _pool_geometry(self, node: fx.Node, kernel: tuple[int, ...], stride: tuple[int, ...],
                       dilation: tuple[int, ...], padding: tuple[int, ...],
                       ceil_mode: bool) -> Geometry:  # fmt: skip
        try:
            return Geometry.conv(kernel, stride, dilation, padding, ceil_mode=ceil_mode)
        except ValueError as error:
            self._fail(node, f"has an invalid geometry ({error})", "Fix its arguments.")

    # -- dispatch ---------------------------------------------------------------

    def _call(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> Any:
        leaves = _leaves((args, kwargs))
        derived = [v for v in leaves if isinstance(v, _DERIVED)]
        name = _operation_name(node)
        if name in _RANDOM_NAMES:
            self._fail(node, "draws random numbers, so the body is not deterministic",
                       "Remove the randomness from the body.")  # fmt: skip
        if not derived:
            return self._constant(node, args, kwargs)
        if node.op == "call_module":
            return self._module(node, self.root.get_submodule(str(node.target)), args)

        has_tensor = any(isinstance(v, (_Tensor, _Parts)) for v in derived)
        varying_size = any(isinstance(v, _Size) and v.varies for v in derived)
        target = node.target
        of_size = isinstance(args[0] if args else None, _Size)
        if target is operator.getitem and not of_size:
            return self._getitem(node, args[0], args[1])
        if target is builtins.getattr and not of_size:
            return self._getattr(node, args[0], args[1])
        if not has_tensor:  # arithmetic on sizes, or a tensor made from them

            def at(channels: int) -> Any:
                known = fx.node.map_aggregate(
                    (args, kwargs), lambda v: v.at(channels) if isinstance(v, _Size) else v
                )
                if any(isinstance(v, _Unknown) for v in _leaves(known)):
                    return _UNKNOWN
                return self._constant(node, *known)

            return _Size(varying_size, at)
        if node.op == "call_method" and target in _RESHAPE_NAMES:
            # Before the size check: reshapes often pass sizes, and strict=False may allow them.
            self._fail(
                node,
                "reshapes, which cmpool cannot follow through spatial axes",
                _RESHAPE_FIX,
            )
        if varying_size:
            self._fail(node, _SIZE_REASON, "Make the body independent of the input and batch size.")
        if target is torch.where and len(args) + len(kwargs) == 1:
            self._fail(node, f"finds positions over the whole input, which {_GLOBAL_REASON}",
                       "Use the three-argument torch.where.")  # fmt: skip
        if kwargs.get("out") is not None:
            self._fail(node, "writes its result into another tensor (out=)",
                       "Use the returned tensor instead.")  # fmt: skip
        if target in _REJECTED_FUNCTIONS:
            self._fail(node, *_REJECTED_FUNCTIONS[target])

        if target in _POINTWISE_FUNCTIONS or (
            node.op == "call_method" and str(target).removesuffix("_") in _POINTWISE_NAMES
        ):
            return self._pointwise(node, leaves)
        # One spelling for the handlers: torch.f(input=x) as f(x), and numpy's names as torch's.
        kwargs = {_NUMPY_NAMES.get(k, k): v for k, v in kwargs.items()}
        if not args and "input" in kwargs:
            args = (kwargs.pop("input"),)
        if node.op == "call_method":
            assert isinstance(target, str)
            handler = _METHODS.get(target)
        else:
            handler = _FUNCTIONS.get(target)
            if handler is None and name in _CAST_NAMES and target is getattr(torch, name, None):
                handler = _Interpreter._cast
        if handler is None:
            self._fail(node, "is not on the static-analysis allowlist", _UNKNOWN_FIX)
        return handler(self, node, args, kwargs)

    def _constant(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> Any:
        try:
            with torch.no_grad():
                if node.op == "call_method":
                    return getattr(args[0], str(node.target))(*args[1:], **kwargs)
                if node.op == "call_module":
                    return self.root.get_submodule(str(node.target))(*args, **kwargs)
                assert callable(node.target)
                return node.target(*args, **kwargs)
        except _StateWrite as error:
            at = node.meta.get("cmpool_source")
            raise _StateWrite(f"{error}" + (f"\n  at {at}" if at else "")) from None
        except Exception:
            return _UNKNOWN

    def _at_some_size(self, size: _Size) -> Any:
        """
        The value of `size` for a number of channels where it can be evaluated,
        or _UNKNOWN. Only its shape is meaningful.
        """
        # NOTE: the analysis does not know the number of channels. Any does for `torch.arange(C)`
        # (480 has many divisors), but `self.scale.view(1, C, 1)` needs the size of `scale`.
        tensors = itertools.chain(self.root.parameters(), self.root.buffers())
        sizes = {n for t in tensors for n in (*t.shape, t.numel())}
        for channels in (480, *sorted(sizes, reverse=True)):
            value = size.at(channels)
            if not isinstance(value, _Unknown):
                return value
        return _UNKNOWN

    # -- modules ----------------------------------------------------------------

    def _module(self, node: fx.Node, module: nn.Module, args: tuple) -> _Tensor:
        if len(args) != 1 or not isinstance(args[0], _Tensor):
            self._fail(node, "is called with arguments cmpool cannot follow", _UNKNOWN_FIX)
        x = args[0]
        path = str(node.target)
        declared = _declared(module)
        if declared is not None:
            inner = _padded_modules(module)
            if inner:
                self._fail(
                    node,
                    f"is declared with @cmpool.local but pads inside ({inner[0]})",
                    "Declared modules must be unpadded: cmpool cannot see inside them to handle "
                    "padding at each sample's end. Let static analysis read the block instead",
                )
            self._channels_first(node, x, declared.ndim)
            for name, sub in module.named_modules():
                if isinstance(sub, (batchnorm._BatchNorm, dropout._DropoutNd)):
                    self._record(node, f"{path}.{name}" if name else path, sub)
            return _Tensor(x.axes, compose(x.geometry, declared))
        if "forward" in vars(module):
            self._fail(node, "has its forward replaced, so it is not torch's layer", _UNKNOWN_FIX)
        for types, reason, fix in _REJECTED_MODULES:
            if isinstance(module, types):
                self._fail(node, reason, fix)

        if isinstance(module, conv._ConvNd):
            ndim = len(module.kernel_size)
            self._channels_first(node, x, ndim)
            pad = _conv_padding(module.padding, module.kernel_size, module.dilation)
            layer = Geometry.conv(module.kernel_size, module.stride, module.dilation, pad)
            if layer.padded and module.padding_mode != "zeros":
                circular = module.padding_mode == "circular"
                self._fail(node, _CIRCULAR_REASON if circular else _COPY_PAD_REASON,
                           _PAD_MODE_FIX)  # fmt: skip
            return self._layer(node, x, layer, 0.0)
        if isinstance(module, (pooling._MaxPoolNd, pooling._AvgPoolNd)):
            ndim = _layer_ndim(module)
            if getattr(module, "return_indices", False):
                self._fail(node, "returns indices", "Use return_indices=False in the body.")
            self._channels_first(node, x, ndim)
            kernel = _tuple(module.kernel_size, ndim)
            stride = _tuple(module.stride or module.kernel_size, ndim)
            padding = _tuple(module.padding, ndim)
            dilation = _tuple(getattr(module, "dilation", 1), ndim)
            layer = self._pool_geometry(
                node, kernel, stride, dilation, padding, bool(module.ceil_mode)
            )
            if isinstance(module, pooling._MaxPoolNd):
                return self._layer(node, x, layer, -float("inf"))
            avg = (kernel, stride, padding, module.ceil_mode, module.count_include_pad,
                   getattr(module, "divisor_override", None))  # fmt: skip
            return self._layer(node, x, layer, 0.0, avg)
        if isinstance(module, padding_layers._ConstantPadNd):
            return self._pad(node, (x, module.padding, "constant", module.value), {})
        if isinstance(module, _POINTWISE_MODULES):
            return x
        if isinstance(module, nn.PReLU):
            if module.num_parameters > 1:
                self._feature_axis(node, x, 1)
            return x
        if isinstance(module, batchnorm._BatchNorm):
            if not module.track_running_stats:
                self._fail(
                    node,
                    "has track_running_stats=False, so it uses batch statistics even in eval "
                    "mode and samples interact",
                    "Use track_running_stats=True, or LayerNorm over channels.",
                )
            self._feature_axis(node, x, 1)
            self._record(node, path, module)
            return x
        if isinstance(module, dropout._DropoutNd):
            node.meta["cmpool_dropout"] = (len(self.dropouts), x.axes, x.geometry.stride)
            problem = None
            if isinstance(module, tuple(CHANNELWISE)):
                ndim = CHANNELWISE[type(module)] or self.ndim
                if ndim != self.ndim:
                    problem = f"is for {ndim} spatial dims, but the body works on {self.ndim}"
                elif x.axes != (_BATCH, _FEATURE, *range(ndim)):
                    problem = (
                        f"drops whole channels only of a channels-first (B, C, *spatial) input, "
                        f"but here the axes are {_describe(x.axes)}"
                    )
            self.dropouts.append(Dropout(path, module, problem))
            return x
        if isinstance(module, (nn.Softmax, nn.LogSoftmax, nn.Softmin)):
            if module.dim is None:
                self._fail(node, "has dim=None", "Pass the channel dim explicitly.")
            self._feature_axis(node, x, module.dim)
            return x
        if isinstance(module, nn.GLU):
            self._feature_axis(node, x, module.dim)
            return x
        if isinstance(module, nn.Linear):
            self._feature_axis(node, x, -1)
            return x
        if isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
            for d in range(1, len(module.normalized_shape) + 1):
                self._feature_axis(node, x, -d)
            return x
        if isinstance(module, nn.Embedding):
            return _Tensor((*x.axes, _FEATURE), x.geometry)
        if isinstance(module, nn.Flatten):
            return self._flatten(node, (x, module.start_dim, module.end_dim), {})
        if isinstance(module, nn.Unflatten):
            return self._unflatten(node, (x, module.dim, module.unflattened_size), {})
        if _is_parametrized_custom(module):
            self._fail(node, _PARAMETRIZED_REASON, _PARAMETRIZED_FIX)
        self._fail(node, "is not on the static-analysis allowlist", _UNKNOWN_FIX)

    def _record(self, node: fx.Node, path: str, module: nn.Module) -> None:
        self.mode_sensitive[id(module)] = (path, module)

    # -- checks -------------------------------------------------------------------

    def _channels_first(self, node: fx.Node, x: _Tensor, ndim: int) -> None:
        if ndim != self.ndim:
            self._fail(
                node,
                f"has {ndim} spatial dims, but the body works on {self.ndim}",
                "Use layers with the same number of spatial dims throughout.",
            )
        expected = (_BATCH, _FEATURE, *range(ndim))
        if x.axes != expected:
            self._fail(
                node,
                f"expects input of shape (B, C, *spatial), but here the axes are "
                f"{_describe(x.axes)}",
                "Permute to channels-first before it.",
            )

    def _axis(self, node: fx.Node, x: _Tensor, dim: Any) -> int:
        if not isinstance(dim, int) or not -len(x.axes) <= dim < len(x.axes):
            self._fail(node, f"uses dim={dim!r}, which cmpool cannot follow", _UNKNOWN_FIX)
        return dim % len(x.axes)

    def _feature_axis(self, node: fx.Node, x: _Tensor, dim: Any) -> int:
        d = self._axis(node, x, dim)
        if x.axes[d] == _BATCH:
            self._fail(node, f"works along the batch axis (dim={dim}), so samples interact",
                       "Work along a channel axis instead.")  # fmt: skip
        if x.axes[d] != _FEATURE:
            self._fail(
                node,
                f"works along a spatial axis (dim={dim}, axes {_describe(x.axes)}), "
                f"which {_GLOBAL_REASON}",
                "Work along a channel axis instead, or permute so the channels are where "
                "it expects them.",
            )
        return d

    # -- pointwise and merges -------------------------------------------------------

    def _pointwise(self, node: fx.Node, leaves: list[Any]) -> _Tensor:
        tensors = [
            v.part if isinstance(v, _Parts) else v
            for v in leaves
            if isinstance(v, (_Tensor, _Parts))
        ]
        geometry = tensors[0].geometry
        for t in tensors[1:]:
            geometry = self._merge(node, geometry, t.geometry)
        made = [self._at_some_size(v) for v in leaves if isinstance(v, _Size)]
        constants = [v for v in (*leaves, *made) if isinstance(v, Tensor)]
        rank = max(len(t.axes) for t in tensors)
        if any(c.dim() > rank for c in constants):
            self._fail(node, "broadcasts the input against a constant with more dims",
                       _UNKNOWN_FIX)  # fmt: skip
        axes: list[int | str | None] = [None] * rank
        for t in tensors:
            for i, label in enumerate(t.axes):
                j = rank - len(t.axes) + i
                if axes[j] is not None and axes[j] != label:
                    self._fail(
                        node,
                        f"lines up axes that differ ({_describe(t.axes)} against the other "
                        f"operands); spatial axes must not be mixed",
                        "Make the operands' layouts match.",
                    )
                axes[j] = label
        for c in constants:
            for i, size in enumerate(c.shape):
                label = axes[rank - c.dim() + i]
                assert label is not None
                if label != _FEATURE and size != 1:
                    # The size of a constant made from the number of channels is a stand-in.
                    sized = any(c is m for m in made)
                    what = "made from its sizes" if sized else f"of shape {tuple(c.shape)}"
                    self._fail(
                        node,
                        f"combines the input with a constant {what} that "
                        f"varies along the {_describe([label])[1:-1]} axis, so outputs depend "
                        f"on position",
                        "Remove positional parameters from the body, or give them size 1 "
                        "along spatial axes.",
                    )
        if any(isinstance(v, _Unknown) for v in (*leaves, *made)):
            self._fail(node, "combines the input with a value cmpool could not evaluate",
                       _UNKNOWN_FIX)  # fmt: skip
        labels = tuple(a for a in axes if a is not None)
        assert len(labels) == rank
        name = _operation_name(node).removesuffix("_")
        source = node.args[0] if node.args else None
        first = self.env[source] if isinstance(source, fx.Node) else None
        # Not for `h / 2` or `h ** 2`, whose derivatives are finite everywhere.
        harmless = len(tensors) == 1 and first is tensors[0] and (
            name in _DIVISIONS
            or (name in _POWERS and isinstance(leaves[1], (int, float)) and leaves[1] >= 1)
        )  # fmt: skip
        if name in _SINGULAR and not harmless:
            # NOTE: a / b needs only b masked: a's derivative 1 / b is finite then, and the
            # mask drops b's gradient. In `h / h.norm(dim=1, keepdim=True)`, b is much smaller.
            divisor = node.args[1] if name in _DIVISIONS and len(node.args) > 1 else None
            sources = [divisor] if isinstance(divisor, fx.Node) else node.all_input_nodes
            inputs = [(n, self.env[n]) for n in sources]
            node.meta["cmpool_singular"] = (
                _SINGULAR[name],
                [
                    (n, t.geometry, t.axes, self._covers_its_memory(n))
                    for n, t in inputs
                    if isinstance(t, _Tensor)
                ],
            )
        return _Tensor(labels, geometry)

    def _cat(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        tensors, dim = _bind(args, kwargs, ("tensors", "dim"), dim=0)
        if isinstance(tensors, _Parts):  # e.g. cat(x.chunk(2, 1)[::-1], 1)
            tensors = [tensors]
        values = [t.part if isinstance(t, _Parts) else t for t in tensors]
        if not all(isinstance(t, _Tensor) for t in values):
            self._fail(node, "concatenates the input with a constant", _UNKNOWN_FIX)
        first = values[0]
        stack = node.target in (torch.stack, "stack")
        if stack:
            self._axis(node, _Tensor((*first.axes, _FEATURE), first.geometry), dim)
        else:
            self._feature_axis(node, first, dim)
        geometry = first.geometry
        for t in values[1:]:
            if t.axes != first.axes:
                self._fail(
                    node,
                    f"joins tensors with different layouts ({_describe(first.axes)} and "
                    f"{_describe(t.axes)})",
                    "Make the layouts match.",
                )
            geometry = self._merge(node, geometry, t.geometry)
        if not stack:
            return _Tensor(first.axes, geometry)
        d = dim % (len(first.axes) + 1)
        return _Tensor((*first.axes[:d], _FEATURE, *first.axes[d:]), geometry)

    def _merge(self, node: fx.Node, a: Geometry, b: Geometry) -> Geometry:
        try:
            return merge_branches(a, b)
        except ValueError:
            self._fail(
                node,
                f"merges branches with different output grids ({a} and {b})",
                "Give every branch the same stride and number of outputs, e.g. crop the skip "
                "branch of an unpadded residual block with x[..., a:-b], or pad both branches "
                "alike",
            )

    # -- layout -------------------------------------------------------------------

    def _cast(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> Any:
        return args[0]

    def _permute(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        x = self._tensor(node, args[0])
        if "dims" in kwargs:
            dims = kwargs["dims"]
        elif len(args) == 2 and not isinstance(args[1], int):
            dims = args[1]
        else:
            dims = args[1:]
        dims = [self._axis(node, x, d) for d in dims]
        if sorted(dims) != list(range(len(x.axes))):
            self._fail(node, f"has an invalid permutation {dims}", "Fix the permutation.")
        return _Tensor(tuple(x.axes[d] for d in dims), x.geometry)

    def _transpose(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        x, a, b = _bind(args, kwargs, ("input", "dim0", "dim1"))
        x = self._tensor(node, x)
        a, b = self._axis(node, x, a), self._axis(node, x, b)
        axes = list(x.axes)
        axes[a], axes[b] = axes[b], axes[a]
        return _Tensor(tuple(axes), x.geometry)

    def _movedim(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        x, source, destination = _bind(args, kwargs, ("input", "source", "destination"))
        x = self._tensor(node, x)
        source = [source] if isinstance(source, int) else list(source)
        destination = [destination] if isinstance(destination, int) else list(destination)
        source = [self._axis(node, x, d) for d in source]
        destination = [self._axis(node, x, d) for d in destination]
        rest = iter(a for i, a in enumerate(x.axes) if i not in source)
        placed = dict(zip(destination, (x.axes[s] for s in source), strict=True))
        axes = tuple(placed[i] if i in placed else next(rest) for i in range(len(x.axes)))
        return _Tensor(axes, x.geometry)

    def _unsqueeze(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        x, dim = _bind(args, kwargs, ("input", "dim"))
        x = self._tensor(node, x)
        d = self._axis(node, _Tensor((*x.axes, _FEATURE), x.geometry), dim)
        return _Tensor((*x.axes[:d], _FEATURE, *x.axes[d:]), x.geometry)

    def _squeeze(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        x, dim = _bind(args, kwargs, ("input", "dim"), dim=None)
        x = self._tensor(node, x)
        if dim is None:
            self._fail(node, "squeezes without a dim, which could remove a spatial or batch "
                       "axis of size 1", "Pass the dim to squeeze.")  # fmt: skip
        dims = {self._feature_axis(node, x, d) for d in ([dim] if isinstance(dim, int) else dim)}
        return _Tensor(tuple(a for i, a in enumerate(x.axes) if i not in dims), x.geometry)

    def _flatten(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        x, start, end = _bind(args, kwargs, ("input", "start_dim", "end_dim"), start_dim=0,
                              end_dim=-1)  # fmt: skip
        x = self._tensor(node, x)
        start, end = self._axis(node, x, start), self._axis(node, x, end)
        if start == end:
            return x
        for d in range(start, end + 1):
            self._feature_axis(node, x, d)
        return _Tensor((*x.axes[:start], _FEATURE, *x.axes[end + 1 :]), x.geometry)

    def _unflatten(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        x, dim, sizes = _bind(args, kwargs, ("input", "dim", "sizes"))
        x = self._tensor(node, x)
        d = self._axis(node, x, dim)
        if len(sizes) == 1:
            return x
        self._feature_axis(node, x, d)
        return _Tensor((*x.axes[:d], *[_FEATURE] * len(sizes), *x.axes[d + 1 :]), x.geometry)

    def _split(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Parts:
        x, _, dim = _bind(args, kwargs, ("input", "sections", "dim"), sections=None, dim=0)
        x = self._tensor(node, x)
        self._feature_axis(node, x, dim)
        return _Parts(x)

    def _unbind(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Parts:
        x, dim = _bind(args, kwargs, ("input", "dim"), dim=0)
        x = self._tensor(node, x)
        d = self._feature_axis(node, x, dim)
        return _Parts(_Tensor(x.axes[:d] + x.axes[d + 1 :], x.geometry))

    def _getattr(self, node: fx.Node, x: Any, name: str) -> Any:
        x = self._tensor(node, x)
        if name == "shape":
            return tuple(_Size(a != _FEATURE, lambda channels: channels) for a in x.axes)
        if name == "ndim":
            return len(x.axes)
        if name in ("mT", "mH"):
            return _Tensor((*x.axes[:-2], x.axes[-1], x.axes[-2]), x.geometry)
        if name in ("T", "H"):
            return _Tensor(tuple(reversed(x.axes)), x.geometry)
        if name == "data":
            return x
        # Concrete stand-ins: only the shapes of constants matter.
        if name == "dtype":
            return torch.get_default_dtype()
        if name == "device":
            return torch.device("cpu")
        self._fail(node, f"reads the attribute {name!r}", _UNKNOWN_FIX)

    def _size(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> Any:
        x, dim = _bind(args, kwargs, ("input", "dim"), dim=None)
        shape = self._getattr(node, x, "shape")
        return shape if dim is None else shape[self._axis(node, x, dim)]

    def _dim(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> int:
        return len(self._tensor(node, args[0]).axes)

    def _getitem(self, node: fx.Node, x: Any, index: Any) -> Any:
        if isinstance(x, _Parts):
            return x if isinstance(index, slice) else x.part
        if not isinstance(x, _Tensor):
            if any(isinstance(v, _DERIVED) for v in _leaves(index)):
                self._fail(node, "indexes with a value derived from the input", _UNKNOWN_FIX)
            return x[index]
        if any(isinstance(v, _Size) and v.varies for v in _leaves(index)):
            self._fail(node, _SIZE_REASON, "Make the body independent of the input and batch size.")
        index = index if isinstance(index, tuple) else (index,)
        consumed = sum(1 for i in index if i is not None and i is not Ellipsis)
        ellipses = [i for i, item in enumerate(index) if item is Ellipsis]
        if consumed > len(x.axes) or len(ellipses) > 1:
            self._fail(node, "has an invalid index", "Fix the index.")
        fill = (slice(None),) * (len(x.axes) - consumed)
        at = ellipses[0] if ellipses else len(index)
        index = index[:at] + fill + index[at + 1 :]
        # Next to another list or an int, a list may move its axis to the front.
        lists = sum(1 for i in index if i is not None and not isinstance(i, slice))
        axes: list[int | str] = []
        left = [0] * self.ndim
        right = [0] * self.ndim
        position = 0
        for item in index:
            if item is None:
                axes.append(_FEATURE)
                continue
            label = x.axes[position]
            position += 1
            if isinstance(item, slice) and (item == slice(None) or label == _FEATURE):
                axes.append(label)
            elif label == _FEATURE and isinstance(item, int) and not isinstance(item, bool):
                pass  # drops the axis
            elif label == _FEATURE and lists == 1 and _is_index_list(item):
                axes.append(label)
            elif label == _FEATURE:
                self._fail(node, f"indexes a channel axis with {item!r}", _UNKNOWN_FIX)
            elif label == _BATCH:
                self._fail(node, "indexes the batch axis, so samples interact",
                           "Index channel or spatial axes only.")  # fmt: skip
            else:
                assert isinstance(label, int)
                start = item.start if isinstance(item, slice) else None
                stop = item.stop if isinstance(item, slice) else None
                constant = (
                    isinstance(item, slice)
                    and item.step in (None, 1)
                    and (start is None or (isinstance(start, int) and start >= 0))
                    and (stop is None or (isinstance(stop, int) and stop < 0))
                )
                if not constant:
                    self._fail(
                        node,
                        f"indexes spatial axis {label} with {item!r}, which depends on the "
                        f"input size or position",
                        "Only constant crops x[..., a:-b] are allowed on spatial axes.",
                    )
                left[label] += start or 0
                right[label] += -stop if stop else 0
                axes.append(label)
        geometry = x.geometry
        if any(left) or any(right):
            geometry = compose(geometry, crop(left, right))
        return _Tensor(tuple(axes), geometry)

    def _tensor(self, node: fx.Node, x: Any) -> _Tensor:
        if isinstance(x, _Parts):
            return x.part
        if not isinstance(x, _Tensor):
            self._fail(node, "is applied to a value cmpool cannot follow", _UNKNOWN_FIX)
        return x

    # -- channel ops --------------------------------------------------------------

    def _along(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        """Shape-preserving ops along one dim: softmax, normalize, cumsum, glu."""
        defaults = {
            F.normalize: (("input", "p", "dim"), {"p": 2.0, "dim": 1}),
            F.glu: (("input", "dim"), {"dim": -1}),
        }
        names, values = defaults.get(node.target, (("input", "dim"), {}))
        bound = _bind(args, kwargs, names, **values)
        x = self._tensor(node, bound[0])
        dim = bound[-1]
        if dim is None:
            self._fail(node, "has dim=None", "Pass the channel dim explicitly.")
        self._feature_axis(node, x, dim)
        return x

    def _reduce(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> Any:
        target = node.target
        name = target if isinstance(target, str) else getattr(target, "__name__", "")
        if name in ("max", "min") and len(args) > 1 and isinstance(args[1], (_Tensor, Tensor)):
            return self._pointwise(node, _leaves((args, kwargs)))
        x, dim, keepdim = _bind(args, kwargs, ("input", "dim", "keepdim"), dim=None,
                                keepdim=False)  # fmt: skip
        x = self._tensor(node, x)
        if dim is None or (not isinstance(dim, int) and len(dim) == 0):  # torch: () means all
            self._fail(node, f"reduces over all axes, which {_GLOBAL_REASON}",
                       "Reduce over channel axes only (pass dim).")  # fmt: skip
        dims = {self._feature_axis(node, x, d) for d in ([dim] if isinstance(dim, int) else dim)}
        if keepdim:
            out = x
        else:
            out = _Tensor(tuple(a for i, a in enumerate(x.axes) if i not in dims), x.geometry)
        if name in ("max", "min", "median"):
            return (out, out)  # values, indices
        return out

    def _linear(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        matmul = node.target in (torch.matmul, operator.matmul, "matmul")
        x, weight = _bind(args, kwargs, ("input", "other" if matmul else "weight"))
        if not isinstance(x, _Tensor) or isinstance(weight, _DERIVED):
            self._fail(node, "multiplies values derived from the input with each other along "
                       "an axis", _UNKNOWN_FIX)  # fmt: skip
        if any(isinstance(v, _DERIVED) for v in _leaves((args[2:], kwargs.get("bias")))):
            self._fail(node, "has a bias derived from the input", "Add it after the layer.")
        self._feature_axis(node, x, -1)
        if isinstance(weight, Tensor) and weight.dim() == 1:
            return _Tensor(x.axes[:-1], x.geometry)
        if not matmul:
            return x
        if not isinstance(weight, Tensor):
            self._fail(node, "multiplies by a value cmpool could not evaluate", _UNKNOWN_FIX)
        # A stack of matrices: its leading dims line up with x's axes before the last two.
        leading = weight.shape[:-2]
        if len(leading) > len(x.axes) - 2:
            self._fail(node, "broadcasts the input against a constant with more dims",
                       _UNKNOWN_FIX)  # fmt: skip
        for label, size in zip(reversed(x.axes[:-2]), reversed(leading), strict=False):
            if label != _FEATURE and size != 1:
                self._fail(
                    node,
                    f"multiplies by a different matrix at each position along the "
                    f"{_describe([label])[1:-1]} axis",
                    "Use the same matrix everywhere.",
                )
        return x

    def _layer_norm(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        x, shape = _bind(args, kwargs, ("input", "normalized_shape"))
        x = self._tensor(node, x)
        for d in range(1, len(_tuple(shape, 1)) + 1):
            self._feature_axis(node, x, -d)
        return x

    def _embedding(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        x = self._tensor(node, args[0])
        return _Tensor((*x.axes, _FEATURE), x.geometry)

    # -- functional convs and pools -------------------------------------------------

    def _conv(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        x, weight, _, stride, padding, dilation = _bind(
            args, kwargs, ("input", "weight", "bias", "stride", "padding", "dilation"),
            bias=None, stride=1, padding=0, dilation=1,
        )  # fmt: skip
        x = self._tensor(node, x)
        if not isinstance(weight, Tensor):
            self._fail(node, "has a weight derived from the input", _UNKNOWN_FIX)
        ndim = weight.dim() - 2
        self._channels_first(node, x, ndim)
        kernel, dilation = tuple(weight.shape[2:]), _tuple(dilation, ndim)
        pad = _conv_padding(padding, kernel, dilation)
        layer = Geometry.conv(kernel, _tuple(stride, ndim), dilation, pad)
        return self._layer(node, x, layer, 0.0)

    def _pool(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        ndim = _FUNCTIONAL_NDIM[node.target]
        is_max = node.target in (F.max_pool1d, F.max_pool2d, F.max_pool3d)
        names = ("input", "kernel_size", "stride", "padding")
        if is_max:
            names += ("dilation", "ceil_mode", "return_indices")
        else:
            names += ("ceil_mode", "count_include_pad", "divisor_override")
        bound = _bind(args, kwargs, names, stride=None, padding=0, dilation=1, ceil_mode=False,
                      return_indices=False, count_include_pad=True,
                      divisor_override=None)  # fmt: skip
        x, kernel, stride, padding = bound[:4]
        dilation = bound[4] if is_max else 1
        ceil_mode = bound[5] if is_max else bound[4]
        # NOTE: no return_indices check: torch dispatches return_indices=True to
        # max_poolNd_with_indices, which is not allowlisted.
        x = self._tensor(node, x)
        self._channels_first(node, x, ndim)
        kernel = _tuple(kernel, ndim)
        stride = kernel if stride is None or stride == [] else _tuple(stride, ndim)
        padding = _tuple(padding, ndim)
        layer = self._pool_geometry(node, kernel, stride, _tuple(dilation, ndim), padding,
                                    ceil_mode)  # fmt: skip
        if is_max:
            return self._layer(node, x, layer, -float("inf"))
        return self._layer(node, x, layer, 0.0,
                           (kernel, stride, padding, ceil_mode, bound[5], bound[6]))  # fmt: skip

    def _pad(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        x, pad, mode, value = _bind(args, kwargs, ("input", "pad", "mode", "value"),
                                    mode="constant", value=None)  # fmt: skip
        x = self._tensor(node, x)
        if mode != "constant":
            self._fail(node, _CIRCULAR_REASON if mode == "circular" else _COPY_PAD_REASON,
                       _PAD_MODE_FIX)  # fmt: skip
        pad = list(pad)
        if len(pad) % 2 or len(pad) > 2 * self.ndim:
            self._fail(node, f"pads {len(pad) // 2} dims, more than the spatial ones",
                       "Pad spatial dims only.")  # fmt: skip
        if min(pad, default=0) < 0:
            self._fail(node, "crops with negative padding",
                       "Crop with slicing (x[..., a:-b]) instead.")  # fmt: skip
        self._channels_first(node, x, self.ndim)
        # F.pad lists (left, right) pairs from the last dim backwards.
        pairs = []
        for d in range(self.ndim):
            i = self.ndim - 1 - d
            pairs.append((pad[2 * i], pad[2 * i + 1]) if 2 * i + 1 < len(pad) else (0, 0))
        layer = Geometry.conv((1,) * self.ndim, padding=pairs)
        return self._layer(node, x, layer, 0.0 if value is None else float(value))


################################################################################
# Traced graph with masks
################################################################################


def _masked_graph(root: nn.Module, graph: fx.Graph) -> fx.GraphModule:
    """
    Copy of the traced graph, called as (x, ends, masks, starts), with a mask in front
    of each padded op, a divisor fix after each padded avg pool and a
    `SeededDropout` in place of each dropout call (`Analysis.graph`). With
    `ends=None`, for a slice inside every sample, the masks of padded ops and
    the fixes do nothing.
    The inputs of an operation with infinite derivatives (`_SINGULAR`) are masked,
    too (of a division, only the divisor), by `_mask_singular`: past a sample's
    end, and where they read the slice's own padding, they are often 0, and
    backward would multiply an infinite derivative by the zero gradient of the
    dropped outputs, giving NaN.
    A padded max pool's outputs past the sample's end are set to 0 after it: a
    window there may hold only masked -inf, and -inf would turn into NaN in
    gradients downstream, even though those outputs are dropped.
    """
    first = next(n for n in graph.nodes if n.op == "placeholder")
    with graph.inserting_after(first):
        ends = graph.placeholder("ends", default_value=None)
    with graph.inserting_after(ends):
        masks = graph.placeholder("masks", default_value=None)
    with graph.inserting_after(masks):
        starts = graph.placeholder("starts", default_value=None)
    with graph.inserting_after(starts):  # not x itself, whose memory it would keep
        size = graph.call_function(_spatial_size, (first,))
    # NOTE: all masks first, then the divisor fixes: a fix redirects the pool's
    # users, which would hide the pool from a later mask looking for its input.
    fixes = []
    for node in list(graph.nodes):
        singular, inputs = node.meta.get("cmpool_singular", (0.0, ()))
        for source, geometry, axes, overwrite in inputs:
            # NOTE: an operation that writes in place must still write to its input's memory.
            in_place = source in node.args[:1] and _writes_in_place(node, root)
            with graph.inserting_before(node):
                masked = graph.call_function(
                    _mask_singular,
                    (source, ends, starts, size, _counts(geometry), _own_padding(geometry),
                     axes, singular, in_place, overwrite),
                )  # fmt: skip
            node.replace_input_with(source, masked)
        spec = node.meta.get("cmpool_mask")
        if spec is None:
            continue
        source, counts, fill, avg, out = spec
        with graph.inserting_before(node):
            masked = graph.call_function(_mask_end, (source, ends, counts, fill))
        node.replace_input_with(source, masked)
        if avg is not None and avg[-1] is None:  # no divisor_override
            fixes.append((node, _avg_divisor, (masked, ends, counts, avg)))
        elif fill == -float("inf"):
            fixes.append((node, _clear_padding, (ends, out, counts)))
    for node, fix, args in fixes:
        with graph.inserting_after(node):
            fixed = graph.call_function(fix, (node, *args))
        node.replace_all_uses_with(fixed, delete_user_cb=lambda user, f=fixed: user is not f)
    graph.lint()
    module = fx.GraphModule(root, graph)
    for node in module.graph.nodes:
        if "cmpool_dropout" in node.meta:
            site, axes, stride = node.meta["cmpool_dropout"]
            layer = root.get_submodule(str(node.target))
            node.target = f"cmpool_dropout_{site}"
            node.args, node.kwargs = (node.all_input_nodes[0], masks), {}
            module.add_submodule(node.target, SeededDropout(layer, site, axes, stride))
    module.recompile()
    return module


def _counts(geometry: Geometry) -> tuple[tuple[int, int], ...]:
    """
    (shift, stride) per dim: a sample ending at e, relative to a slice start on
    the stride grid, has floor((e + shift) / stride) positions here. Samples
    are at least the body's min_size long (the pool pads or rejects shorter
    ones), so no layer before this one is empty.
    """
    return tuple(
        (left + right - r + s, s)
        for (left, right), r, s in zip(
            geometry.padding, geometry.receptive_field, geometry.stride, strict=True
        )
    )


def _own_padding(geometry: Geometry) -> tuple[tuple[int, int, int], ...]:
    """
    (lead, shift, stride) per dim: the first `lead` positions here have windows
    that begin before the slice does, and in a slice of size n, those from
    floor((n + shift) / stride) on have windows that end after it.
    """
    return tuple(
        (-(-left // s), left - r + s, s)
        for (left, _), r, s in zip(
            geometry.padding, geometry.receptive_field, geometry.stride, strict=True
        )
    )


def _spatial_size(x: Tensor) -> tuple[int, ...]:
    return tuple(x.shape[2:])


def _valid(ends: Tensor, counts: tuple[tuple[int, int], ...]) -> Tensor:
    """
    (B, ndim) number of positions of each sample at a layer, relative to the
    slice start (`_counts`); can be negative for samples that end before it.
    """
    # NOTE: python scalars, not torch.tensor(..., device=...): a copy from host
    # memory would synchronize the stream on every call.
    return torch.stack(
        [torch.div(ends[:, d] + shift, stride, rounding_mode="floor")
         for d, (shift, stride) in enumerate(counts)], dim=1,
    )  # fmt: skip


def _mask_end(
    x: Tensor,
    ends: Tensor | None,
    counts: tuple[tuple[int, int], ...],
    fill: float,
) -> Tensor:
    """
    Set the positions of x (B, C, *spatial) past each sample's end to `fill`, the
    next op's pad value, so that op pads there as it would at the sample's real
    end. Does nothing if `ends` is None: x ends before every sample does.
    """
    if ends is None:
        return x
    valid = _valid(ends, counts)
    B, ndim = valid.shape
    keep = torch.ones((), dtype=torch.bool, device=x.device)
    for d in range(ndim):
        n = x.shape[2 + d]
        limit = valid[:, d].view([B, 1] + [1] * ndim)
        position = torch.arange(n, device=x.device).view(
            [n if a == 2 + d else 1 for a in range(2 + ndim)]
        )
        keep = keep & (position < limit)
    return x.masked_fill(~keep, fill)


def _mask_singular(
    x: Tensor,
    ends: Tensor | None,
    starts: Tensor | tuple[tuple[int, int | None], ...] | None,
    size: tuple[int, ...],
    counts: tuple[tuple[int, int], ...],
    own_padding: tuple[tuple[int, int, int], ...],
    axes: tuple[int | str, ...],
    fill: float,
    in_place: bool,
    overwrite: bool,
) -> Tensor:
    """
    Set the positions of x that no kept output reads to `fill`, where the next
    op's derivatives are finite: those past each sample's end, and those whose
    windows reach into the slice's own padding, which the input does not have.

    Args:
        ends: (B, ndim) sample ends relative to the slice.
        starts: (B, ndim) position of each slice in the input. Or (start, end) per
            dim, if all slices start at the same place: `end` is where the samples
            end, relative to the slice, if they all end there or all after the
            slice; else None, and `ends` is read. None for a whole input.
        size: Spatial size of the slice.
        counts, own_padding: `_counts` and `_own_padding` of x's geometry.
        axes: The layout of x (`_Tensor.axes`).
        in_place: Whether the next op writes to x, so it must stay the same tensor.
        overwrite: Whether nothing else needs these positions of x's memory
            (`_Interpreter._covers_its_memory`). If not, x is copied first.
    """
    if (ends is None and starts is None) or not (torch.is_grad_enabled() and x.is_floating_point()):
        return x  # only the gradients need it
    # NOTE: a masked copy of x would cost up to a quarter of a training step. Writing to x itself is
    # safe, also if other operations read or saved it: these positions feed no kept output, so
    # their gradients are 0, whatever finite value they hold. `.data` as autograd need not know.
    compiling = torch.compiler.is_compiling()
    if not (compiling or overwrite or in_place):
        x = x.clone()
    data = x if compiling else x.data
    if not compiling:
        for axis, label in enumerate(axes):
            if label == _FEATURE and x.stride(axis) == 0 and x.shape[axis] > 1:
                data = data.narrow(axis, 0, 1)  # expanded: all entries share memory
    if isinstance(starts, tuple):  # much cheaper than a mask
        for d, (start, end) in enumerate(starts):
            lead, shift, stride = own_padding[d]
            axis = axes.index(d)
            n = x.shape[axis]
            if start and lead:
                data.narrow(axis, 0, min(lead, n)).fill_(fill)
            if end is None:
                continue
            if end <= size[d]:  # the samples have their own padding there
                shift, stride = counts[d]
            stop = min(max((min(end, size[d]) + shift) // stride, 0), n)
            if stop < n:
                data.narrow(axis, stop, n - stop).fill_(fill)
        if starts[0][1] is not None:
            return x
    assert ends is not None
    valid = _valid(ends, counts)
    B, ndim = valid.shape
    keep = torch.ones((), dtype=torch.bool, device=x.device)
    for d in range(ndim):
        n = x.shape[axes.index(d)]
        per_sample = [B if a == _BATCH else 1 for a in axes]
        limit = valid[:, d]
        lead, shift, stride = own_padding[d]
        if starts is not None:  # a sample that ends in the slice has its own padding there
            limit = limit.masked_fill(ends[:, d] > size[d], (size[d] + shift) // stride)
        limit = limit.view(per_sample)
        position = torch.arange(n, device=x.device).view([n if a == d else 1 for a in axes])
        keep = keep & (position < limit)
        if isinstance(starts, Tensor) and lead:
            keep = keep & ((position >= lead) | (starts[:, d] == 0).view(per_sample))
    if compiling:
        return x.masked_fill_(~keep, fill) if in_place else x.masked_fill(~keep, fill)
    data.masked_fill_(~keep, fill)
    return x


def _clear_padding(y: Tensor, ends: Tensor | None, out: tuple[tuple[int, int], ...],
                   counts: tuple[tuple[int, int], ...]) -> Tensor:  # fmt: skip
    """
    Set a padded max pool's outputs that may hold only masked -inf to 0: those
    past each sample's end (`out`), and all of a sample that ends before this
    slice starts (no positions left at the pool's input, `counts`), whose first
    outputs would read what comes before the slice.
    """
    if ends is None:
        return y
    ended = (_valid(ends, counts) <= 0).any(dim=1)
    y = _mask_end(y, ends, out, 0.0)
    return y.masked_fill(ended.view(-1, *[1] * (y.dim() - 1)), 0.0)


def _avg_divisor(y: Tensor, x: Tensor, ends: Tensor | None, counts: tuple[tuple[int, int], ...],
                 avg: tuple) -> Tensor:  # fmt: skip
    """
    Rescale an avg pool's output from the divisor it used on this slice to the
    one it would use at each sample's real end.

    torch divides by the window's overlap with [-p, n + p) (count_include_pad)
    or with [0, n) (not), where n is the input size; past the end, masked zeros
    add nothing to the sum, so only the divisor differs.
    """
    if ends is None:  # the divisors differ only at outputs that `run_tile` crops off
        return y
    kernel, stride, padding, _, include, _ = avg
    valid = _valid(ends, counts)
    B, ndim = valid.shape
    # NOTE: at least float32 (int / int gives the default dtype), y's if higher.
    dtype = torch.promote_types(y.dtype, torch.float32)
    scale = torch.ones((), dtype=dtype, device=y.device)
    for d in range(ndim):
        k, s, p, n = kernel[d], stride[d], padding[d], x.shape[2 + d]
        start = torch.arange(y.shape[2 + d], device=y.device) * s - p  # (n_out,)
        end = valid[:, d : d + 1]  # (B, 1)
        if include:
            used = torch.clamp(start + k, max=n + p) - start
            want = torch.minimum(start + k, end + p) - start
        else:
            used = torch.clamp(start + k, max=n) - torch.clamp(start, min=0)
            want = torch.minimum(start + k, end) - torch.clamp(start, min=0)
        shape = [B] + [1] * ndim
        shape[1 + d] = y.shape[2 + d]
        scale = scale * (used.to(dtype) / want.clamp(min=1).to(dtype)).view(shape)
    return y * scale.unsqueeze(1).to(y.dtype)


def _conv_padding(padding: Any, kernel: Sequence[int], dilation: Any) -> list[tuple[int, int]]:
    """
    A conv's padding as (left, right) pairs; "same" puts the odd element on
    the right, as torch does.
    """
    ndim = len(kernel)
    if padding == "valid":
        return [(0, 0)] * ndim
    if padding == "same":
        total = [d * (k - 1) for k, d in zip(kernel, _tuple(dilation, ndim), strict=True)]
        return [(t // 2, t - t // 2) for t in total]
    return [(p, p) for p in _tuple(padding, ndim)]


def _tuple(value: Any, ndim: int) -> tuple[int, ...]:
    if isinstance(value, int):
        return (value,) * ndim
    out = tuple(value)
    return out * ndim if len(out) == 1 else out


def _fetch(root: nn.Module, target: str) -> Any:
    value: Any = root
    for part in target.split("."):
        value = getattr(value, part)
    return value


def _operation_name(node: fx.Node) -> str:
    return str(node.target if node.op == "call_method" else getattr(node.target, "__name__", ""))


def _target_name(node: fx.Node) -> str:
    if node.op == "call_method":
        return f"Tensor.{node.target}"
    target = node.target
    module = getattr(target, "__module__", None) or "torch"
    name = getattr(target, "__name__", str(target))
    module = {"torch.nn.functional": "F", "_operator": "operator"}.get(module, module)
    return f"{module}.{name}"


# fmt: off
_I = _Interpreter
_FUNCTIONS: dict[Any, Callable[..., Any]] = {
    torch.permute: _I._permute, torch.transpose: _I._transpose, torch.swapaxes: _I._transpose,
    torch.swapdims: _I._transpose, torch.movedim: _I._movedim, torch.moveaxis: _I._movedim,
    torch.unsqueeze: _I._unsqueeze, torch.squeeze: _I._squeeze, torch.flatten: _I._flatten,
    torch.unflatten: _I._unflatten, torch.cat: _I._cat, torch.concat: _I._cat,
    torch.concatenate: _I._cat, torch.stack: _I._cat, torch.chunk: _I._split,
    torch.split: _I._split, torch.tensor_split: _I._split, torch.unbind: _I._unbind,
    torch.softmax: _I._along, torch.log_softmax: _I._along, F.softmax: _I._along,
    F.log_softmax: _I._along, F.softmin: _I._along, F.normalize: _I._along, F.glu: _I._along,
    torch.cumsum: _I._along, torch.cumprod: _I._along,
    torch.max: _I._reduce, torch.min: _I._reduce, torch.argmax: _I._reduce,
    torch.argmin: _I._reduce, torch.median: _I._reduce,
    F.linear: _I._linear, torch.matmul: _I._linear, operator.matmul: _I._linear,
    F.layer_norm: _I._layer_norm, F.rms_norm: _I._layer_norm, F.embedding: _I._embedding,
    F.conv1d: _I._conv, F.conv2d: _I._conv, F.conv3d: _I._conv,
    F.max_pool1d: _I._pool, F.max_pool2d: _I._pool, F.max_pool3d: _I._pool,
    F.avg_pool1d: _I._pool, F.avg_pool2d: _I._pool, F.avg_pool3d: _I._pool,
    F.pad: _I._pad,
} | {getattr(torch, name): _I._reduce for name in _REDUCE_NAMES}
_METHODS: dict[str, Callable[..., Any]] = {
    "permute": _I._permute, "transpose": _I._transpose, "swapaxes": _I._transpose,
    "swapdims": _I._transpose, "movedim": _I._movedim, "moveaxis": _I._movedim,
    "unsqueeze": _I._unsqueeze, "squeeze": _I._squeeze, "flatten": _I._flatten,
    "unflatten": _I._unflatten, "chunk": _I._split, "split": _I._split,
    "tensor_split": _I._split, "unbind": _I._unbind, "softmax": _I._along,
    "log_softmax": _I._along, "cumsum": _I._along, "cumprod": _I._along,
    "max": _I._reduce, "min": _I._reduce, "argmax": _I._reduce, "argmin": _I._reduce,
    "median": _I._reduce, "matmul": _I._linear, "size": _I._size, "dim": _I._dim,
    "ndimension": _I._dim,
} | {name: _I._reduce for name in _REDUCE_NAMES} | {name: _I._cast for name in _CAST_NAMES}
_VIEW_HANDLERS = {
    _I._permute, _I._transpose, _I._movedim, _I._unsqueeze, _I._squeeze, _I._flatten,
    _I._unflatten, _I._split, _I._unbind, _I._cast,
}
# fmt: on
