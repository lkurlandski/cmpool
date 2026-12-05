"""
Static analysis of bodies (body-validation.md section 2).

The body is traced with torch.fx and its graph is interpreted abstractly. Each
value derived from the input records which of its axes are the batch axis,
spatial axes or feature axes, and the geometry (receptive field and stride) of
its spatial positions relative to the input. Only allowlisted operations are
accepted; anything else raises a `ValueError` naming the module path, the reason
and a fix. Values not derived from the input (parameters, constants) are
evaluated for real, so their shapes can be checked when they meet the input.
"""

from __future__ import annotations

import builtins
import operator
import os
import traceback
import warnings
import weakref
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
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
from torch.nn.modules import pooling

from cmpool._geometry import Geometry

__all__ = [
    "Analysis",
    "analyze",
    "local",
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
    (B, C_out, *m) like any body. The declaration applies to this exact class,
    not to subclasses.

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
class Analysis:
    """
    Result of `analyze`.

    Attributes:
        geometry: Receptive field and stride of the body.
        mode_sensitive: (path, module) of every BatchNorm and Dropout the body
            calls (all of them in the body if not `proven`). They must be in
            eval mode whenever the body is pooled.
        proven: Static analysis proved the body valid. If False (only with
            `strict=False`), the geometry is the user's and probes must check it.
    """

    geometry: Geometry
    mode_sensitive: tuple[tuple[str, nn.Module], ...]
    proven: bool = True


# body -> requested ndim (None: inferred) -> analysis. Weak keys: an entry dies with its body.
_ANALYSES: weakref.WeakKeyDictionary[nn.Module, dict[int | None, Analysis | _Unproven]] = (
    weakref.WeakKeyDictionary()
)


class _Unproven(ValueError):
    """
    The body uses something static analysis cannot follow (as opposed to
    something known to be invalid). `strict=False` turns it into a warning,
    which states only `problem` (the fix offers strict=False).
    """

    def __init__(self, message: str, problem: str) -> None:
        super().__init__(message)
        self.problem = problem


def analyze(
    body: nn.Module,
    *,
    ndim: int | None = None,
    geometry: Geometry | None = None,
    strict: bool = True,
) -> Analysis:
    """
    Prove that `body` is a valid body and infer its geometry.

    The result is cached per body, so modify a body before its first use, not
    after.

    Args:
        body: The body module.
        ndim: Number of spatial dims. None infers it from the body's conv and
            pooling layers (or from `geometry`).
        geometry: Expected geometry. If given, it must match the inferred one.
        strict: If False, a body that uses operations the analysis cannot
            follow is accepted with a warning (but bodies with known-invalid
            operations are still rejected). `geometry` is then required, and
            the result is not `proven`.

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
    cached = _ANALYSES.setdefault(body, {})
    if ndim not in cached:
        root = _Root(body)
        try:
            graph = _Tracer().trace(root)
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
                    cached[inferred] = _Interpreter(root, inferred).run(graph)
                except _Unproven as error:
                    cached[inferred] = error
            cached[ndim] = cached[inferred]
    analysis = cached[ndim]
    if isinstance(analysis, _Unproven):
        if strict:
            raise ValueError(str(analysis))
        if geometry is None:
            raise ValueError(
                f"{analysis}\nWith strict=False, pass geometry= as well: static analysis "
                f"could not infer it."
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
        return Analysis(geometry, modules, proven=False)
    if geometry is not None and geometry != analysis.geometry:
        raise ValueError(
            f"geometry={geometry} does not match {analysis.geometry}, which static analysis "
            f"inferred from the body. Leave geometry out to use the inferred one."
        )
    return analysis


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


class _Tracer(fx.Tracer):
    """
    fx tracer that treats @cmpool.local modules as leaves and records the
    path of the module whose forward created each node.
    """

    def __init__(self) -> None:
        super().__init__()
        self._path = ""

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return _declared(m) is not None or super().is_leaf_module(m, module_qualified_name)

    def call_module(self, m: nn.Module, forward: Callable, args: Any, kwargs: Any) -> Any:
        outer = self._path
        self._path = self.path_of_module(m)
        try:
            return super().call_module(m, forward, args, kwargs)
        finally:
            self._path = outer

    def create_node(self, *args: Any, **kwargs: Any) -> fx.Node:
        node = super().create_node(*args, **kwargs)
        node.meta["cmpool_path"] = self._path or "body"
        # The innermost frame outside torch and this file: the user's code.
        for frame in reversed(traceback.extract_stack()):
            if not frame.filename.startswith(_TORCH_DIR) and frame.filename != __file__:
                node.meta["cmpool_source"] = f"{frame.filename}:{frame.lineno}: {frame.line}"
                break
        return node


_TORCH_DIR = os.path.dirname(torch.__file__)
_SPATIAL_LAYERS = (conv._ConvNd, pooling._MaxPoolNd, pooling._AvgPoolNd)


def _infer_ndim(root: nn.Module, graph: fx.Graph) -> int:
    for node in graph.nodes:
        if node.op == "call_module":
            module = root.get_submodule(node.target)
            declared = _declared(module)
            if declared is not None:
                return declared.ndim
            if isinstance(module, _SPATIAL_LAYERS):
                return _layer_ndim(module)
        elif node.op == "call_function" and node.target in _FUNCTIONAL_NDIM:
            return _FUNCTIONAL_NDIM[node.target]
    raise ValueError(
        "Cannot tell how many spatial dims the body has: it has no conv or pooling layer. "
        "Pass geometry=cmpool.Geometry(...) explicitly."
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
    An int derived from the input's shape; `spatial` if it depends on a spatial
    size.
    """

    spatial: bool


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


def _describe(axes: Sequence[int | str]) -> str:
    names = [a if isinstance(a, str) else f"spatial {a}" for a in axes]
    return "(" + ", ".join(names) + ")"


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
    operator.itruediv,
}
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
_PADDING_REASON = (
    "pads its input or resamples it, and padded bodies are not supported yet: tiles "
    "would see padding at tile edges that are not the input's edges"
)
_PADDING_FIX = "Use padding=0 (ceil_mode=False) and pad the input yourself if you need borders."
_SIZE_REASON = (
    "uses the input's spatial size (e.g. positional encodings or size-dependent slicing), so "
    "outputs depend on position or on the input size"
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
    ((conv._ConvTransposeNd, nn.Upsample, nn.modules.padding._ConstantPadNd,
      nn.modules.padding._ReflectionPadNd, nn.modules.padding._ReplicationPadNd,
      nn.modules.padding._CircularPadNd),
     _PADDING_REASON, _PADDING_FIX),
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
    F.pad: (_PADDING_REASON, _PADDING_FIX),
    F.interpolate: (_PADDING_REASON, _PADDING_FIX),
    F.scaled_dot_product_attention: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_max_pool1d: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_max_pool2d: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_max_pool3d: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_avg_pool1d: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_avg_pool2d: (_GLOBAL_REASON, _GLOBAL_FIX),
    F.adaptive_avg_pool3d: (_GLOBAL_REASON, _GLOBAL_FIX),
}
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

    def run(self, graph: fx.Graph) -> Analysis:
        for node in graph.nodes:
            if node.op == "placeholder":
                axes = (_BATCH, _FEATURE, *range(self.ndim))
                value: Any = _Tensor(axes, Geometry.identity(self.ndim))
            elif node.op == "get_attr":
                value = _fetch(self.root, node.target)
            elif node.op == "output":
                return self._output(node)
            else:
                args = fx.node.map_arg(node.args, self.env.__getitem__)
                kwargs = fx.node.map_arg(node.kwargs, self.env.__getitem__)
                value = self._call(node, tuple(args), dict(kwargs))
            self.env[node] = value
        raise AssertionError("graph without output")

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
        return Analysis(out.geometry, tuple(self.mode_sensitive.values()))

    def _fail(self, node: fx.Node, reason: str, fix: str) -> NoReturn:
        if node.op == "call_module":
            where = str(node.target)
            what = type(self.root.get_submodule(where)).__name__
        else:
            where = node.meta.get("cmpool_path", "body")
            what = _target_name(node)
        at = ""
        if node.op != "call_module" and "cmpool_source" in node.meta:
            at = f"\n  at {node.meta['cmpool_source']}"
        message = f"{where} ({what}) {reason}. {fix}{at}"
        if fix in (_UNKNOWN_FIX, _RESHAPE_FIX):
            raise _Unproven(message, f"{where} ({what}) {reason}.{at}")
        raise ValueError(message)

    # -- dispatch ---------------------------------------------------------------

    def _call(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> Any:
        leaves = _leaves((args, kwargs))
        derived = [v for v in leaves if isinstance(v, _DERIVED)]
        name = str(
            node.target if node.op == "call_method" else getattr(node.target, "__name__", "")
        )
        if name in _RANDOM_NAMES:
            self._fail(node, "draws random numbers, so the body is not deterministic",
                       "Remove the randomness from the body.")  # fmt: skip
        if not derived:
            return self._constant(node, args, kwargs)
        if node.op == "call_module":
            return self._module(node, self.root.get_submodule(str(node.target)), args)

        has_tensor = any(isinstance(v, (_Tensor, _Parts)) for v in derived)
        spatial_size = any(isinstance(v, _Size) and v.spatial for v in derived)
        target = node.target
        if target is operator.getitem:
            return self._getitem(node, args[0], args[1])
        if target is builtins.getattr:
            return self._getattr(node, args[0], args[1])
        if not has_tensor:  # arithmetic on sizes
            return _Size(spatial_size)
        if node.op == "call_method" and target in _RESHAPE_NAMES:
            # Before the size check: reshapes often pass sizes, and strict=False may allow them.
            self._fail(
                node,
                "reshapes, which cmpool cannot follow through spatial axes",
                _RESHAPE_FIX,
            )
        if spatial_size:
            self._fail(node, _SIZE_REASON, "Make the body independent of the input size.")
        if target is torch.where and len(args) + len(kwargs) == 1:
            self._fail(node, f"finds positions over the whole input, which {_GLOBAL_REASON}",
                       "Use the three-argument torch.where.")  # fmt: skip
        if target in _REJECTED_FUNCTIONS:
            self._fail(node, *_REJECTED_FUNCTIONS[target])

        if target in _POINTWISE_FUNCTIONS or (
            node.op == "call_method" and str(target).removesuffix("_") in _POINTWISE_NAMES
        ):
            return self._pointwise(node, leaves)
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
        except Exception:
            return _UNKNOWN

    # -- modules ----------------------------------------------------------------

    def _module(self, node: fx.Node, module: nn.Module, args: tuple) -> _Tensor:
        if len(args) != 1 or not isinstance(args[0], _Tensor):
            self._fail(node, "is called with arguments cmpool cannot follow", _UNKNOWN_FIX)
        x = args[0]
        path = str(node.target)
        declared = _declared(module)
        if declared is not None:
            self._channels_first(node, x, declared.ndim)
            for name, sub in module.named_modules():
                if isinstance(sub, (batchnorm._BatchNorm, dropout._DropoutNd)):
                    self._record(node, f"{path}.{name}" if name else path, sub)
            return _Tensor(x.axes, x.geometry.then(declared))
        for types, reason, fix in _REJECTED_MODULES:
            if isinstance(module, types):
                self._fail(node, reason, fix)

        if isinstance(module, conv._ConvNd):
            if isinstance(module.padding, str):
                padded = module.padding != "valid"
            else:
                padded = any(p != 0 for p in module.padding)
            if padded:
                self._fail(node, _PADDING_REASON, _PADDING_FIX)
            self._channels_first(node, x, len(module.kernel_size))
            layer = Geometry.conv(module.kernel_size, module.stride, module.dilation)
            return _Tensor(x.axes, x.geometry.then(layer))
        if isinstance(module, (pooling._MaxPoolNd, pooling._AvgPoolNd)):
            ndim = _layer_ndim(module)
            padding = getattr(module, "padding", 0)
            if any(p != 0 for p in _tuple(padding, ndim)) or getattr(module, "ceil_mode", False):
                self._fail(node, _PADDING_REASON, _PADDING_FIX)
            if getattr(module, "return_indices", False):
                self._fail(node, "returns indices", "Use return_indices=False in the body.")
            self._channels_first(node, x, ndim)
            stride = module.stride or module.kernel_size
            layer = Geometry.conv(
                _tuple(module.kernel_size, ndim),
                _tuple(stride, ndim),
                _tuple(getattr(module, "dilation", 1), ndim),
            )
            return _Tensor(x.axes, x.geometry.then(layer))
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
            self._record(node, path, module)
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
            if t.geometry != geometry:
                self._fail(
                    node,
                    f"merges branches with different geometry ({geometry} and {t.geometry})",
                    "Give every branch the same receptive field and stride, e.g. crop the "
                    "skip branch of a residual block with x[..., a:-b].",
                )
        constants = [v for v in leaves if isinstance(v, Tensor)]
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
                    self._fail(
                        node,
                        f"combines the input with a constant of shape {tuple(c.shape)} that "
                        f"varies along the {_describe([label])[1:-1]} axis, so outputs depend "
                        f"on position",
                        "Remove positional parameters from the body, or give them size 1 "
                        "along spatial axes.",
                    )
        if any(isinstance(v, _Unknown) for v in leaves):
            self._fail(node, "combines the input with a value cmpool could not evaluate",
                       _UNKNOWN_FIX)  # fmt: skip
        labels = tuple(a for a in axes if a is not None)
        assert len(labels) == rank
        return _Tensor(labels, geometry)

    def _cat(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        tensors, dim = _bind(args, kwargs, ("tensors", "dim"), dim=0)
        values = [t.part if isinstance(t, _Parts) else t for t in tensors]
        if not all(isinstance(t, _Tensor) for t in values):
            self._fail(node, "concatenates the input with a constant", _UNKNOWN_FIX)
        first = values[0]
        stack = node.target in (torch.stack, "stack")
        if stack:
            self._axis(node, _Tensor((*first.axes, _FEATURE), first.geometry), dim)
        else:
            self._feature_axis(node, first, dim)
        for t in values[1:]:
            if t.axes != first.axes or t.geometry != first.geometry:
                self._fail(
                    node,
                    f"joins tensors with different layouts or geometry ({_describe(first.axes)} "
                    f"{first.geometry} and {_describe(t.axes)} {t.geometry})",
                    "Give every branch the same receptive field and stride (crop with "
                    "x[..., a:-b]).",
                )
        if not stack:
            return first
        d = dim % (len(first.axes) + 1)
        return _Tensor((*first.axes[:d], _FEATURE, *first.axes[d:]), first.geometry)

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
        x, _, dim = _bind(args, kwargs, ("input", "sections", "dim"), dim=0)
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
            return tuple(_Size(isinstance(a, int)) for a in x.axes)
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
            return x.part
        if not isinstance(x, _Tensor):
            if any(isinstance(v, _DERIVED) for v in _leaves(index)):
                self._fail(node, "indexes with a value derived from the input", _UNKNOWN_FIX)
            return x[index]
        if any(isinstance(v, _Size) and v.spatial for v in _leaves(index)):
            self._fail(node, _SIZE_REASON, "Make the body independent of the input size.")
        index = index if isinstance(index, tuple) else (index,)
        consumed = sum(1 for i in index if i is not None and i is not Ellipsis)
        ellipses = [i for i, item in enumerate(index) if item is Ellipsis]
        if consumed > len(x.axes) or len(ellipses) > 1:
            self._fail(node, "has an invalid index", "Fix the index.")
        fill = (slice(None),) * (len(x.axes) - consumed)
        at = ellipses[0] if ellipses else len(index)
        index = index[:at] + fill + index[at + 1 :]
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
            geometry = geometry.then(Geometry.crop(left, right))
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
            "glu": (("input", "dim"), {"dim": -1}),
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
        if dim is None:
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
        x, weight = _bind(args, kwargs, ("input", "weight"))
        if not isinstance(x, _Tensor) or isinstance(weight, _DERIVED):
            self._fail(node, "multiplies values derived from the input with each other along "
                       "an axis", _UNKNOWN_FIX)  # fmt: skip
        self._feature_axis(node, x, -1)
        if node.target in (torch.matmul, operator.matmul, "matmul") and weight.dim() == 1:
            return _Tensor(x.axes[:-1], x.geometry)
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
        if isinstance(padding, str):
            padded = padding != "valid"
        else:
            padded = any(p != 0 for p in _tuple(padding, ndim))
        if padded:
            self._fail(node, _PADDING_REASON, _PADDING_FIX)
        self._channels_first(node, x, ndim)
        layer = Geometry.conv(tuple(weight.shape[2:]), _tuple(stride, ndim), _tuple(dilation, ndim))
        return _Tensor(x.axes, x.geometry.then(layer))

    def _pool(self, node: fx.Node, args: tuple, kwargs: dict[str, Any]) -> _Tensor:
        ndim = _FUNCTIONAL_NDIM[node.target]
        is_max = node.target in (F.max_pool1d, F.max_pool2d, F.max_pool3d)
        names = ("input", "kernel_size", "stride", "padding")
        names += ("dilation", "ceil_mode", "return_indices") if is_max else ("ceil_mode",)
        bound = _bind(args, kwargs, names, stride=None, padding=0, dilation=1, ceil_mode=False,
                      return_indices=False)  # fmt: skip
        x, kernel, stride, padding = bound[:4]
        dilation = bound[4] if is_max else 1
        ceil_mode = bound[5] if is_max else bound[4]
        x = self._tensor(node, x)
        if any(p != 0 for p in _tuple(padding, ndim)) or ceil_mode:
            self._fail(node, _PADDING_REASON, _PADDING_FIX)
        if is_max and bound[6]:
            self._fail(node, "returns indices", "Use return_indices=False in the body.")
        self._channels_first(node, x, ndim)
        kernel = _tuple(kernel, ndim)
        stride = kernel if stride is None or stride == [] else _tuple(stride, ndim)
        layer = Geometry.conv(kernel, stride, _tuple(dilation, ndim))
        return _Tensor(x.axes, x.geometry.then(layer))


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
} | {getattr(torch, name): _I._reduce for name in _REDUCE_NAMES}
_METHODS: dict[str, Callable[..., Any]] = {
    "permute": _I._permute, "transpose": _I._transpose, "swapaxes": _I._transpose,
    "swapdims": _I._transpose, "movedim": _I._movedim, "moveaxis": _I._movedim,
    "unsqueeze": _I._unsqueeze, "squeeze": _I._squeeze, "flatten": _I._flatten,
    "unflatten": _I._unflatten, "chunk": _I._split, "split": _I._split,
    "tensor_split": _I._split, "unbind": _I._unbind, "softmax": _I._along,
    "log_softmax": _I._along, "cumsum": _I._along, "cumprod": _I._along, "glu": _I._along,
    "max": _I._reduce, "min": _I._reduce, "argmax": _I._reduce, "argmin": _I._reduce,
    "median": _I._reduce, "matmul": _I._linear, "size": _I._size, "dim": _I._dim,
    "ndimension": _I._dim,
} | {name: _I._reduce for name in _REDUCE_NAMES} | {name: _I._cast for name in _CAST_NAMES}
# fmt: on
