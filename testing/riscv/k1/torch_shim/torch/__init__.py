# pyright: reportIncompatibleMethodOverride=false, reportIncompatibleVariableOverride=false
"""A numpy-backed stand-in for the small slice of the torch API that the
upstream CPU test suite touches.

This is *not* a torch replacement and it says so: ``__tilelang_test_shim__ =
True`` makes ``tilelang._torch_compat`` treat the host as torch-less, so
kernels keep using the numpy execution path and every reference value is
computed by numpy.

It exists because the RISC-V boards have no torch wheel: ``testing/python/cpu``
compares compiled kernels against ``torch`` reference math, and without this
module those files fail during collection, leaving the CPU/C codegen untested
on the hardware we ship on.

Unsupported on purpose: ``bfloat16`` (needs ``ml_dtypes``), autograd, CUDA, and
anything whose torch semantics numpy cannot reproduce exactly.  Tests that need
them fail loudly instead of quietly comparing the wrong thing.
"""

from __future__ import annotations

import numpy as _np

__version__ = "0.0.0+numpy-shim"
__tilelang_test_shim__ = True


class _Device:
    def __init__(self, spec="cpu", index=None):
        if isinstance(spec, _Device):
            spec, index = spec.type, spec.index
        if isinstance(spec, str) and ":" in spec:
            spec, _, idx = spec.partition(":")
            index = int(idx)
        self.type = spec
        self.index = index

    def __repr__(self) -> str:
        return f"device(type={self.type!r})" if self.index is None else f"device(type={self.type!r}, index={self.index})"

    def __eq__(self, other) -> bool:
        return isinstance(other, _Device) and other.type == self.type and other.index == self.index

    def __hash__(self) -> int:
        return hash((self.type, self.index))


CPU = _Device("cpu")

# --- dtypes ---------------------------------------------------------------
# torch dtypes are opaque objects; np.dtype compares by value and is what the
# numpy execution path hands back, so using np.dtype keeps
# ``out.dtype == torch.float32`` true for real outputs.
float32 = _np.dtype("float32")
float64 = _np.dtype("float64")
float16 = _np.dtype("float16")
int8 = _np.dtype("int8")
int16 = _np.dtype("int16")
int32 = _np.dtype("int32")
int64 = _np.dtype("int64")
uint8 = _np.dtype("uint8")
uint16 = _np.dtype("uint16")
uint32 = _np.dtype("uint32")
uint64 = _np.dtype("uint64")
bool_ = _np.dtype("bool")
bool__ = bool_
dtype = _np.dtype
strided = "strided"

#: ``bfloat16`` has no numpy dtype without ml_dtypes; keep the name so
#: ``getattr(torch, "bfloat16")`` resolves, but refuse to build with it.
bfloat16 = "bfloat16"

version = type("_Version", (), {"hip": None, "cuda": None})()


class _Cuda:
    @staticmethod
    def is_available() -> bool:
        return False

    @staticmethod
    def is_initialized() -> bool:
        return False

    @staticmethod
    def current_device() -> int:
        return 0

    @staticmethod
    def synchronize() -> None:
        return None


class _Mps:
    @staticmethod
    def is_available() -> bool:
        return False


class _Backends:
    mps = _Mps()


cuda = _Cuda()
backends = _Backends()


def _np_dtype(dt):
    if dt is None:
        return None
    if isinstance(dt, _np.dtype):
        return dt
    if isinstance(dt, str):
        if dt == "bfloat16":
            raise NotImplementedError("bfloat16 is not available in the numpy torch shim (install ml_dtypes)")
        return _np.dtype(dt)
    raise TypeError(f"unsupported dtype for the numpy torch shim: {dt!r}")


def _shape_of(args) -> tuple:
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return tuple(int(x) for x in args[0])
    return tuple(int(x) for x in args)


def _arr(x):
    return _np.asarray(x)


class Tensor(_np.ndarray):
    """numpy array with the attribute surface torch's test helpers expect."""

    __array_priority__ = 1000
    is_quantized = False
    layout = strided
    is_mps = False

    def __new__(cls, data, dtype=None, device=None):
        return _np.asarray(data, dtype=_np_dtype(dtype)).view(cls)

    def __array_finalize__(self, obj):
        pass

    @property
    def device(self):
        return CPU

    def __getitem__(self, index):
        # torch indexing yields a 0-dim tensor, numpy yields a scalar; the tests
        # call .clone()/.item() on it, so keep it a Tensor.
        out = _np.asarray(self)[index]
        if isinstance(out, _np.ndarray):
            return out.view(Tensor)
        return Tensor(_np.asarray(out))

    # -- conversions -------------------------------------------------------
    def to(self, *args, **kwargs):
        dt = kwargs.get("dtype")
        if dt is None:
            for arg in args:
                if not isinstance(arg, _Device):
                    dt = arg
                    break
        return Tensor(self, dtype=dt)

    def cpu(self):
        return self

    def cuda(self):
        raise RuntimeError("the numpy torch shim has no CUDA")

    def float(self):
        return self.to(float32)

    def half(self):
        return self.to(float16)

    def double(self):
        return self.to(float64)

    def int(self):
        return self.to(int32)

    def long(self):  # noqa: A003
        return self.to(int64)

    def bool(self):  # noqa: A003
        return self.to(bool_)

    def bfloat16(self):
        raise NotImplementedError("bfloat16 is not available in the numpy torch shim")

    def clone(self):
        return Tensor(self.copy())

    def contiguous(self):
        return self

    def to_dense(self):
        return self

    def numel(self) -> int:
        return int(self.size)

    def dim(self) -> int:
        return self.ndim

    def item(self, *args):
        return _np.asarray(self).reshape(()).item() if not args else _np.asarray(self).item(*args)

    def numpy(self):
        return _np.asarray(self)

    def tolist(self):
        return _np.asarray(self).tolist()

    def stride(self, dim=None):
        strides = tuple(s // self.itemsize for s in self.strides)
        return strides if dim is None else strides[dim]

    # -- indexing / math with torch-ish signatures -------------------------
    def select(self, dim, index):
        return Tensor(_np.take(_np.asarray(self), index, axis=dim))

    def transpose(self, dim0=None, dim1=None):
        """torch semantics: swap two axes (numpy's transpose is a permutation)."""
        arr = _np.asarray(self)
        if dim0 is None:
            return Tensor(arr.T)
        if dim1 is None:
            return Tensor(_np.transpose(arr, dim0))
        return Tensor(_np.swapaxes(arr, dim0, dim1))

    def unbind(self, dim=0):
        arr = _np.asarray(self)
        return tuple(Tensor(arr[(slice(None),) * dim + (i,)]) for i in range(arr.shape[dim]))

    def sum(self, dim=None, keepdim=False, dtype=None, **kwargs):
        arr = _np.asarray(self, dtype=_np_dtype(dtype) if dtype is not None else None)
        if dim is None:
            return Tensor(_arr(arr.sum()))
        return Tensor(arr.sum(axis=dim, keepdims=keepdim))

    def amax(self, dim=None, keepdim=False):
        arr = _np.asarray(self)
        if dim is None:
            return Tensor(_arr(arr.max()))
        return Tensor(arr.max(axis=dim, keepdims=keepdim))

    def amin(self, dim=None, keepdim=False):
        arr = _np.asarray(self)
        if dim is None:
            return Tensor(_arr(arr.min()))
        return Tensor(arr.min(axis=dim, keepdims=keepdim))

    def max(self, dim=None, keepdim=False):
        return self.amax(dim, keepdim)

    def min(self, dim=None, keepdim=False):
        return self.amin(dim, keepdim)

    def abs(self):
        return Tensor(_np.abs(_arr(self)))

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return Tensor(_arr(self).reshape(*shape))

    def reshape(self, *shape):
        return self.view(*shape)

    def repeat(self, *sizes):
        return Tensor(_np.tile(_arr(self), _shape_of(sizes)))

    def masked_fill(self, mask, value):
        arr = _arr(self).copy()
        arr[_arr(mask).astype(bool)] = value
        return Tensor(arr)

    def uniform_(self, a=0.0, b=1.0, generator=None):
        self[...] = _np.random.uniform(a, b, self.shape).astype(self.dtype)
        return self

    def normal_(self, mean=0.0, std=1.0, generator=None):
        self[...] = _np.random.normal(mean, std, self.shape).astype(self.dtype)
        return self

    def zero_(self):
        self[...] = 0
        return self

    def fill_(self, value):
        self[...] = value
        return self

    def cumsum(self, dim):
        return Tensor(_np.cumsum(_arr(self), axis=dim))


# --- constructors ---------------------------------------------------------
def empty(*size, dtype=float32, device=None, **kwargs):
    return Tensor(_np.empty(_shape_of(size), dtype=_np_dtype(dtype)))


def empty_like(tensor, dtype=None, device=None, **kwargs):
    arr = _arr(tensor)
    return Tensor(_np.empty(arr.shape, dtype=_np_dtype(dtype) if dtype is not None else arr.dtype))


def zeros(*size, dtype=float32, device=None, **kwargs):
    return Tensor(_np.zeros(_shape_of(size), dtype=_np_dtype(dtype)))


def ones(*size, dtype=float32, device=None, **kwargs):
    return Tensor(_np.ones(_shape_of(size), dtype=_np_dtype(dtype)))


def full(size, fill_value, dtype=float32, device=None, **kwargs):
    shape = tuple(size) if isinstance(size, (tuple, list)) else (int(size),)
    return Tensor(_np.full(shape, fill_value, dtype=_np_dtype(dtype)))


def tensor(data, dtype=None, device=None, **kwargs):
    return Tensor(_np.array(data, dtype=_np_dtype(dtype)))


def arange(start, end=None, step=1, dtype=None, device=None, **kwargs):
    if end is None:
        start, end = 0, start
    dt = _np_dtype(dtype)
    if dt is None:
        if float(step).is_integer() and float(start).is_integer():
            return Tensor(_np.arange(int(start), int(end), int(step)))
        return Tensor(_np.arange(start, end, step))
    return Tensor(_np.arange(start, end, step, dtype=dt))


def randn(*size, dtype=float32, device=None, generator=None, **kwargs):
    return Tensor(_np.random.standard_normal(_shape_of(size)).astype(_np_dtype(dtype)))


def rand(*size, dtype=float32, device=None, generator=None, **kwargs):
    return Tensor(_np.random.random(_shape_of(size)).astype(_np_dtype(dtype)))


def randint(low, high=None, size=None, dtype=int64, device=None, generator=None, **kwargs):
    if high is None:
        low, high = 0, low
    shape = _shape_of((size,)) if size is not None else ()
    return Tensor(_np.random.randint(low, high, size=shape).astype(_np_dtype(dtype)))


class Generator:
    def __init__(self, device="cpu"):
        self.device = device

    def manual_seed(self, seed=0):
        return self


def manual_seed(seed):
    _np.random.seed(seed)
    return Generator()


def initial_seed():
    return 0


# --- ops ------------------------------------------------------------------
def matmul(a, b, **kwargs):
    return Tensor(_np.matmul(_arr(a), _arr(b)))


def mm(a, b):
    return matmul(a, b)


def minimum(a, b):
    return Tensor(_np.minimum(_arr(a), _arr(b)))


def maximum(a, b):
    return Tensor(_np.maximum(_arr(a), _arr(b)))


def abs_(x):
    return Tensor(_np.abs(_arr(x)))


def isclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    return Tensor(_np.isclose(_arr(a), _arr(b), rtol=rtol, atol=atol, equal_nan=equal_nan))


def allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    return bool(_np.allclose(_arr(a), _arr(b), rtol=rtol, atol=atol, equal_nan=equal_nan))


def argmax(x, dim=None, keepdim=False):
    arr = _arr(x)
    if dim is None:
        return Tensor(_arr(_np.argmax(arr)))
    return Tensor(_np.argmax(arr, axis=dim, keepdims=keepdim))


def argmin(x, dim=None, keepdim=False):
    arr = _arr(x)
    if dim is None:
        return Tensor(_arr(_np.argmin(arr)))
    return Tensor(_np.argmin(arr, axis=dim, keepdims=keepdim))


def cumsum(x, dim=0, dtype=None):
    return Tensor(_np.cumsum(_arr(x), axis=dim, dtype=_np_dtype(dtype)))


def bitwise_and(a, b):
    return Tensor(_np.bitwise_and(_arr(a), _arr(b)))


def bitwise_or(a, b):
    return Tensor(_np.bitwise_or(_arr(a), _arr(b)))


def bitwise_xor(a, b):
    return Tensor(_np.bitwise_xor(_arr(a), _arr(b)))


def clamp(x, min=None, max=None):  # noqa: A002
    return Tensor(_np.clip(_arr(x), min, max))


def where(cond, a, b):
    return Tensor(_np.where(_arr(cond), _arr(a), _arr(b)))


def equal(a, b):
    return bool(_np.array_equal(_arr(a), _arr(b)))


def promote_types(a, b):
    return _np.result_type(_np_dtype(a), _np_dtype(b))


def from_numpy(array):
    return Tensor(_np.asarray(array))


def no_grad():
    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    return _Ctx()


# --- torch.testing --------------------------------------------------------
class _Testing:
    @staticmethod
    def assert_close(actual, expected, *, rtol=None, atol=None, equal_nan=False, msg="", **kwargs):
        a, b = _arr(actual), _arr(expected)
        if a.shape != b.shape:
            raise AssertionError(f"shape mismatch: {a.shape} != {b.shape} {msg}")
        rtol = 1e-5 if rtol is None else rtol
        atol = 1e-8 if atol is None else atol
        if a.dtype.kind in "iub" or b.dtype.kind in "iub":
            ai, bi = a.astype(_np.int64), b.astype(_np.int64)
            ok = _np.abs(ai - bi) <= (atol + rtol * _np.abs(bi))
        else:
            ok = _np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)
        if not bool(_np.all(ok)):
            bad = int((~ok).sum())
            diff = _np.abs(a.astype(_np.float64) - b.astype(_np.float64))
            worst = float(_np.nanmax(diff)) if a.size else 0.0
            raise AssertionError(f"{bad}/{a.size} elements mismatched (rtol={rtol}, atol={atol}), max abs diff={worst:.6g} {msg}")

    assert_allclose = assert_close


testing = _Testing()


# ``torch.int``/``torch.float``/``torch.bool``/``torch.abs`` shadow builtins if
# they are module globals, which breaks this module's own arithmetic.  Serving
# them through the module __getattr__ (PEP 562) keeps the names available to
# callers without touching the builtins used inside.
_ALIASES = {
    "float": float32,
    "double": float64,
    "half": float16,
    "int": int32,
    "long": int64,
    "short": int16,
    "bool": bool_,
    "abs": abs_,
}


def __getattr__(name: str):
    if name in _ALIASES:
        return _ALIASES[name]
    raise AttributeError(f"the numpy torch shim has no attribute {name!r}")
