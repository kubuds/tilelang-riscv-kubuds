"""PyTorch import that degrades gracefully on torch-less hosts.

Why this exists
---------------
Upstream TileLang imports ``torch`` at module scope in a handful of places that
only need it for type checks (``isinstance(x, torch.dtype)``), device
bookkeeping (``torch.cuda.is_available()``) and dtype tables.  That is fine on
x86/ARM hosts where a torch wheel exists, but the RISC-V boards this backend
targets do not always ship one: SpacemiT K1 runs Bianbu 2.x (Ubuntu noble
userland) and its archive has no ``python3-torch`` package, so ``import
tilelang`` failed at import time before any RISC-V kernel was ever compiled.

This module exports a single name, ``torch``:

* the real ``torch`` module when it can be imported (behaviour unchanged), and
* a minimal stand-in otherwise, good enough for the import-time uses above
  and for the numpy execution path in ``tilelang.jit.adapter.tvm_ffi``.

``TORCH_AVAILABLE`` tells callers which one they got.  Anything that actually
creates tensors (``torch.empty`` and friends) raises a clear error on the stub
instead of failing later with an AttributeError.
"""

from __future__ import annotations

__all__ = ["TORCH_AVAILABLE", "torch"]

try:  # pragma: no cover - exercised on hosts with and without torch
    import torch as _torch

    # ``testing/riscv/k1/torch_shim`` declares itself; it must not be mistaken
    # for a torch installation, or kernels would take the torch tensor path
    # against a numpy stand-in.
    TORCH_AVAILABLE = not getattr(_torch, "__tilelang_test_shim__", False)
    if not TORCH_AVAILABLE:
        _torch = None
except ImportError:  # pragma: no cover - the K1/Bianbu case
    TORCH_AVAILABLE = False
    _torch = None


if TORCH_AVAILABLE:
    torch = _torch
else:
    _DTYPE_NAMES = (
        "bool",
        "short",
        "int",
        "long",
        "half",
        "float",
        "double",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "float16",
        "float32",
        "float64",
        "bfloat16",
    )

    class _StubDtype:
        """Hashable placeholder with the identity semantics of ``torch.dtype``.

        ``tilelang.language.dtypes`` builds dicts keyed by dtype objects, so
        each name must map to a single stable object: identity, not value,
        decides dictionary membership, exactly like real torch dtypes.
        """

        __slots__ = ("_name",)

        def __init__(self, name: str):
            self._name = name

        def __repr__(self) -> str:
            return f"torch.{self._name}"

    class _StubDevice:
        def __init__(self, spec="cpu", index=None):
            if isinstance(spec, str) and ":" in spec:
                spec, _, idx = spec.partition(":")
                index = int(idx)
            self.type = getattr(spec, "type", spec)
            self.index = index

        def __repr__(self) -> str:
            return f"device(type={self.type!r})" if self.index is None else f"device(type={self.type!r}, index={self.index})"

    class _StubTensor:
        """Only used so isinstance(x, torch.Tensor) is False for numpy inputs."""

    class _StubCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def is_initialized() -> bool:
            return False

    class _StubMps:
        @staticmethod
        def is_available() -> bool:
            return False

    class _StubBackends:
        mps = _StubMps()

    class _StubVersion:
        hip = None
        cuda = None

    def _no_torch(*_args, **_kwargs):
        raise RuntimeError(
            "PyTorch is not installed on this host, so torch tensor allocation is "
            "unavailable.  TileLang's RISC-V/CPU path accepts numpy arrays; pass "
            "numpy inputs instead, or install a torch build for this platform."
        )

    class _TorchStub:
        """Just enough of the torch API for TileLang's import-time checks."""

        dtype = _StubDtype
        Tensor = _StubTensor
        device = _StubDevice
        cuda = _StubCuda()
        backends = _StubBackends()
        version = _StubVersion()

        empty = staticmethod(_no_torch)
        zeros = staticmethod(_no_torch)
        ones = staticmethod(_no_torch)
        tensor = staticmethod(_no_torch)
        randint = staticmethod(_no_torch)
        from_dlpack = staticmethod(_no_torch)

        def __init__(self):
            for name in _DTYPE_NAMES:
                object.__setattr__(self, name, _StubDtype(name))
            # ``tvm``-side checks use these aliases.
            object.__setattr__(self, "bool_", self.bool)

        def __getattr__(self, name: str):
            # Unknown attributes must look absent: dtypes.py probes optional
            # dtypes (float8_*, uint64, ...) with getattr(torch, name, None).
            raise AttributeError(name)

    torch = _TorchStub()


def numpy_dtype_of(dtype_str: str):
    """numpy dtype for a TVM dtype string (bfloat16 via ml_dtypes)."""
    import numpy as _np

    if dtype_str == "bfloat16":
        try:
            import ml_dtypes
        except ImportError as exc:
            # Substituting float32 here would allocate a half-width buffer and
            # return quietly wrong numbers; a missing package is worth a loud
            # error instead.
            raise ImportError(
                "bfloat16 tensors on a host without torch need the ml_dtypes package "
                "(pip install ml_dtypes); refusing to substitute float32"
            ) from exc
        return _np.dtype(ml_dtypes.bfloat16)
    return _np.dtype(dtype_str)
