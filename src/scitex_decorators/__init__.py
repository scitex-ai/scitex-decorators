#!/usr/bin/env python3
"""scitex-decorators — decorator library extracted from scitex.decorators (standalone).

Includes type-conversion (numpy_fn, torch_fn, pandas_fn, xarray_fn, signal_fn),
caching (cache_disk, cache_disk_async, cache_mem), batching, deprecation,
timeout, and ordering helpers.
"""

from __future__ import annotations

try:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _v

    try:
        __version__ = _v("scitex-decorators")
    except PackageNotFoundError:
        __version__ = "0.0.0+local"
    del _v, PackageNotFoundError
except ImportError:  # pragma: no cover — only on ancient Pythons
    __version__ = "0.0.0+local"

from ._auto_order import AutoOrderDecorator, disable_auto_order, enable_auto_order
from ._batch_fn import batch_fn
from ._cache._cache_disk import cache_disk
from ._cache._cache_disk_async import cache_disk_async
from ._cache._cache_mem import cache_mem
from ._combined import (
    batch_numpy_fn,
    batch_pandas_fn,
    batch_torch_fn,
    numpy_batch_fn,
    pandas_batch_fn,
    torch_batch_fn,
)
from ._converters import (
    ConversionWarning,
    is_cuda,
    is_nested_decorator,
    is_torch,
    to_numpy,
    to_torch,
)
from ._deprecated import deprecated
from ._not_implemented import not_implemented
from ._numpy_fn import numpy_fn
from ._preserve_doc import preserve_doc
from ._signal_fn import signal_fn
from ._pandas_fn import pandas_fn
from ._timeout import timeout
from ._torch_fn import torch_fn
from ._wrap import wrap
from ._xarray_fn import xarray_fn

__all__ = [
    "__version__",
    "AutoOrderDecorator",
    "ConversionWarning",
    "batch_fn",
    "batch_numpy_fn",
    "batch_pandas_fn",
    "batch_torch_fn",
    "cache_disk",
    "cache_disk_async",
    "cache_mem",
    "deprecated",
    "disable_auto_order",
    "enable_auto_order",
    "is_cuda",
    "is_nested_decorator",
    "is_torch",
    "not_implemented",
    "numpy_batch_fn",
    "numpy_fn",
    "pandas_batch_fn",
    "pandas_fn",
    "preserve_doc",
    "signal_fn",
    "timeout",
    "to_numpy",
    "to_torch",
    "torch_batch_fn",
    "torch_fn",
    "wrap",
    "xarray_fn",
]
