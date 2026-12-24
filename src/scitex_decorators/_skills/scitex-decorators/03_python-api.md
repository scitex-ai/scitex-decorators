---
description: |
  [TOPIC] scitex-decorators Python API
  [DETAILS] Public callables grouped — type-conversion, caching, batching, lifecycle, ordering, helpers.
tags: [scitex-decorators-python-api]
---

# Python API

## Imports

```python
from scitex_decorators import (
    # Type conversion
    numpy_fn, torch_fn, pandas_fn, xarray_fn, signal_fn,
    # Caching
    cache_disk, cache_disk_async, cache_mem,
    # Batching
    batch_fn, batch_numpy_fn, batch_pandas_fn, batch_torch_fn,
    numpy_batch_fn, pandas_batch_fn, torch_batch_fn,
    # Lifecycle
    deprecated, not_implemented, timeout, preserve_doc, wrap,
    # Ordering
    enable_auto_order, disable_auto_order, AutoOrderDecorator,
    # Conversion helpers
    to_numpy, to_torch,
    is_cuda, is_torch, is_nested_decorator,
    ConversionWarning,
)
```

## Type-conversion decorators

| Decorator    | Native type inside | Notes                        |
|--------------|--------------------|------------------------------|
| `@numpy_fn`  | `numpy.ndarray`    | always available             |
| `@torch_fn`  | `torch.Tensor`     | needs `[all]` extra          |
| `@pandas_fn` | `pandas.DataFrame` | needs `[all]` extra          |
| `@xarray_fn` | `xarray.DataArray` | needs `[all]` extra          |
| `@signal_fn` | `torch.Tensor`     | first argument only; needs `[all]` extra |

## Caching

| Decorator           | Backend        | Survives restart? |
|---------------------|----------------|-------------------|
| `@cache_disk`       | joblib         | yes               |
| `@cache_disk_async` | joblib (async) | yes               |
| `@cache_mem`        | in-process, no size limit; hashable arguments | no |

Cache lives at `local_state.runtime_path("decorators", "cache")`, that is
`$SCITEX_DIR/decorators/runtime/cache` (default `~/.scitex`).

## Batching

`@batch_fn` slices the first argument, calls the wrapped function per batch and
joins the results. The size goes into the call, `f(x, batch_size=N)` (default 4).

| The function returns per batch               | Joined result                      |
|----------------------------------------------|------------------------------------|
| An array or tensor with one entry per item   | Concatenated along the first axis  |
| A vector of another length, such as a mean   | One row per batch                  |
| A number or an array without dimensions      | One value per batch                |
| A list                                       | One list                           |
| A tuple of these                             | A tuple, each entry joined         |

`batch_numpy_fn`, `batch_torch_fn` and `batch_pandas_fn` convert the arguments
once and then batch. `numpy_batch_fn`, `torch_batch_fn` and `pandas_batch_fn`
are second names of the same functions.

## Lifecycle

| Decorator           | Purpose                                   |
|---------------------|-------------------------------------------|
| `@deprecated(reason=None, forward_to=None)` | Emit `DeprecationWarning` on call; `forward_to` is a dotted path to call instead |
| `@not_implemented`  | Emit `FutureWarning` and return `None` without running the function |
| `@timeout(seconds=10)` | Run in a child process; raise `TimeoutError` on timeout |
| `@preserve_doc`     | Preserve docstring through other wrappers |
| `@wrap`             | functools.wraps with extra hygiene        |

## Ordering

`enable_auto_order()` replaces `scitex_decorators.numpy_fn`, `.torch_fn`,
`.pandas_fn` and `.batch_fn` by versions that work in either stacking order;
`disable_auto_order()` restores them. Use them through the module, since names
imported before keep the old version. Caches are not ordered.
`AutoOrderDecorator(name)` makes one of these four versions; it is not a
decorator for your functions.

## Conversion helpers

`to_numpy(x, ...)`, `to_torch(x, ..., device=None)` — explicit conversions. They
return a tuple with one entry per argument: `(array,) = to_numpy(x)`.
`is_cuda(t)`, `is_torch(x)`, `is_nested_decorator()`, plus
`ConversionWarning` for use in your own code.

## Two import paths

```python
import scitex_decorators        # standalone
import scitex.decorators        # umbrella (requires `pip install scitex`)
```
