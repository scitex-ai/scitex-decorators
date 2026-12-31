---
name: scitex-decorators
description: |
  [WHAT] Decorator library — type-conversion (`@numpy_fn`, `@torch_fn`, `@pandas_fn`, `@xarray_fn`, `@signal_fn`), caching (`@cache_disk`, `@cache_mem`), batching (`@batch_fn` + combinators), lifecycle (`@deprecated`, `@timeout`, ...), and `enable_auto_order()` for stacking.
  [WHEN] Writing functions that should accept any array type, memoize across processes, batch through GPU/memory limits, or be marked deprecated/timeout-bounded.
  [HOW] `from scitex_decorators import numpy_fn, cache_disk, batch_fn, deprecated, ...` — apply as decorators; the batch size goes into the call, `f(x, batch_size=256)`.
tags: [scitex-decorators]
primary_interface: python
interfaces:
  python: 3
  cli: 0
  mcp: 0
  skills: 2
  http: 0
---

# scitex-decorators

Four families: type-conversion, caching, batching, lifecycle.

## Type-conversion

Declare the native type; accept anything. The result has the type of the
first argument and, for a torch tensor, its device.

```python
from scitex_decorators import numpy_fn, torch_fn, pandas_fn, xarray_fn, signal_fn

@numpy_fn
def kernel(x): return x ** 2     # x is numpy inside; return matches caller
```

`@signal_fn` converts only the first argument, the signal, to a torch tensor and
leaves the others (sampling rate, bands, ...) as they are.

## Caching

```python
from scitex_decorators import cache_disk, cache_mem

@cache_disk         # joblib-backed; survives process restart
def expensive(x): ...

@cache_mem          # in-process, without a size limit
def hot_path(x): ...
```

The cache lives at `$SCITEX_DIR/decorators/runtime/cache` (default `~/.scitex`).

## Batching

```python
from scitex_decorators import batch_fn, batch_torch_fn

@batch_fn
def per_item(x): ...

@batch_torch_fn
def gpu_item(x): ...   # batch + numpy↔torch conversion composed

per_item(x, batch_size=256)    # the size goes into the call; default 4
gpu_item(x, batch_size=64)
```

Combinators: `batch_numpy_fn`, `batch_pandas_fn`, `batch_torch_fn`. They convert
once and then batch. `numpy_batch_fn` etc. are second names of the same functions.

## Lifecycle

`@deprecated`, `@not_implemented`, `@timeout(seconds=N)`,
`@preserve_doc`, `@wrap`.

## Auto-order

After `enable_auto_order()`, `numpy_fn`, `torch_fn`, `pandas_fn` and `batch_fn`
work in either stacking order. Use them through the module
(`scitex_decorators.batch_fn`): names imported before are not replaced.
`disable_auto_order()` ends it. Caching is not ordered.

## Pitfalls

- `@cache_disk` above `@numpy_fn` manually: cache key includes input type — same input as numpy then torch caches twice. Put `@numpy_fn` outermost.
- `@signal_fn` vs `@torch_fn`: `torch_fn` converts every array argument, `signal_fn` only the first.
- `@cache_disk` on non-picklable returns: swap to `@cache_mem` (its arguments must be hashable, so no arrays).
- `@not_implemented` warns and returns `None`; it does not raise.

See `scitex-config` for `local_state.runtime_path`; general `01_arch_06_local-state-directories.md` for cache layout policy.

## Sub-skills

- [01_installation.md](01_installation.md) — pip install + extras + smoke verify
- [02_quick-start.md](02_quick-start.md) — type-conversion, caching, batching, lifecycle
- [03_python-api.md](03_python-api.md) — full grouped public API

No CLI, no MCP tools.
