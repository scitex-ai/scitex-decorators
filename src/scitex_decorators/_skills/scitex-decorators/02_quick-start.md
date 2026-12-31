---
description: |
  [TOPIC] scitex-decorators Quick start
  [DETAILS] Type-conversion (numpy_fn / torch_fn), caching (cache_disk / cache_mem), batching (batch_fn), lifecycle (deprecated / timeout).
tags: [scitex-decorators-quick-start]
---

# Quick Start

## Type-conversion — write once, accept anything

```python
from scitex_decorators import numpy_fn

@numpy_fn
def kernel(x):
    """x is numpy inside; return value is converted back to caller's type."""
    return x ** 2
```

`@torch_fn`, `@pandas_fn`, `@xarray_fn` follow the same pattern;
`@signal_fn` converts only the first argument, to a torch tensor. The result
has the type of the first argument and, for a torch tensor, its device.

## Caching

```python
from scitex_decorators import cache_disk, cache_mem

@cache_disk     # joblib-backed; survives process restart
def expensive(x): ...

@cache_mem      # in-process, without a size limit
def hot_path(x): ...
```

## Batching through GPU/memory limits

```python
from scitex_decorators import batch_fn, batch_torch_fn

@batch_fn
def per_item(x): ...

@batch_torch_fn
def gpu_item(x):           # batching + numpy↔torch composed
    ...

per_item(x, batch_size=256)    # the size goes into the call; default 4
gpu_item(x, batch_size=64)
```

## Lifecycle

```python
from scitex_decorators import deprecated, not_implemented, timeout

@deprecated(reason="renamed to new_fn")
def old_fn(x): ...

@not_implemented           # a call warns and returns None
def planned(x): ...

@timeout(seconds=10)
def maybe_slow(x): ...
```

## Auto-order to skip stacking surprises

```python
import scitex_decorators as dec

dec.enable_auto_order()

@dec.numpy_fn              # the same as @dec.batch_fn above @dec.numpy_fn
@dec.batch_fn
def f(x): ...
```

It orders `numpy_fn`, `torch_fn`, `pandas_fn` and `batch_fn`, not the caches:
put `@numpy_fn` above `@cache_disk` yourself (see SKILL.md "Pitfalls").

## Next

- [03_python-api.md](03_python-api.md) — full surface
- [SKILL.md](SKILL.md) — four families overview + pitfalls
