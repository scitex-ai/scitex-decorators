#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Timestamp: "2025-05-01 09:18:26 (ywatanabe)"
# File: /home/ywatanabe/proj/scitex_repo/src/scitex/decorators/_batch_fn.py
# ----------------------------------------
import inspect
import os
import sys

__FILE__ = "./src/scitex/decorators/_batch_fn.py"
__DIR__ = os.path.dirname(__FILE__)
from functools import wraps

# ----------------------------------------
from typing import Any as _Any
from typing import Callable

import numpy as np
from tqdm import tqdm as _tqdm

from ._converters import is_nested_decorator


def _is_tensor(value) -> bool:
    # A tensor can only exist when torch is imported; plain NumPy work needs no torch.
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(value, torch.Tensor)


def _to_cpu(value):
    return value.cpu() if _is_tensor(value) else value


def _combine(parts: list, lengths: list):
    """Join the results of the batches; ``lengths`` are the sizes of the batches."""
    first = parts[0]
    if _is_tensor(first) or isinstance(first, np.ndarray):
        if _is_tensor(first):
            torch = sys.modules["torch"]
            stack, join = torch.stack, torch.cat
        else:
            stack, join = np.stack, np.concatenate
        if first.ndim == 0:
            return stack(parts)
        if first.ndim == 1 and [len(p) for p in parts] != lengths:
            # One vector per batch (such as a mean over the items), not one
            # value per item: a row for each batch.
            return stack(parts)
        return join(parts)
    if isinstance(first, (int, float, np.generic)):
        return np.array(parts)
    if isinstance(first, list) and [len(p) for p in parts] == lengths:
        return [item for part in parts for item in part]
    return None


def batch_fn(func: Callable) -> Callable:
    """Call *func* on slices of its first argument and join the results.

    The size of the slices is given in the call (default 4), not to the
    decorator::

        @batch_fn
        def per_item(x): ...

        per_item(x, batch_size=256)
    """
    # Only pass batch_size if the function accepts it
    try:
        takes_batch_size = "batch_size" in inspect.signature(func).parameters
    except (TypeError, ValueError):
        takes_batch_size = False

    @wraps(func)
    def wrapper(x: _Any, *args: _Any, **kwargs: _Any) -> _Any:
        # Skip batching if in a nested decorator context and batch_size is already set
        if is_nested_decorator() and "batch_size" in kwargs:
            return func(x, *args, **kwargs)

        # Set the current decorator context
        wrapper._current_decorator = "batch_fn"

        batch_size = int(kwargs.pop("batch_size", 4))
        extra = {"batch_size": batch_size} if takes_batch_size else {}
        if len(x) <= batch_size:
            return func(x, *args, **kwargs, **extra)

        results, lengths = [], []
        for start in _tqdm(range(0, len(x), batch_size)):
            batch = x[start : start + batch_size]
            result = func(batch, *args, **kwargs, **extra)
            if isinstance(result, tuple):
                result = tuple(_to_cpu(value) for value in result)
            results.append(_to_cpu(result))
            lengths.append(len(batch))

        if isinstance(results[0], tuple):
            combined = []
            for parts in zip(*results):
                joined = _combine(list(parts), lengths)
                # Anything else (a name, a list that is not one entry per item) is
                # taken from the first batch, assuming that all batches agree.
                combined.append(parts[0] if joined is None else joined)
            return tuple(combined)
        joined = _combine(results, lengths)
        if joined is not None:
            return joined
        if isinstance(results[0], list):
            return sum(results, [])
        raise TypeError(
            f"batch_fn cannot join results of type {type(results[0]).__name__}; "
            "return an array, a number, a list or a tuple of these"
        )

    # Mark as a wrapper for detection
    wrapper._is_wrapper = True
    wrapper._decorator_type = "batch_fn"
    return wrapper


# EOF
