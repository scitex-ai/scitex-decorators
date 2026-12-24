#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Timestamp: "2025-12-09 (ywatanabe)"
# File: /home/ywatanabe/proj/scitex-code/src/scitex/decorators/_cache_disk_async.py
# ----------------------------------------
from __future__ import annotations

import os

__FILE__ = "./src/scitex/decorators/_cache_disk_async.py"
__DIR__ = os.path.dirname(__FILE__)
# ----------------------------------------
"""Async disk caching decorator using joblib.Memory."""

import asyncio
import functools
import hashlib
import inspect

from .._runtime._optional_deps import import_joblib_memory
from ._cache_disk import _resolve_cache_dir


def _source_key(func) -> str:
    """What the function does, so that an edited function is computed again."""
    try:
        text = inspect.getsource(func)
    except (OSError, TypeError):  # typed into a prompt, or built at run time
        code = func.__code__
        text = repr((code.co_code, code.co_consts, code.co_names))
    return hashlib.sha256(text.encode()).hexdigest()


def cache_disk_async(func):
    """Disk caching decorator for async functions.

    joblib is lazy-imported inside the decorator body so that ``import
    scitex.decorators`` does not fail on venvs without joblib (todo#442,
    same class as #441 / #279). Without this, the eager top-level
    ``from joblib import Memory`` propagates ``ModuleNotFoundError`` up
    the ``scitex.io`` import chain and breaks unrelated callers.

    Usage::

        @cache_disk_async
        async def expensive_async_function(x):
            await asyncio.sleep(1)
            return x ** 2
    """
    cache_dir = _resolve_cache_dir()
    _Memory = import_joblib_memory("cache_disk_async")  # lazy: see todo#442

    memory = _Memory(cache_dir, verbose=0)

    # joblib files results under the module and name of the function it is given,
    # and drops them when the source of that function changes. This helper has one
    # name and one source for every decorated function, so without the lines below
    # all of them shared one place, and one could return the result of another.
    # (functools.wraps would hide the first argument from joblib.)
    def sync_wrapper(source, *args, **kwargs):
        return asyncio.run(func(*args, **kwargs))

    sync_wrapper.__module__ = func.__module__
    sync_wrapper.__name__ = func.__name__
    sync_wrapper.__qualname__ = func.__qualname__
    cached_sync = memory.cache(sync_wrapper)
    source = _source_key(func)

    @functools.wraps(func)
    async def async_wrapper(*args, **kwargs):
        # Run cached sync version in executor to avoid blocking
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, lambda: cached_sync(source, *args, **kwargs))
        return result

    return async_wrapper


# EOF
