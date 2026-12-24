#!./env/bin/python3
# -*- coding: utf-8 -*-
# Time-stamp: "2024-06-07 22:16:25 (ywatanabe)"
# /home/ywatanabe/proj/scitex/src/scitex/gen/_not_implemented.py

import warnings


def not_implemented(func):
    """
    Decorator to mark methods as not implemented: a call warns and does nothing else.

    Arguments:
        func (callable): The function or method to decorate.

    Returns:
        callable: A wrapper that issues a FutureWarning and returns None. It does not run
            the function and does not raise.
    """

    def wrapper(*args, **kwargs):
        warnings.warn(
            f"Attempt to use unimplemented method: '{func.__name__}'. This method is not yet available.",
            category=FutureWarning,
            stacklevel=2,
        )

    return wrapper
