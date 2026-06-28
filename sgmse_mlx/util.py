"""Shared utilities for the MLX port: registry + broadcasting helper.

The Registry is copied verbatim from ``sgmse/util/registry.py`` (framework
agnostic). ``batch_broadcast`` is the MLX port of ``sgmse/util/tensors.py``
(``.view`` -> ``.reshape``).
"""
import warnings
from typing import Callable


class Registry:
    def __init__(self, managed_thing: str):
        self.managed_thing = managed_thing
        self._registry = {}

    def register(self, name: str) -> Callable:
        def inner_wrapper(wrapped_class) -> Callable:
            if name in self._registry:
                warnings.warn(
                    f"{self.managed_thing} with name '{name}' doubly registered, "
                    "old class will be replaced."
                )
            self._registry[name] = wrapped_class
            return wrapped_class
        return inner_wrapper

    def get_by_name(self, name: str):
        if name in self._registry:
            return self._registry[name]
        raise ValueError(f"{self.managed_thing} with name '{name}' unknown.")

    def get_all_names(self):
        return list(self._registry.keys())


def batch_broadcast(a, x):
    """Broadcast 1-D ``a`` over all non-batch dims of ``x`` (batch dim must match)."""
    if len(a.shape) != 1:
        a = a.squeeze()
        if len(a.shape) != 1:
            raise ValueError(
                "Don't know how to batch-broadcast tensor `a` with more than one "
                f"effective dimension (shape {a.shape})"
            )
    if a.shape[0] != x.shape[0] and a.shape[0] != 1:
        raise ValueError(
            f"Don't know how to batch-broadcast shape {a.shape} over {x.shape} "
            "as the batch dimension is not matching"
        )
    return a.reshape((x.shape[0], *(1 for _ in range(len(x.shape) - 1))))
