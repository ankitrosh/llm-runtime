"""Explicit trusted Python only. Prefix helpers and imports with underscore."""

import runpy

from . import defaults
from .contracts import Plan
from .runtime import Runtime

_DEFAULT = object()


def build(
    config,
    *,
    model=defaults.model,
    ranks=defaults.ranks,
    memory=defaults.memory,
    backend=_DEFAULT,
):
    if backend is None:
        raise TypeError("backend cannot be None")
    if backend is _DEFAULT:
        from .vllm import VLLM

        backend = VLLM()
    return Runtime(Plan(config, model(config), ranks(config), memory(config)), backend)


def load(path):
    if path is None:
        return {}
    try:
        return {
            k: v for k, v in runpy.run_path(str(path)).items() if not k.startswith("_")
        }
    except Exception as e:
        raise ValueError(f"failed loading {path}: {e}") from e
