"""xpm-torch: PyTorch-based experiments with experimaestro

The classes exported here are imported on first use, so that importing the
package (e.g. by the ``xpm-torch`` command line) does not import torch.
"""

import importlib
from typing import TYPE_CHECKING

# Get version
try:
    from .version import __version__
except ImportError:
    __version__ = "0.0.0"

if TYPE_CHECKING:
    from .base import Random, Sampler, SampleIterator
    from .module import Module, ModuleContainer, ModuleLoader, SimpleModuleLoader

_LAZY = {
    "Random": ".base",
    "Sampler": ".base",
    "SampleIterator": ".base",
    "Module": ".module",
    "ModuleContainer": ".module",
    "ModuleLoader": ".module",
    "SimpleModuleLoader": ".module",
}

__all__ = [
    "__version__",
    "Random",
    "Sampler",
    "SampleIterator",
    "Module",
    "ModuleContainer",
    "ModuleLoader",
    "SimpleModuleLoader",
]
assert set(__all__) == {"__version__", *_LAZY}


def __getattr__(name: str):
    if (module := _LAZY.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *_LAZY})
