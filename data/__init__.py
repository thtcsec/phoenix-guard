"""Dataset loading abstraction layer."""

from data.base import BaseDatasetLoader, DatasetRegistry

# Register concrete loaders (requires HuggingFace `datasets` at runtime).
try:
    import data.loaders  # noqa: F401
    import data.local_loaders  # noqa: F401
except ImportError:
    pass

__all__ = [
    "BaseDatasetLoader",
    "BeaverTailsLoader",
    "DatasetRegistry",
    "SafetyBenchmarkLoader",
    "ToxicChatLoader",
    "WildChatLoader",
]


def __getattr__(name: str):
    if name in __all__ and name not in ("BaseDatasetLoader", "DatasetRegistry"):
        from data import loaders

        return getattr(loaders, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
