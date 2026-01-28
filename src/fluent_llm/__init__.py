"""Top-level package for fluent-llm."""

from importlib import metadata

from .builder import llm
from .conversation import MessageList

__all__ = [
    "llm",          # Primary interface - the main builder instance
    "MessageList",  # For conversation serialization/deserialization
]

# All exceptions should be imported from fluent_llm.exceptions.

try:
    __version__ = metadata.version(__name__)
except metadata.PackageNotFoundError:  # pragma: no cover
    # package is not installed
    __version__ = "0.0.0"
