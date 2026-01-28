"""Top-level package for fluent-llm."""

from importlib import metadata

from .builder import llm
from .conversation import MessageList
from .models import Models, ClaudeModel, GPTModel
from .providers import Providers

__all__ = [
    "llm",          # Primary interface - the main builder instance
    "MessageList",  # For conversation serialization/deserialization
    "Models",       # Unified model registry for autocomplete
    "Providers",    # Unified provider registry for autocomplete
]

# All exceptions should be imported from fluent_llm.exceptions.

try:
    __version__ = metadata.version(__name__)
except metadata.PackageNotFoundError:  # pragma: no cover
    # package is not installed
    __version__ = "0.0.0"
