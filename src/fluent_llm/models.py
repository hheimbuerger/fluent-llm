"""Unified model registry for all providers.

This module provides a single place where users can discover all available models
with IDE autocomplete support. The Models class is dynamically populated from
all registered providers.
"""
from enum import Enum
from typing import Union


# Import to trigger provider registration
from . import providers  # noqa: F401


# Type alias for any model enum
ModelID = Union[Enum, ...]  # Will be populated dynamically


class ModelsMeta(type):
    """Metaclass that dynamically populates Models class with all provider models."""
    
    def __new__(mcs, name, bases, namespace):
        # Import here to ensure providers are registered
        from .providers.registry import ProviderRegistry
        
        # Collect all models from all providers
        for model in ProviderRegistry.get_all_models():
            # Use the enum value as the attribute name
            # e.g., ClaudeModel.HAIKU_3_5 becomes Models.HAIKU_3_5
            attr_name = model.id.name
            namespace[attr_name] = model.id
        
        return super().__new__(mcs, name, bases, namespace)


class Models(metaclass=ModelsMeta):
    """Unified registry of all available models across providers.
    
    This class is dynamically populated with all models from registered providers.
    Each provider's model enums are exposed as attributes.
    
    Usage:
        llm.model(Models.HAIKU_3_5).prompt()
        llm.model(Models.GPT_4O_MINI).prompt()
    
    Available models are populated at import time from all registered providers.
    """
    pass


# For backwards compatibility - export provider-specific enums
from .providers.anthropic.claude import ClaudeModel  # noqa: E402
from .providers.openai.gpt import GPTModel  # noqa: E402


__all__ = [
    'Models',
    'ModelID',
    'ClaudeModel',
    'GPTModel',
]
