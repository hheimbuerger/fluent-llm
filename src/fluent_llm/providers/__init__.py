"""LLM Providers package.

This package contains implementations for different LLM providers.
Providers are automatically registered when imported.
"""
from .registry import ProviderID, ProviderRegistry, Providers

# Import providers to trigger registration
from . import anthropic
from . import openai

__all__ = [
    'ProviderID',
    'ProviderRegistry', 
    'Providers',
    'anthropic',
    'openai',
]
