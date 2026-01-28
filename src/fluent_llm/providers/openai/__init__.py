"""OpenAI provider for GPT models."""
from .gpt import OpenAIProvider, GPTModel
from ..registry import ProviderRegistry, ProviderID

# Register this provider
ProviderRegistry.register(ProviderID.OPENAI, OpenAIProvider)

__all__ = ['OpenAIProvider', 'GPTModel']
