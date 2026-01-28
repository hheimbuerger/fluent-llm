"""Anthropic provider for Claude models."""
from .claude import AnthropicProvider, ClaudeModel
from ..registry import ProviderRegistry, ProviderID

# Register this provider
ProviderRegistry.register(ProviderID.ANTHROPIC, AnthropicProvider)

__all__ = ['AnthropicProvider', 'ClaudeModel']
