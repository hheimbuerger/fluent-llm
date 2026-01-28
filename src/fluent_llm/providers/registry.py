"""Provider registry for managing available LLM providers."""
from enum import Enum
from typing import Dict, Type, List
from .provider import LLMProvider, LLMModel


class ProviderID(str, Enum):
    """Enum of available provider identifiers."""
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


class ProviderRegistry:
    """Registry for LLM providers.
    
    Providers register themselves here so they can be looked up by ID.
    Also collects all models from registered providers.
    """
    _providers: Dict[str, Type[LLMProvider]] = {}
    
    @classmethod
    def register(cls, provider_id: ProviderID, provider_class: Type[LLMProvider]) -> None:
        """Register a provider class.
        
        Args:
            provider_id: The provider's enum ID
            provider_class: The provider class (not instance)
        """
        cls._providers[provider_id.value] = provider_class
    
    @classmethod
    def get(cls, provider_id: ProviderID | str) -> Type[LLMProvider]:
        """Get a provider class by ID.
        
        Args:
            provider_id: Provider enum or string
            
        Returns:
            The provider class
            
        Raises:
            KeyError: If provider not found
        """
        key = provider_id.value if isinstance(provider_id, Enum) else provider_id
        if key not in cls._providers:
            available = list(cls._providers.keys())
            raise KeyError(f"Provider '{key}' not found. Available: {available}")
        return cls._providers[key]
    
    @classmethod
    def create(cls, provider_id: ProviderID | str) -> LLMProvider:
        """Create a provider instance by ID.
        
        Args:
            provider_id: Provider enum or string
            
        Returns:
            A new provider instance
        """
        provider_class = cls.get(provider_id)
        return provider_class()
    
    @classmethod
    def get_all_models(cls) -> List[LLMModel]:
        """Get all models from all registered providers.
        
        Returns:
            List of all LLMModel objects across all providers
        """
        all_models = []
        for provider_class in cls._providers.values():
            # Create an instance to access the models property
            provider_instance = provider_class()
            all_models.extend(provider_instance.models)
        return all_models


# Unified provider access for autocomplete
class Providers:
    """Unified registry of all available providers.
    
    Usage:
        llm.provider(Providers.ANTHROPIC).prompt()
        llm.provider(Providers.OPENAI).prompt()
    """
    ANTHROPIC = ProviderID.ANTHROPIC
    OPENAI = ProviderID.OPENAI


__all__ = ['ProviderID', 'ProviderRegistry', 'Providers']
