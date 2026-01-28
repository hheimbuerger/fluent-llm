from abc import ABC, abstractmethod
from typing import Optional, NamedTuple, Tuple, Any, Dict
from enum import Enum
import re
from decimal import Decimal
from ..prompt import Prompt


class LLMModel(NamedTuple):
    id: Enum  # Primary key - the enum reference (e.g., ClaudeModel.HAIKU_3_5)
    technical_name: str  # Technical model name used in API calls (e.g., "claude-3-5-haiku-20241022")
    display_name: str  # Human-readable name for UI (e.g., "Claude 3.5 Haiku")
    text_input: bool
    image_input: bool
    audio_input: bool
    text_output: bool
    image_output: bool
    audio_output: bool
    structured_output: bool
    supports_tools: bool  # Whether the model supports tool/function calling
    price_per_million_text_tokens_input: Decimal
    price_per_million_text_tokens_output: Decimal
    price_per_million_image_tokens_input: Decimal
    price_per_million_image_tokens_output: Decimal
    price_per_million_audio_tokens_input: Decimal
    price_per_million_audio_tokens_output: Decimal
    additional_pricing: dict


class LLMProvider(ABC):
    def __init__(self):
        pass

    @property
    @abstractmethod
    def models(self) -> Tuple[LLMModel]:
        """Get all available models."""

    @abstractmethod
    async def prompt_via_api(
        self,
        model: LLMModel,
        p: Prompt,
        conversation_state=None,
        **kwargs: Any
    ) -> Any:
        """Make an async call to the provider's API with the given prompt and return the response.
        
        Args:
            model: The LLMModel to use for the API call
            p: Prompt containing messages and configuration
            conversation_state: Optional conversation state
            **kwargs: Additional provider-specific arguments
        """
    
    @abstractmethod
    def get_token_type_to_price_mapping(self) -> dict:
        """Get the mapping from token type names to pricing field names.
        
        This maps token types that appear in usage details to the corresponding
        pricing fields on the LLMModel. Override in subclasses for provider-specific mappings.
        
        Returns:
            Dictionary mapping token type names to pricing field base names.
            The base names will have '_input' or '_output' appended automatically.
        """
    
    def get_model_by_id(self, model_id: Enum) -> Optional[LLMModel]:
        """Get model by its enum ID.
        
        Args:
            model_id: The enum ID (e.g., ClaudeModel.HAIKU_3_5)
        
        Returns:
            The matching LLMModel or None if not found.
        """
        for model in self.models:
            if model.id == model_id:
                return model
        return None
    
    def get_model_by_technical_name(self, technical_name: str) -> Optional[LLMModel]:
        """Get model by its technical name (from API response).
        
        Args:
            technical_name: The technical model name (e.g., "claude-3-5-haiku-20241022")
        
        Returns:
            The matching LLMModel or None if not found.
        """
        for model in self.models:
            if model.technical_name == technical_name:
                return model
        return None
    
    def get_model_by_user_string(self, user_string: str) -> Optional[LLMModel]:
        """Get model by user-provided string (enum value or technical name).
        
        Args:
            user_string: User-provided string (e.g., "claude-3.5-haiku" or technical name)
        
        Returns:
            The matching LLMModel or None if not found.
        """
        # Try matching against enum values first
        for model in self.models:
            if model.id.value == user_string:
                return model
        
        # Fall back to technical name
        return self.get_model_by_technical_name(user_string)

    def check_capabilities(
            self,
            model: LLMModel,
            p: Prompt,
        ) -> None:
        """
        Validate that the selected model has all required capabilities for the current request.

        Args:
            model: The LLMModel to validate
            p: Prompt containing the conversation history and expected response type

        Raises:
            ValueError: If the model doesn't support required capabilities
        """
        # Validate model capabilities
        if p.text_in and not model.text_input:
            raise ValueError(f"Model {model.display_name} does not support text input")

        if p.text_out and not model.text_output:
            raise ValueError(f"Model {model.display_name} does not support text output")

        if p.audio_in and not model.audio_input:
            raise ValueError(f"Model {model.display_name} does not support audio input")

        if p.audio_out and not model.audio_output:
            raise ValueError(f"Model {model.display_name} does not support audio output")

        if p.image_in and not model.image_input:
            raise ValueError(f"Model {model.display_name} does not support image input")

        if p.image_out and not model.image_output:
            raise ValueError(f"Model {model.display_name} does not support image output")

        if p.has_tools and not model.supports_tools:
            raise ValueError(f"Model {model.display_name} does not support tool calling")
