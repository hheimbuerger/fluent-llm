"""Exceptions used throughout the fluent-llm package.

All exceptions that users might need to catch should be imported from this module.
"""


class LLMRefusalError(RuntimeError):
    """Raised when the LLM refuses to process a request.
    
    This typically happens when the request violates the model's content policy
    or other safety constraints.
    """
    def __init__(self, message: str, *args, **kwargs):
        super().__init__(message, *args, **kwargs)
        self.message = message

    def __str__(self) -> str:
        return f"LLM refused to process the request: {self.message}"


class MessageListDeserializationError(Exception):
    """Raised when MessageList deserialization fails due to invalid data format."""
    pass


class DeltaApplicationError(Exception):
    """Raised when deltas cannot be applied to a conversation."""
    pass


class ConversationConfigurationError(Exception):
    """Raised when conversation configuration is invalid."""
    pass


class MaxTokensExceededError(RuntimeError):
    """Raised when the LLM response was truncated due to reaching the max tokens limit.
    
    This happens when the model's output exceeds the configured max_tokens parameter.
    The response is incomplete and continuation logic would be needed to get the full output.
    """
    def __init__(self, provider: str, message: str | None = None):
        self.provider = provider
        self.message = message or f"Generation stopped due to max tokens limit"
        super().__init__(self.message)

    def __str__(self) -> str:
        return f"{self.provider}: {self.message}"
