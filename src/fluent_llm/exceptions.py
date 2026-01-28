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
