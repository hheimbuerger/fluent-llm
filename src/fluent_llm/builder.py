"""Fluent, async builder for Large Language Model (LLM) requests.

This builder uses the delta pattern - it's immutable and accumulates changes
that are applied when creating or executing a conversation.
"""
from __future__ import annotations

import pathlib
import json
from typing import Any, Sequence, Type, IO
from enum import Enum
import inspect
from .utils import asyncify

from pydantic import BaseModel
from .messages import TextMessage, AudioMessage, ImageMessage, AgentMessage, ToolCallMessage, ResponseType, Role, Message
from .model_selector import ModelSelectionStrategy, DefaultModelSelectionStrategy
from .prompt import Prompt
from .tools import Tool
from fluent_llm import usage_tracker
from .conversation import MessageList, LLMConversation, ConversationConfig
from .exceptions import DeltaApplicationError

__all__: Sequence[str] = [
    "llm",
]


_TEMP_last_provider = None


class LLMPromptBuilder:
    """Fluent, immutable builder for LLM requests using delta pattern."""

    def __init__(
        self,
        *,
        conversation: LLMConversation | None = None,
        delta_messages: MessageList | None = None,
        delta_config: dict | None = None,
    ) -> None:
        # New delta-based architecture
        self._conversation: LLMConversation = conversation or LLMConversation()
        self._delta_messages: MessageList = delta_messages or MessageList()
        self._delta_config: dict = delta_config or {}

    def _copy_with_delta_message(self, message: Message) -> "LLMPromptBuilder":
        """Create new builder with additional delta message."""
        new_delta_messages = self._delta_messages.copy()
        new_delta_messages.append(message)
        
        # If this is the first operation on a fresh builder (no deltas and empty conversation),
        # create a new conversation to avoid pollution between parallel tests
        conversation = self._conversation
        if (len(self._delta_messages) == 0 and 
            len(self._delta_config) == 0 and 
            len(self._conversation.messages) == 0):
            # This is the first operation on a fresh builder, create new conversation
            conversation = LLMConversation()
        
        return LLMPromptBuilder(
            conversation=conversation,
            delta_messages=new_delta_messages,
            delta_config=self._delta_config.copy(),
        )
    
    def _copy_with_delta_config(self, **config_updates) -> "LLMPromptBuilder":
        """Create new builder with additional config deltas."""
        new_delta_config = {**self._delta_config, **config_updates}
        
        # If this is the first operation on a fresh builder (no deltas and empty conversation),
        # create a new conversation to avoid pollution between parallel tests
        conversation = self._conversation
        if (len(self._delta_messages) == 0 and 
            len(self._delta_config) == 0 and 
            len(self._conversation.messages) == 0):
            # This is the first operation on a fresh builder, create new conversation
            conversation = LLMConversation()
        
        return LLMPromptBuilder(
            conversation=conversation,
            delta_messages=self._delta_messages.copy(),
            delta_config=new_delta_config,
        )

    # ------------------------------------------------------------------
    # Chainable mutators (all return new instances)
    # ------------------------------------------------------------------
    def agent(self, text: str) -> LLMPromptBuilder:
        """Add a *system* role message describing the agent/persona."""
        return self._copy_with_delta_message(AgentMessage(text=text.strip()))

    def assistant(self, text: str) -> LLMPromptBuilder:
        """Add an assistant message to the conversation."""
        return self._copy_with_delta_message(TextMessage(text=text.strip(), role=Role.ASSISTANT))

    def context(self, text: str) -> LLMPromptBuilder:
        """Add background context (user role)."""
        return self._copy_with_delta_message(TextMessage(text=text.strip()))

    def request(self, text: str) -> LLMPromptBuilder:
        """Add the primary user request message."""
        return self._copy_with_delta_message(TextMessage(text=text.strip()))

    def audio(self, path: str | pathlib.Path) -> LLMPromptBuilder:
        """Add an audio file to the request."""
        path = pathlib.Path(path)
        if path.suffix != '.mp3':
            raise ValueError(f'only .mp3 files are supported, but {path} has extension {path.suffix}')

        return self._copy_with_delta_message(AudioMessage(audio_path=path))

    def image(self, source: str | pathlib.Path | bytes) -> LLMPromptBuilder:
        """Add an image to the request.

        Args:
            source: Either a file path (str or pathlib.Path) or bytes containing the image data.
        """
        if isinstance(source, bytes):
            return self._copy_with_delta_message(ImageMessage(image_data=source))
        else:
            return self._copy_with_delta_message(ImageMessage(image_path=pathlib.Path(source)))

    def file(self, path: str | pathlib.Path) -> LLMPromptBuilder:
        """Attach an image file to the request (basic vision support)."""
        return self.image(path)

    def provider(self, provider: Enum) -> LLMPromptBuilder:
        """Specify a preferred provider for this request.
        
        Args:
            provider: Provider enum (e.g., Providers.ANTHROPIC, Providers.OPENAI)
            
        Returns:
            A new LLMPromptBuilder instance with the provider preference set
            
        Example:
            from fluent_llm import llm, Providers
            llm.provider(Providers.ANTHROPIC).prompt()
        """
        return self._copy_with_delta_config(preferred_provider=provider.value)

    def model(self, model: Enum) -> LLMPromptBuilder:
        """Specify a preferred model for this request.
        
        Args:
            model: Model enum (e.g., Models.CLAUDE_HAIKU_3_5, Models.GPT_4O_MINI)
            
        Returns:
            A new LLMPromptBuilder instance with the model preference set
            
        Example:
            from fluent_llm import llm, Models
            llm.model(Models.CLAUDE_HAIKU_3_5).prompt()
        """
        return self._copy_with_delta_config(preferred_model=model.value)

    def tool(self, tool_function: Any) -> LLMPromptBuilder:
        """Add a single tool definition from function, auto-deriving metadata.
        
        Args:
            tool_function: A callable function to be used as a tool
            
        Returns:
            A new LLMPromptBuilder instance with the tool added
        """
        return self.tools(tool_function)

    def tools(self, *tool_functions: Any) -> LLMPromptBuilder:
        """Add multiple tool definitions from functions, auto-deriving metadata.
        
        Args:
            *tool_functions: Either individual callable functions as separate arguments,
                           or a single list of callable functions
            
        Returns:
            A new LLMPromptBuilder instance with the tools added
            
        Examples:
            # Pass individual functions as arguments
            builder.tools(func1, func2, func3)
            
            # Pass a list of functions
            builder.tools([func1, func2, func3])
        """
        # Handle both individual args and list input
        if len(tool_functions) == 1 and isinstance(tool_functions[0], list):
            # Single argument that is a list - use the list contents
            functions_to_add = tool_functions[0]
        else:
            # Multiple arguments or single non-list argument - use all args
            functions_to_add = tool_functions
        
        new_tools = [Tool.from_function(f) for f in functions_to_add]
        # Get existing tools from delta config or conversation config
        existing_tools = self._delta_config.get("tools", self._conversation._config.tools)
        current_tools = existing_tools + new_tools
        return self._copy_with_delta_config(tools=current_tools)

    # ------------------------------------------------------------------
    # Execution methods
    # ------------------------------------------------------------------
    def prompt_conversation(self, **kwargs: Any) -> LLMConversation:
        """Apply deltas and return conversation for execution.
        
        Args:
            **kwargs: Additional arguments passed to the provider API
        
        Returns:
            LLMConversation that can be iterated to get messages
            
        Example:
            ```python
            conversation = llm.agent("...").request("...").prompt_conversation()
            
            # Iterate through messages
            async for message in conversation:
                print(f"Received: {message}")
                
            # Access continuation builder
            continuation = conversation.continuation
            ```
        """
        try:
            # Apply delta messages
            self._conversation.messages.extend(self._delta_messages)
            
            # Apply delta config
            if self._delta_config:
                self._conversation.apply_config_deltas(self._delta_config)
            
            # Store execution kwargs
            self._conversation._kwargs.update(kwargs)
            
            return self._conversation
        except Exception as e:
            raise DeltaApplicationError(f"Failed to apply deltas to conversation: {str(e)}") from e

    @asyncify
    async def prompt(self, **kwargs: Any) -> str:
        """Execute the prompt and return all text content from the conversation.
        
        This is a convenience method that executes the conversation and returns
        all text content from assistant messages. This includes both intermediate
        text from tool call messages and final assistant text messages. Empty
        strings are skipped.
        
        Args:
            **kwargs: Additional arguments passed to the provider API
            
        Returns:
            Combined text content from all assistant messages in the conversation
        """
        conversation = self.prompt_conversation(**kwargs)
        
        # Collect all text content from the conversation
        text_parts = []
        all_messages = []
        async for message in conversation:
            all_messages.append(message)
            if isinstance(message, TextMessage) and message.role == Role.ASSISTANT:
                if message.text:  # Skip empty strings
                    text_parts.append(message.text)
            elif isinstance(message, ToolCallMessage):
                # Include any text that came with the tool call
                if message.message:  # Skip empty strings
                    text_parts.append(message.message)
        
        # Print verbose output if requested
        if verbose:
            self._print_verbose(conversation.messages)
        
        # Combine all text parts with newlines
        return "\n".join(text_parts) if text_parts else ""

    def expect(self, response_type: ResponseType | Type[BaseModel]) -> LLMPromptBuilder:
        """Specify expected response type.
        
        Args:
            response_type: Either a ResponseType enum or a Pydantic BaseModel class
            
        Returns:
            A new builder with the expected response type set
        """
        return self._copy_with_delta_config(expect_type=response_type)
    
    async def call(self, **kwargs: Any) -> Any:
        """Execute the prompt and return the response.
        
        This method creates a temporary conversation, executes it, and returns
        the final result based on the expected response type.
        """
        # Get the expected type from delta config or default to TEXT
        expect_type = self._delta_config.get("expect_type", ResponseType.TEXT)
        
        # For image/audio/structured output, we need special handling
        if expect_type == ResponseType.IMAGE:
            return await self.prompt_for_image(**kwargs)
        elif expect_type == ResponseType.AUDIO:
            return await self.prompt_for_audio(**kwargs)
        elif inspect.isclass(expect_type) and issubclass(expect_type, BaseModel):
            return await self.prompt_for_type(expect_type, **kwargs)
        else:
            return await self.prompt(**kwargs)
    
    @asyncify
    async def prompt_for_image(self, **kwargs: Any) -> Any:
        """Execute the prompt and return an image response.
        
        This creates a conversation with IMAGE response type and executes it.
        """
        # Create a modified builder with IMAGE expect type
        builder = self._copy_with_delta_config(expect_type=ResponseType.IMAGE)
        
        # Create conversation and execute
        conversation = builder.prompt_conversation(**kwargs)
        
        # For image generation, we need to handle the response differently
        # The provider will return image data
        final_message = None
        async for message in conversation:
            final_message = message
        
        # Return the image data (provider-specific format)
        return final_message
    
    @asyncify
    async def prompt_for_audio(self, **kwargs: Any) -> tuple[str, bytes]:
        """Execute the prompt and return an audio response.
        
        This creates a conversation with AUDIO response type and executes it.
        
        Returns:
            A tuple of (transcript, audio_data) where transcript is the text
            version of the audio and audio_data is the raw audio bytes.
        """
        # Create a modified builder with AUDIO expect type
        builder = self._copy_with_delta_config(expect_type=ResponseType.AUDIO)
        
        # Create conversation and execute
        conversation = builder.prompt_conversation(**kwargs)
        
        # For audio generation, the conversation yields the raw tuple response
        final_message = None
        async for message in conversation:
            final_message = message
        
        # Return the audio data (tuple of transcript and audio bytes)
        return final_message
    
    @asyncify
    async def prompt_for_type(self, response_type: Type[BaseModel], **kwargs: Any) -> Any:
        """Execute the prompt and return a structured response.
        
        Args:
            response_type: A Pydantic BaseModel class to parse the response into
            
        Returns:
            An instance of the specified Pydantic model
        """
        # Create a modified builder with structured output type
        builder = self._copy_with_delta_config(expect_type=response_type)
        
        # Create conversation and execute
        conversation = builder.prompt_conversation(**kwargs)
        
        # Execute and get final response
        final_message = None
        async for message in conversation:
            final_message = message
        
        # Return the structured data (provider will handle parsing)
        return final_message

    @property
    def usage(self):
        """Access usage tracking."""
        return usage_tracker.tracker

    def load_conversation(self, source: str | pathlib.Path | IO | dict) -> LLMConversation:
        """Load a conversation from a file, stream, or dictionary.
        
        This method deserializes a MessageList and creates a new LLMConversation
        with it. The conversation can then be configured with any provider, model,
        or tools using the builder's configuration methods.
        
        Args:
            source: Can be:
                - str: Path to a JSON file containing serialized messages
                - pathlib.Path: Path object to a JSON file
                - IO: An open file-like object (stream) to read from
                - dict: A dictionary containing serialized message data
                
        Returns:
            A new LLMConversation with the loaded messages
            
        Raises:
            FileNotFoundError: If the file path doesn't exist
            json.JSONDecodeError: If the file/stream contains invalid JSON
            MessageListDeserializationError: If the data format is invalid
            
        Examples:
            ```python
            # Load from file path (string)
            conversation = llm.load_conversation("conversation.json")
            
            # Load from Path object
            from pathlib import Path
            conversation = llm.load_conversation(Path("conversation.json"))
            
            # Load from stream
            with open("conversation.json", "r") as f:
                conversation = llm.load_conversation(f)
            
            # Load from dictionary
            data = {"messages": [...], "version": "1.0"}
            conversation = llm.load_conversation(data)
            
            # Continue with any configuration
            continuation = conversation.continuation \\
                .provider("anthropic") \\
                .request("Continue the conversation")
            ```
        """
        try:
            # Handle different input types
            if isinstance(source, dict):
                # Direct dictionary input
                data = source
            elif isinstance(source, (str, pathlib.Path)):
                # File path input
                path = pathlib.Path(source)
                if not path.exists():
                    raise FileNotFoundError(f"Conversation file not found: {path}")
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            elif hasattr(source, 'read'):
                # IO stream input
                content = source.read()
                if isinstance(content, bytes):
                    content = content.decode('utf-8')
                data = json.loads(content)
            else:
                raise ValueError(f"Unsupported source type: {type(source).__name__}. "
                               f"Expected str, Path, IO stream, or dict.")
            
            # Deserialize MessageList
            messages = MessageList.from_dict(data)
            
            # Create new conversation with loaded messages
            # Use the current builder's delta config as the initial config
            config = ConversationConfig()
            if self._delta_config:
                # Apply any config deltas from this builder
                for key, value in self._delta_config.items():
                    if hasattr(config, key):
                        setattr(config, key, value)
            
            return LLMConversation(messages=messages, config=config)
            
        except FileNotFoundError:
            raise
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(
                f"Invalid JSON in conversation data: {e.msg}",
                e.doc,
                e.pos
            ) from e
        except Exception as e:
            raise type(e)(f"Failed to load conversation: {str(e)}") from e


# ---------------------------------------------------------------------------
# Public instance
# ---------------------------------------------------------------------------

# Pre-instantiated LLMPromptBuilder for direct use
llm: LLMPromptBuilder = LLMPromptBuilder()
