"""Unit tests for LLMConversation."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fluent_llm.conversation import LLMConversation, ConversationConfig
from fluent_llm.exceptions import ConversationConfigurationError
from fluent_llm.messages import TextMessage, AgentMessage, Role


class TestConversationInitialization:
    """Test conversation initialization."""
    
    def test_default_initialization(self):
        """Test default conversation initialization."""
        conv = LLMConversation()
        
        assert len(conv.messages) == 0
        assert conv._config is not None
        assert isinstance(conv._config, ConversationConfig)
    
    def test_initialization_with_messages(self):
        """Test initialization with existing messages."""
        from fluent_llm.conversation import MessageList
        
        ml = MessageList()
        ml.append(TextMessage("Hello", Role.USER))
        
        conv = LLMConversation(messages=ml)
        
        assert len(conv.messages) == 1
    
    def test_initialization_with_config(self):
        """Test initialization with custom config."""
        config = ConversationConfig(preferred_provider="anthropic")
        conv = LLMConversation(config=config)
        
        assert conv._config.preferred_provider == "anthropic"


class TestConversationContinuation:
    """Test conversation continuation pattern."""
    
    def test_continuation_property_returns_builder(self):
        """Test that continuation property returns a builder."""
        from fluent_llm.builder import LLMPromptBuilder
        
        conv = LLMConversation()
        continuation = conv.continuation
        
        assert isinstance(continuation, LLMPromptBuilder)
    
    def test_continuation_references_same_conversation(self):
        """Test that continuation builder references the same conversation."""
        conv = LLMConversation()
        continuation = conv.continuation
        
        assert continuation._conversation is conv
    
    def test_continuation_reflects_conversation_state(self):
        """Test that continuation reflects current conversation state."""
        from fluent_llm.conversation import MessageList
        
        conv = LLMConversation()
        conv.messages.append(TextMessage("Hello", Role.USER))
        
        continuation = conv.continuation
        
        # The continuation should reference the same conversation
        assert len(continuation._conversation.messages) == 1


class TestConfigDeltaApplication:
    """Test configuration delta application."""
    
    def test_apply_config_deltas_updates_provider(self):
        """Test applying provider config delta."""
        conv = LLMConversation()
        conv.apply_config_deltas({"preferred_provider": "anthropic"})
        
        assert conv._config.preferred_provider == "anthropic"
    
    def test_apply_config_deltas_updates_model(self):
        """Test applying model config delta."""
        conv = LLMConversation()
        conv.apply_config_deltas({"preferred_model": "gpt-4"})
        
        assert conv._config.preferred_model == "gpt-4"
    
    def test_apply_config_deltas_updates_tools(self):
        """Test applying tools config delta."""
        from fluent_llm.tools import Tool
        
        def my_tool(x: int) -> int:
            """Test tool."""
            return x
        
        tool = Tool.from_function(my_tool)
        conv = LLMConversation()
        conv.apply_config_deltas({"tools": [tool]})
        
        assert len(conv._config.tools) == 1
    
    def test_apply_invalid_config_key_raises_error(self):
        """Test that invalid config key raises error."""
        conv = LLMConversation()
        
        with pytest.raises(ConversationConfigurationError, match="Unknown config key"):
            conv.apply_config_deltas({"invalid_key": "value"})
    
    def test_apply_invalid_tools_type_raises_error(self):
        """Test that invalid tools type raises error."""
        conv = LLMConversation()
        
        with pytest.raises(ConversationConfigurationError, match="must be a list"):
            conv.apply_config_deltas({"tools": "not a list"})


class TestConversationMutability:
    """Test that conversation is mutable."""
    
    def test_messages_can_be_appended(self):
        """Test that messages can be appended to conversation."""
        conv = LLMConversation()
        conv.messages.append(TextMessage("Hello", Role.USER))
        
        assert len(conv.messages) == 1
    
    def test_messages_grow_during_execution(self):
        """Test that messages grow during execution (mocked)."""
        # This will be tested more thoroughly in integration tests
        conv = LLMConversation()
        initial_count = len(conv.messages)
        
        conv.messages.append(TextMessage("New message", Role.ASSISTANT))
        
        assert len(conv.messages) == initial_count + 1


class TestAsyncIteratorProtocol:
    """Test async iterator protocol."""
    
    def test_conversation_has_aiter(self):
        """Test that conversation has __aiter__ method."""
        conv = LLMConversation()
        
        assert hasattr(conv, '__aiter__')
        assert callable(conv.__aiter__)
    
    def test_conversation_has_anext(self):
        """Test that conversation has __anext__ method."""
        conv = LLMConversation()
        
        assert hasattr(conv, '__anext__')
        assert callable(conv.__anext__)
    
    @pytest.mark.asyncio
    async def test_conversation_is_async_iterable(self):
        """Test that conversation can be used in async for loop."""
        conv = LLMConversation()
        
        # Mock the generator creation to avoid actual API calls
        async def mock_generator():
            yield TextMessage("Response", Role.ASSISTANT)
        
        # Replace the _create_generator method instead of setting _generator directly
        # since __aiter__ resets _generator
        conv._create_generator = mock_generator
        
        messages = []
        try:
            async for message in conv:
                messages.append(message)
        except StopAsyncIteration:
            pass
        
        assert len(messages) == 1
    
    @pytest.mark.asyncio
    async def test_manual_anext_iteration(self):
        """Test manual iteration using __anext__() directly."""
        conv = LLMConversation()
        
        # Mock generator that yields multiple messages
        async def mock_generator():
            yield TextMessage("First", Role.ASSISTANT)
            yield TextMessage("Second", Role.ASSISTANT)
        
        conv._create_generator = mock_generator
        
        # Manual iteration using __anext__()
        messages = []
        try:
            while True:
                message = await conv.__anext__()
                messages.append(message)
        except StopAsyncIteration:
            pass
        
        assert len(messages) == 2
        assert messages[0].text == "First"
        assert messages[1].text == "Second"
    
    @pytest.mark.asyncio
    async def test_continuation_after_async_iteration(self):
        """Test that continuation builder is available after async iteration completes."""
        from fluent_llm.builder import LLMPromptBuilder
        
        conv = LLMConversation()
        
        async def mock_generator():
            yield TextMessage("Response", Role.ASSISTANT)
        
        conv._create_generator = mock_generator
        
        # Iterate through conversation
        async for _ in conv:
            pass
        
        # Continuation should be available after iteration
        continuation = conv.continuation
        assert isinstance(continuation, LLMPromptBuilder)
        assert continuation._conversation is conv
    
    @pytest.mark.asyncio
    async def test_multiple_messages_in_sequence(self):
        """Test async iteration with multiple messages in sequence."""
        conv = LLMConversation()
        
        async def mock_generator():
            yield TextMessage("Message 1", Role.ASSISTANT)
            yield TextMessage("Message 2", Role.ASSISTANT)
            yield TextMessage("Message 3", Role.ASSISTANT)
        
        conv._create_generator = mock_generator
        
        messages = []
        async for message in conv:
            messages.append(message)
        
        assert len(messages) == 3
        assert all(isinstance(msg, TextMessage) for msg in messages)


class TestToolExecution:
    """Test tool execution in conversation."""
    
    def test_execute_tool_call_success(self):
        """Test successful tool execution."""
        from fluent_llm.tools import Tool
        
        def my_tool(x: int) -> int:
            """Test tool."""
            return x * 2
        
        tool = Tool.from_function(my_tool)
        config = ConversationConfig(tools=[tool])
        conv = LLMConversation(config=config)
        
        result, error = conv._execute_tool_call("my_tool", {"x": 5})
        
        assert result == 10
        assert error is None
    
    def test_execute_tool_call_error(self):
        """Test tool execution with error."""
        from fluent_llm.tools import Tool
        
        def failing_tool(x: int) -> int:
            """Failing tool."""
            raise ValueError("Tool failed")
        
        tool = Tool.from_function(failing_tool)
        config = ConversationConfig(tools=[tool])
        conv = LLMConversation(config=config)
        
        result, error = conv._execute_tool_call("failing_tool", {"x": 5})
        
        assert result is None
        assert isinstance(error, ValueError)
    
    def test_execute_unknown_tool(self):
        """Test executing unknown tool."""
        conv = LLMConversation()
        
        result, error = conv._execute_tool_call("unknown_tool", {})
        
        assert result is None
        assert isinstance(error, ValueError)
        assert "not found" in str(error)
    
    @pytest.mark.asyncio
    async def test_tool_error_propagates_through_async_iteration(self):
        """Test that tool errors are properly captured during async iteration."""
        from fluent_llm.tools import Tool
        from fluent_llm.messages import ToolCallMessage
        
        def failing_tool(x: int) -> int:
            """Failing tool."""
            raise ValueError("Tool execution failed")
        
        tool = Tool.from_function(failing_tool)
        config = ConversationConfig(tools=[tool])
        conv = LLMConversation(config=config)
        
        # Mock generator that yields a tool call message with error
        async def mock_generator():
            # Simulate tool call with error
            result, error = conv._execute_tool_call("failing_tool", {"x": 5})
            yield ToolCallMessage(
                message="Calling failing tool",
                tool_name="failing_tool",
                tool_call_id="test_call_123",
                arguments={"x": 5},
                result=result,
                error=error
            )
        
        conv._create_generator = mock_generator
        
        messages = []
        async for message in conv:
            messages.append(message)
        
        assert len(messages) == 1
        assert isinstance(messages[0], ToolCallMessage)
        assert messages[0].error is not None
        assert isinstance(messages[0].error, ValueError)
        assert "Tool execution failed" in str(messages[0].error)


class TestLoadConversation:
    """Test load_conversation() convenience method."""
    
    def test_load_from_string_path(self):
        """Test loading conversation from a string file path."""
        import json
        import tempfile
        from pathlib import Path
        from fluent_llm.builder import llm
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            data = {
                "messages": [
                    {"type": "AgentMessage", "text": "You are helpful", "role": "system"},
                    {"type": "TextMessage", "text": "Hello", "role": "user"}
                ],
                "version": "1.0"
            }
            json.dump(data, f)
            temp_path = f.name
        
        try:
            conversation = llm.load_conversation(temp_path)
            
            assert len(conversation.messages) == 2
            assert isinstance(conversation.messages[0], AgentMessage)
            assert conversation.messages[0].text == "You are helpful"
        finally:
            Path(temp_path).unlink()
    
    def test_load_from_path_object(self):
        """Test loading conversation from a Path object."""
        import json
        import tempfile
        from pathlib import Path
        from fluent_llm.builder import llm
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            data = {
                "messages": [
                    {"type": "TextMessage", "text": "Test message", "role": "user"}
                ],
                "version": "1.0"
            }
            json.dump(data, f)
            temp_path = Path(f.name)
        
        try:
            conversation = llm.load_conversation(temp_path)
            assert len(conversation.messages) == 1
        finally:
            temp_path.unlink()
    
    def test_load_from_io_stream(self):
        """Test loading conversation from an IO stream."""
        import json
        from io import StringIO
        from fluent_llm.builder import llm
        
        data = {
            "messages": [
                {"type": "TextMessage", "text": "Stream test", "role": "user"}
            ],
            "version": "1.0"
        }
        stream = StringIO(json.dumps(data))
        
        conversation = llm.load_conversation(stream)
        assert len(conversation.messages) == 1
    
    def test_load_from_dict(self):
        """Test loading conversation from a dictionary."""
        from fluent_llm.builder import llm
        
        data = {
            "messages": [
                {"type": "TextMessage", "text": "Direct dict load", "role": "user"}
            ],
            "version": "1.0"
        }
        
        conversation = llm.load_conversation(data)
        assert len(conversation.messages) == 1
    
    def test_load_nonexistent_file_raises_error(self):
        """Test that loading from nonexistent file raises FileNotFoundError."""
        from fluent_llm.builder import llm
        
        with pytest.raises(FileNotFoundError):
            llm.load_conversation("nonexistent_file.json")
    
    def test_load_with_builder_config(self):
        """Test that loaded conversation can be configured with builder methods."""
        from fluent_llm.builder import llm
        from fluent_llm import Models, Providers
        
        data = {
            "messages": [
                {"type": "TextMessage", "text": "Previous message", "role": "user"}
            ],
            "version": "1.0"
        }
        
        conversation = llm.provider(Providers.ANTHROPIC).model(Models.SONNET_4).load_conversation(data)
        
        assert len(conversation.messages) == 1
        assert conversation._config.preferred_provider == Providers.ANTHROPIC
        assert conversation._config.preferred_model == Models.SONNET_4


class TestSaveConversation:
    """Test save() method on LLMConversation."""
    
    def test_save_to_string_path(self):
        """Test saving conversation to a string file path."""
        import json
        import tempfile
        from pathlib import Path
        from fluent_llm.builder import llm
        
        data = {
            "messages": [
                {"type": "TextMessage", "text": "Test save", "role": "user"}
            ],
            "version": "1.0"
        }
        conversation = llm.load_conversation(data)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            conversation.save(temp_path)
            
            with open(temp_path, 'r') as f:
                saved_data = json.load(f)
            
            assert saved_data["version"] == "1.0"
            assert len(saved_data["messages"]) == 1
        finally:
            Path(temp_path).unlink()
    
    def test_save_to_path_object(self):
        """Test saving conversation to a Path object."""
        import json
        import tempfile
        from pathlib import Path
        from fluent_llm.builder import llm
        
        data = {
            "messages": [
                {"type": "TextMessage", "text": "Test save", "role": "user"}
            ],
            "version": "1.0"
        }
        conversation = llm.load_conversation(data)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = Path(f.name)
        
        try:
            conversation.save(temp_path)
            assert temp_path.exists()
        finally:
            temp_path.unlink()
    
    def test_save_to_io_stream(self):
        """Test saving conversation to an IO stream."""
        import json
        from io import StringIO
        from fluent_llm.builder import llm
        
        data = {
            "messages": [
                {"type": "TextMessage", "text": "Stream save", "role": "user"}
            ],
            "version": "1.0"
        }
        conversation = llm.load_conversation(data)
        
        stream = StringIO()
        conversation.save(stream)
        
        stream.seek(0)
        saved_data = json.load(stream)
        assert len(saved_data["messages"]) == 1
    
    def test_save_creates_parent_directories(self):
        """Test that save creates parent directories if they don't exist."""
        import tempfile
        from pathlib import Path
        from fluent_llm.builder import llm
        
        with tempfile.TemporaryDirectory() as temp_dir:
            nested_path = Path(temp_dir) / "subdir1" / "subdir2" / "conversation.json"
            
            data = {
                "messages": [
                    {"type": "TextMessage", "text": "Test", "role": "user"}
                ],
                "version": "1.0"
            }
            conversation = llm.load_conversation(data)
            
            conversation.save(nested_path)
            assert nested_path.exists()
    
    def test_round_trip_with_file(self):
        """Test that save and load preserve all message data."""
        import json
        import tempfile
        from pathlib import Path
        from fluent_llm.builder import llm
        
        original_data = {
            "messages": [
                {"type": "AgentMessage", "text": "You are helpful", "role": "system"},
                {"type": "TextMessage", "text": "Hello", "role": "user"},
                {"type": "TextMessage", "text": "Hi there!", "role": "assistant"}
            ],
            "version": "1.0"
        }
        original_conversation = llm.load_conversation(original_data)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            original_conversation.save(temp_path)
            restored_conversation = llm.load_conversation(temp_path)
            
            assert len(restored_conversation.messages) == len(original_conversation.messages)
            
            for orig, restored in zip(original_conversation.messages, restored_conversation.messages):
                assert type(orig) == type(restored)
                assert orig.text == restored.text
                assert orig.role == restored.role
        finally:
            Path(temp_path).unlink()
