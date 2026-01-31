"""Unit tests for tool calling edge cases and regressions.

These tests verify that text is correctly extracted from messages,
particularly the edge case where text appears in ToolCallMessage.message
but the final TextMessage is empty.
"""
import pytest
from fluent_llm.messages import TextMessage, ToolCallMessage, Role


def extract_text_from_messages(messages: list) -> str:
    """Extract text from messages the same way .prompt() does.
    
    This mirrors the logic in LLMPromptBuilder.prompt() for testing.
    """
    text_parts = []
    for message in messages:
        if isinstance(message, TextMessage) and message.role == Role.ASSISTANT:
            if message.text:  # Skip empty strings
                text_parts.append(message.text)
        elif isinstance(message, ToolCallMessage):
            # Include any text that came with the tool call
            if message.message:  # Skip empty strings
                text_parts.append(message.message)
    
    return "\n".join(text_parts) if text_parts else ""


class TestToolCallTextExtraction:
    """Tests for extracting text from tool call conversations."""
    
    def test_text_in_tool_message_empty_final_message(self):
        """Edge case: text in ToolCallMessage.message, empty final TextMessage.
        
        This was the bug - Anthropic sometimes puts response text in the tool_use
        block and returns an empty final message. We should still get the text.
        """
        messages = [
            ToolCallMessage(
                tool_call_id="call_123",
                tool_name="get_weather",
                arguments={"city": "Seattle"},
                message="Let me check the weather for you:",  # Text WITH tool call
                result="72°F and sunny"
            ),
            TextMessage(text="", role=Role.ASSISTANT)  # Empty final response
        ]
        
        result = extract_text_from_messages(messages)
        
        assert result != "", "Result should not be empty"
        assert result == "Let me check the weather for you:"
    
    def test_text_in_both_messages(self):
        """Normal case: text in both tool message and final message.
        
        Both should be combined.
        """
        messages = [
            ToolCallMessage(
                tool_call_id="call_123",
                tool_name="get_weather",
                arguments={"city": "Seattle"},
                message="Let me check that:",
                result="72°F"
            ),
            TextMessage(text="The weather is nice!", role=Role.ASSISTANT)
        ]
        
        result = extract_text_from_messages(messages)
        
        assert "Let me check that:" in result
        assert "The weather is nice!" in result
        assert result == "Let me check that:\nThe weather is nice!"
    
    def test_empty_strings_are_skipped(self):
        """Empty strings should not create extra newlines."""
        messages = [
            ToolCallMessage(
                tool_call_id="call_123",
                tool_name="dummy",
                arguments={},
                message="",  # Empty
                result="result"
            ),
            TextMessage(text="Final result.", role=Role.ASSISTANT)
        ]
        
        result = extract_text_from_messages(messages)
        
        assert result == "Final result."
        assert "\n" not in result  # No extra newlines
    
    def test_multiple_tool_calls_with_text(self):
        """Multiple tool calls, each with text."""
        messages = [
            ToolCallMessage(
                tool_call_id="call_1",
                tool_name="tool1",
                arguments={},
                message="First I'll do this:",
                result="done"
            ),
            ToolCallMessage(
                tool_call_id="call_2",
                tool_name="tool2",
                arguments={},
                message="Now I'll do that:",
                result="done"
            ),
            TextMessage(text="All done!", role=Role.ASSISTANT)
        ]
        
        result = extract_text_from_messages(messages)
        
        assert "First I'll do this:" in result
        assert "Now I'll do that:" in result
        assert "All done!" in result
    
    def test_only_final_text_message(self):
        """Tool call with no text, only final message has text."""
        messages = [
            ToolCallMessage(
                tool_call_id="call_123",
                tool_name="dummy",
                arguments={},
                message=None,  # No text with tool call
                result="result"
            ),
            TextMessage(text="Here's the result.", role=Role.ASSISTANT)
        ]
        
        result = extract_text_from_messages(messages)
        
        assert result == "Here's the result."
    
    def test_user_messages_are_ignored(self):
        """User messages should not be included in the result."""
        messages = [
            TextMessage(text="What's the weather?", role=Role.USER),
            ToolCallMessage(
                tool_call_id="call_123",
                tool_name="get_weather",
                arguments={},
                message="Checking...",
                result="sunny"
            ),
            TextMessage(text="It's sunny!", role=Role.ASSISTANT)
        ]
        
        result = extract_text_from_messages(messages)
        
        assert "What's the weather?" not in result
        assert "Checking..." in result
        assert "It's sunny!" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
