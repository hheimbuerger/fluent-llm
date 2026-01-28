"""Live API tests for tool calling and conversations.

These tests make real API calls and require valid API keys.
Run with: pytest tests/live/test_live_tool_calling.py -m live
"""
import pytest
from unittest.mock import Mock


@pytest.mark.live
@pytest.mark.asyncio
async def test_tool_calling_with_prompt(provider):
    """Test tool calling with .prompt() - automatic tool unrolling."""
    # Create a real function that we'll spy on
    call_tracker = Mock()
    
    def get_weather(location: str) -> str:
        """Get the current weather for a location.
        
        Args:
            location: The city name
            
        Returns:
            Weather description
        """
        # Track the call
        call_tracker(location=location)
        return f"The weather in {location} is sunny and 22°C"
    
    # Let the model selector choose the appropriate model for tool calling
    response = await provider\
        .agent("You are a helpful assistant. Use the get_weather tool when asked about weather.")\
        .tool(get_weather)\
        .request("What's the weather like in Paris?")\
        .prompt()
    
    # Assert the tool was actually called by the LLM
    assert call_tracker.called, "Tool was not called by the LLM"
    assert call_tracker.call_count >= 1, f"Tool was called {call_tracker.call_count} times"
    
    # Verify the tool was called with the correct argument
    call_args = call_tracker.call_args
    assert call_args is not None, "Tool was called but no arguments captured"
    location_arg = call_args[1].get('location')
    assert location_arg is not None, "Tool was called without location argument"
    assert "paris" in location_arg.lower(), f"Tool was called with unexpected location: {location_arg}"
    
    # Verify the final response includes the tool result
    assert isinstance(response, str)
    assert "Paris" in response or "paris" in response.lower()
    assert "sunny" in response.lower() or "22" in response
    
    print(f"Tool was called {call_tracker.call_count} time(s) with: {call_tracker.call_args}")
    print(f"Final response: {response}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_tool_calling_with_prompt_conversation(provider):
    """Test tool calling with .prompt_conversation() - manual iteration."""
    # Create a real function that we'll spy on
    call_tracker = Mock()
    
    def get_weather(location: str) -> str:
        """Get current weather for a location.
        
        Args:
            location: The city name
            
        Returns:
            Weather description
        """
        # Track the call
        call_tracker(location=location)
        return f"Weather in {location}: Sunny, 25°C"
    
    # Let the model selector choose the appropriate model for tool calling
    conversation = provider\
        .agent("You are a helpful assistant. Use the get_weather tool when asked about weather.")\
        .tool(get_weather)\
        .request("What's the weather in Tokyo?")\
        .prompt_conversation()
    
    # Collect messages by iterating
    messages = []
    async for message in conversation:
        messages.append(message)
    
    # Assert the tool was actually called by the LLM
    assert call_tracker.called, "Tool was not called by the LLM"
    assert call_tracker.call_count >= 1, f"Tool was called {call_tracker.call_count} times"
    
    # Verify the tool was called with the correct argument
    call_args = call_tracker.call_args
    assert call_args is not None, "Tool was called but no arguments captured"
    location_arg = call_args[1].get('location')
    assert location_arg is not None, "Tool was called without location argument"
    assert "tokyo" in location_arg.lower(), f"Tool was called with unexpected location: {location_arg}"
    
    # Verify we got messages
    assert len(messages) >= 1, "No messages received from conversation"
    
    # Verify final response mentions Tokyo and the weather
    final_response = str(messages[-1])
    assert "Tokyo" in final_response or "tokyo" in final_response.lower()
    assert "sunny" in final_response.lower() or "25" in final_response
    
    print(f"Tool was called {call_tracker.call_count} time(s) with: {call_tracker.call_args}")
    print(f"Received {len(messages)} messages")
    print(f"Final response: {final_response}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_conversation_continuation(provider):
    """Test conversation continuation on both providers."""
    # First turn
    conversation = provider\
        .agent("You are helpful. Be concise.")\
        .request("What is 2+2?")\
        .prompt_conversation()
    
    messages1 = []
    async for message in conversation:
        messages1.append(message)
    
    assert len(messages1) >= 1
    first_response = messages1[-1].text
    assert "4" in first_response or "four" in first_response.lower()
    
    # Continue conversation
    continuation = conversation.continuation
    next_conversation = continuation.request("What is that plus 3?").prompt_conversation()
    
    messages2 = []
    async for message in next_conversation:
        messages2.append(message)
    
    assert len(messages2) >= 1
    second_response = messages2[-1].text
    assert "7" in second_response or "seven" in second_response.lower()
    print(f"Continuation response: {second_response}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
