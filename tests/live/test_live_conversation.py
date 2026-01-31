"""Live API tests for conversation flows and continuation.

These tests make real API calls and require valid API keys.
Run with: pytest tests/live/test_live_conversation.py -m live
"""
import pytest
from fluent_llm import llm, MessageList
from fluent_llm.conversation import LLMConversation
from fluent_llm.messages import TextMessage, AgentMessage, Role


@pytest.mark.live
@pytest.mark.asyncio
async def test_continue_after_restoration(provider):
    """Test continuing a conversation after serialization and restoration."""
    # Create and serialize a conversation
    conversation = LLMConversation()
    conversation.messages.append(AgentMessage("You are helpful"))
    conversation.messages.append(TextMessage("Hello", Role.USER))
    conversation.messages.append(TextMessage("Hi!", Role.ASSISTANT))
    
    data = conversation.messages.to_dict()
    
    # Restore
    restored_messages = MessageList.from_dict(data)
    restored_conversation = LLMConversation(messages=restored_messages)
    
    # Continue with a new request
    continuation = restored_conversation.continuation
    builder = continuation.request("What is 2+2? Reply with just the number.")
    next_conversation = builder.begin_conversation()
    
    messages = []
    async for message in next_conversation:
        messages.append(message)
    
    # Verify we got a response
    assert len(messages) == 1
    assert messages[0].text
    
    # Verify all messages are preserved (agent + user + assistant + user + assistant)
    assert len(next_conversation.messages) >= 4
    print(f"Continued conversation: {messages[0].text}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_multi_turn_conversation(provider):
    """Test multi-turn conversation flow."""
    # First turn
    conversation = provider\
        .agent("You are helpful. Be concise.")\
        .request("What is the capital of France?")\
        .begin_conversation()
    
    messages = []
    async for message in conversation:
        messages.append(message)
    
    assert len(messages) >= 1
    first_response = messages[-1].text
    assert "Paris" in first_response or "paris" in first_response.lower()
    
    # Second turn using continuation
    continuation = conversation.continuation
    second_conversation = continuation.request("And what about Germany?").begin_conversation()
    
    messages2 = []
    async for message in second_conversation:
        messages2.append(message)
    
    assert len(messages2) >= 1
    second_response = messages2[-1].text
    assert "Berlin" in second_response or "berlin" in second_response.lower()
    
    print(f"Turn 1: {first_response}")
    print(f"Turn 2: {second_response}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-m", "live"])
