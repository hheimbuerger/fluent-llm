"""Live API tests for basic text generation, usage stats, and serialization.

These tests make real API calls and require valid API keys.
Run with: pytest tests/live/test_live_basics.py -m live
"""
import pytest
from fluent_llm import MessageList


@pytest.mark.live
@pytest.mark.asyncio
async def test_text_generation(provider):
    """Test basic text generation with both providers."""
    response = await provider\
        .agent("You are terse.")\
        .request("Say hi in one word.")\
        .prompt()
    assert isinstance(response, str)
    assert len(response) > 0
    print(f"Text response: {response}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_usage_stats(provider):
    """Test usage statistics tracking on both providers."""
    # Simple text generation
    response = await provider\
        .request("How tall is the Fernsehturm in Berlin?")\
        .prompt()
    assert 'Berlin' in response or 'berlin' in response.lower()

    # Verify usage stats
    assert provider.usage.cost.total_call_cost_usd > 0
    assert len(str(provider.usage)) > 0
    assert 'input_tokens' in provider.usage.cost.breakdown
    assert 'output_tokens' in provider.usage.cost.breakdown
    print(f"Usage stats: {provider.usage}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_serialization_and_restoration(provider):
    """Test conversation serialization and restoration on both providers."""
    # Have a conversation
    conversation = provider\
        .agent("You are helpful. Be concise.")\
        .request("What is Python?")\
        .prompt_conversation()
    
    messages = []
    async for message in conversation:
        messages.append(message)
    
    # Serialize
    data = conversation.messages.to_dict()
    assert "version" in data
    assert "messages" in data
    assert len(data["messages"]) >= 2
    
    # Deserialize
    restored_messages = MessageList.from_dict(data)
    assert len(restored_messages) == len(conversation.messages)
    
    # Verify restoration
    for i, msg in enumerate(restored_messages):
        assert type(msg) == type(conversation.messages[i])
        if hasattr(msg, 'text'):
            assert msg.text == conversation.messages[i].text
    
    print(f"Serialization successful: {len(data['messages'])} messages")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
