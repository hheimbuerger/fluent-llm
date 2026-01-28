"""Live API integration tests with provider parametrization.

These tests make real API calls and require valid API keys.
Run with: pytest tests/live/test_live_api.py -m live
"""
import pytest
from PIL.Image import Image
from pydantic import BaseModel
from fluent_llm import llm, MessageList, Providers, Models
from fluent_llm.conversation import LLMConversation
from fluent_llm.messages import TextMessage, AgentMessage, ToolCallMessage, Role


# Provider fixture with parametrization
@pytest.fixture(params=[Providers.OPENAI, Providers.ANTHROPIC])
def provider(request):
    """Provider fixture that runs tests with both OpenAI and Anthropic."""
    return llm.provider(request.param)


@pytest.fixture
def openai_only():
    """OpenAI-only provider fixture for provider-specific tests."""
    return llm.provider(Providers.OPENAI)


# Tests that run on both providers
@pytest.mark.live
@pytest.mark.asyncio
async def test_text_generation(provider):
    """Test text generation with both providers."""
    response = await provider\
        .agent("You are terse.")\
        .request("Say hi in one word.")\
        .prompt()
    assert isinstance(response, str)
    assert len(response) > 0
    print(f"Text response: {response}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_structured_output(provider):
    """Test structured output with both providers."""
    class EvaluationResult(BaseModel):
        """Example type for structured output."""
        score: int
        reason: str

    response = await provider\
        .agent("You are an art evaluator.")\
        .request("Rate the Mona Lisa on a scale of 1-10 and explain your rating.")\
        .prompt_for_type(EvaluationResult)

    assert isinstance(response, EvaluationResult)
    assert 1 <= response.score <= 10
    assert isinstance(response.reason, str) and len(response.reason) > 0
    print(f"Structured response - Score: {response.score}, Reason: {response.reason}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_image_input(provider):
    """Test text generation with image input on both providers."""
    response = await provider\
        .agent("You are an art evaluator.")\
        .context("You received this painting from your client.")\
        .image("tests/resources/painting.png")\
        .request("Please evaluate this painting and state your opinion whether it's museum-worthy.")\
        .prompt()
    assert isinstance(response, str)
    assert len(response) > 0
    print(f"Image evaluation response: {response}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_image_input_structured_output(provider):
    """Test image input with structured output on both providers."""
    class PaintingEvaluation(BaseModel):
        museum_worthy: bool
        reason: str

    response = await provider\
        .agent("You are an art evaluator.")\
        .context("You received this painting and were tasked to evaluate whether it's museum-worthy.")\
        .image("tests/resources/painting.png")\
        .prompt_for_type(PaintingEvaluation)
    
    assert isinstance(response, PaintingEvaluation)
    assert len(response.reason) > 0
    print(f"Structured evaluation: {response}")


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
async def test_tool_calling_with_prompt(provider):
    """Test tool calling with .prompt() - automatic tool unrolling."""
    from unittest.mock import Mock
    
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
    from unittest.mock import Mock
    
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


# OpenAI-specific tests
@pytest.mark.live
@pytest.mark.asyncio
async def test_image_generation_openai(openai_only):
    """Test image generation (OpenAI only)."""
    image = await openai_only\
        .agent("You are a 17th century classic painter.")\
        .context("You were paid 10 francs for creating a portrait.")\
        .request('Create a portrait of Louis XIV.')\
        .prompt_for_image()

    assert isinstance(image, Image)
    assert image.format in ['PNG', 'JPEG', 'WEBP']
    print(f"Generated image: {image.size[0]}x{image.size[1]} {image.format}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_audio_input_openai(openai_only):
    """Test audio input (OpenAI only)."""
    response = await openai_only\
        .agent("You are a biologist.")\
        .audio("tests/resources/maybe_cat.mp3")\
        .request("What animal is this?")\
        .prompt()
    
    assert isinstance(response, str)
    assert 'cat' in response.lower()
    print(f"Audio input response: {response}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_audio_output_openai(openai_only):
    """Test audio output (OpenAI only)."""
    response = await openai_only\
        .agent("You are a cat.")\
        .request("Meow!")\
        .prompt_for_audio()
    
    assert isinstance(response[0], str)
    assert isinstance(response[1], bytes)
    assert 'meow' in response[0].lower()
    print(f"Audio output response: {response[0]}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
