"""Live API tests for audio input and output.

These tests make real API calls and require valid API keys.
Run with: pytest tests/live/test_live_audio.py -m live
"""
import pytest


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
