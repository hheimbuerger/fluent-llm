"""Live API tests for image input and generation.

These tests make real API calls and require valid API keys.
Run with: pytest tests/live/test_live_image.py -m live
"""
import pytest
from PIL.Image import Image
from pydantic import BaseModel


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


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
