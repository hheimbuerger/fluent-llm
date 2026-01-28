import pytest
from PIL.Image import Image
from pydantic import BaseModel
from fluent_llm import llm


@pytest.mark.live
@pytest.mark.asyncio
async def test_text_generation_live_async():
    """Live test: asynchronous text generation with the fluent interface (real API)."""
    response = await llm\
        .agent("You are terse.")\
        .request("Say hi in one word.")\
        .prompt()
    assert isinstance(response, str)
    print("Text response:", response)


@pytest.mark.live
def test_text_generation_live_sync():
    """Live test: synchronous text generation with the fluent interface (real API)."""
    response = llm\
        .agent("You are terse.")\
        .request("Say hi in one word.")\
        .prompt()
    assert isinstance(response, str)
    print("Text response:", response)


@pytest.mark.live
@pytest.mark.asyncio
async def test_structured_output_live():
    """Live test: async text generation with structured output (real API)."""
    class EvaluationResult(BaseModel):
        """Example type for structured output."""
        score: int
        reason: str

    response = await llm\
        .agent("You are an art evaluator.")\
        .request("Rate the Mona Lisa on a scale of 1-10 and explain your rating.")\
        .prompt_for_type(EvaluationResult)

    assert isinstance(response, EvaluationResult)
    assert 1 <= response.score <= 10
    assert isinstance(response.reason, str) and len(response.reason) > 0
    print(f"Structured response - Score: {response.score}, Reason: {response.reason}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_image_in():
    """Live test: text generation with image in."""
    response = await llm\
        .agent("You are an art evaluator.")\
        .context("You received this painting from your client.")\
        .image("tests/resources/painting.png")\
        .request("Please evaluate this painting and state your opinion whether it's museum-worthy.")\
        .prompt()
    assert isinstance(response, str)
    assert llm.usage.cost.breakdown['input_tokens_details.image_tokens'].count > 0
    print("Text response:", response)


@pytest.mark.live
@pytest.mark.asyncio
async def test_image_in_structured_out():
    class PaintingEvaluation(BaseModel):
        museum_worthy: bool
        reason: str

    response = await llm \
        .agent("You are an art evaluator.") \
        .context("You received this painting and were tasked to evaluate whether it's museum-worthy.") \
        .image("tests/resources/painting.png") \
        .prompt_for_type(PaintingEvaluation)
    assert isinstance(response, PaintingEvaluation)
    assert len(response.reason) > 0
    assert llm.usage.cost.breakdown['input_tokens_details.image_tokens'].count > 0
    print(response)


@pytest.mark.live
@pytest.mark.asyncio
async def test_image_generation():
    """
    Live test: image generation with the fluent interface (real API).

    This test verifies that:
    1. The API returns a valid image generation response
    2. The response contains the expected fields
    3. The image data can be loaded as a PIL Image
    4. Usage statistics are properly tracked
    """
    # Make the API call with specific image generation parameters
    image = await llm\
        .agent("You are a 17th century classic painter.")\
        .context("You were paid 10 francs for creating a portrait.")\
        .request('Create a portrait of Louis XIV.')\
        .prompt_for_image()

    # Verify the response is an image generation call object
    assert isinstance(image, Image)
    assert image.format in ['PNG', 'JPEG', 'WEBP'], f"Unexpected image format: {image.format}"
    print(f"Generated image: {image.size[0]}x{image.size[1]} {image.format}")

    assert llm.usage.cost.breakdown['output_tokens_details.image_tokens'].count > 0

    # Optionally display the image (uncomment if running interactively)
    # img.show()


@pytest.mark.live
@pytest.mark.asyncio
async def test_audio_in():
    """Live test: text generation with the fluent interface (real API)."""
    response = await llm\
        .agent("You are a biologist.")\
        .audio("tests/resources/maybe_cat.mp3")\
        .request("What animal is this?")\
        .prompt()
    assert isinstance(response, str)
    assert 'cat' in response
    assert llm.usage.cost.breakdown['input_tokens_details.audio_tokens'].count > 0
    print("Text response:", response)


@pytest.mark.live
@pytest.mark.asyncio
async def test_audio_out():
    """Live test: text generation with the fluent interface (real API)."""
    response = await llm\
        .agent("You are a cat.")\
        .request("Meow!")\
        .prompt_for_audio()
    assert isinstance(response[0], str)
    assert isinstance(response[1], bytes)
    assert 'meow' in response[0].lower()
    assert llm.usage.cost.breakdown['output_tokens_details.audio_tokens'].count > 0
    print("Response:", response)


@pytest.mark.live
@pytest.mark.asyncio
async def test_usage_stats():
    """Live test: verify that get_last_call_stats works after an API call."""
    # Make a simple API call
    response = await llm\
        .request("How tall is the Fernsehturm in Berlin?")\
        .prompt()
    assert 'Berlin' in response

    # Get the usage stats
    assert llm.usage.cost.total_call_cost_usd > 0
    assert len(str(llm.usage)) > 0

    # Check that we have both input and output tokens in the stats
    assert 'input_tokens' in llm.usage.cost.breakdown, f"Expected input tokens in cost breakdown, got: {llm.usage.cost}"
    assert 'output_tokens' in llm.usage.cost.breakdown, f"Expected output tokens in cost breakdown, got: {llm.usage.cost}"

    # --- Case 2: image in -> text out
    img_to_text = await llm\
        .context("You received this painting from your client.")\
        .image("tests/resources/painting.png")\
        .request("Please describe this painting briefly.")\
        .prompt()
    assert isinstance(img_to_text, str)

    # Get the usage stats
    assert llm.usage.cost.total_call_cost_usd > 0
    assert len(str(llm.usage)) > 0

    # --- Case 3: text in -> image out
    generated_img = await llm\
        .agent("You are an abstract artist.")\
        .request("Create an abstract painting representing freedom.")\
        .prompt_for_image()
    assert isinstance(generated_img, Image)

    # Get the usage stats
    assert llm.usage.cost.total_call_cost_usd > 0
    assert len(str(llm.usage)) > 0


@pytest.mark.live
@pytest.mark.asyncio
async def test_tool_calling_live():
    """Live test: tool calling with OpenAI provider."""
    
    def get_weather(location: str) -> str:
        """Get the current weather for a location."""
        # Mock implementation for testing
        return f"The weather in {location} is sunny and 22°C"
    
    def calculate(operation: str, a: float, b: float) -> float:
        """Perform a mathematical calculation."""
        if operation == "add":
            return a + b
        elif operation == "multiply":
            return a * b
        elif operation == "subtract":
            return a - b
        elif operation == "divide":
            return a / b if b != 0 else 0
        return 0
    
    # Test single tool call
    response = await llm\
        .agent("You are a helpful assistant with access to tools.")\
        .tools(get_weather)\
        .request("What's the weather like in Paris?")\
        .prompt()
    
    assert isinstance(response, str)
    assert "Paris" in response or "paris" in response.lower()
    print("Tool calling response:", response)
    
    # Test with multiple tools
    response2 = await llm\
        .agent("You are a helpful assistant with access to tools.")\
        .tools(get_weather, calculate)\
        .request("What's 15 plus 27?")\
        .prompt()
    
    assert isinstance(response2, str)
    assert "42" in response2
    print("Multi-tool response:", response2)
