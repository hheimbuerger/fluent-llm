"""Live API tests for structured output (Pydantic models).

These tests make real API calls and require valid API keys.
Run with: pytest tests/live/test_live_structured_output.py -m live
"""
import pytest
from pydantic import BaseModel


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


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
