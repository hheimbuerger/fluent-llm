"""Live API tests for structured output (Pydantic models).

These tests make real API calls and require valid API keys.
Run with: pytest tests/live/test_live_structured_output.py -m live
"""
import pytest
from pydantic import BaseModel
from datetime import datetime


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
async def test_structured_output_event_extraction(provider):
    """Test structured output with various data types including datetime."""
    class Event(BaseModel):
        """Event extracted from natural language."""
        name: str
        date: datetime
        duration_hours: float
        is_recurring: bool
        attendees: list[str]

    response = await provider\
        .request("Team standup every Monday at 9am for 30 minutes with Alice and Bob")\
        .prompt_for_type(Event)

    assert isinstance(response, Event)
    assert isinstance(response.name, str) and len(response.name) > 0
    assert isinstance(response.date, datetime)
    assert isinstance(response.duration_hours, float)
    assert response.duration_hours == 0.5  # 30 minutes
    assert response.is_recurring is True
    assert isinstance(response.attendees, list)
    assert len(response.attendees) == 2
    assert "Alice" in response.attendees or "alice" in [a.lower() for a in response.attendees]
    assert "Bob" in response.attendees or "bob" in [a.lower() for a in response.attendees]
    print(f"Event: {response.name}, Date: {response.date}, Duration: {response.duration_hours}h, Recurring: {response.is_recurring}, Attendees: {response.attendees}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
