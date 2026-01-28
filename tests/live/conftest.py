"""Shared fixtures for live API integration tests.

These fixtures are automatically available to all test modules in the live/ directory.
"""
import pytest
from fluent_llm import llm, Providers


@pytest.fixture(params=[Providers.OPENAI, Providers.ANTHROPIC])
def provider(request):
    """Provider fixture that runs tests with both OpenAI and Anthropic.
    
    Usage:
        @pytest.mark.live
        @pytest.mark.asyncio
        async def test_something(provider):
            response = await provider.request("Hello").prompt()
    """
    return llm.provider(request.param)


@pytest.fixture
def openai_only():
    """OpenAI-only provider fixture for provider-specific tests.
    
    Usage:
        @pytest.mark.live
        @pytest.mark.asyncio
        async def test_openai_feature(openai_only):
            response = await openai_only.request("Hello").prompt()
    """
    return llm.provider(Providers.OPENAI)


@pytest.fixture
def anthropic_only():
    """Anthropic-only provider fixture for provider-specific tests.
    
    Usage:
        @pytest.mark.live
        @pytest.mark.asyncio
        async def test_anthropic_feature(anthropic_only):
            response = await anthropic_only.request("Hello").prompt()
    """
    return llm.provider(Providers.ANTHROPIC)
