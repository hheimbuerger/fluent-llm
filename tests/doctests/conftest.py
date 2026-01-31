"""Pytest configuration for doctests.

This provides pre-imported symbols for all markdown doctests.
"""
import pytest
import fluent_llm


@pytest.fixture(autouse=True)
def doctest_namespace(doctest_namespace):
    """Pre-import common symbols for doctests."""
    # Add all public symbols to the namespace
    for name in fluent_llm.__all__:
        doctest_namespace[name] = getattr(fluent_llm, name)
    
    return doctest_namespace
