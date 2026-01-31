# Testing Guide

This project uses pytest with uv. Tests are organized into categories with markers.

## Quick Reference

```bash
# Run all non-live tests (default)
uv run pytest

# Run live tests (requires API keys)
uv run pytest -m live

# Run ALL tests (non-live + live)
uv run pytest -m ""

# Run specific test file
uv run pytest tests/live/test_live_structured_output.py -m live

# Run with verbose output and short traceback
uv run pytest -v --tb=short
```

## Test Categories

| Directory | Marker | Description |
|-----------|--------|-------------|
| `tests/unit/` | `@pytest.mark.unit` | Fast, mocked tests |
| `tests/integration/` | `@pytest.mark.integration` | Component interaction tests |
| `tests/live/` | `@pytest.mark.live` | Real API calls (costs money) |
| `tests/doctests/` | - | Markdown doctest files |

## Important Notes

- **Default behavior**: `pytest` excludes live tests automatically (configured in `pyproject.toml` with `addopts = "-m 'not live'"`)
- **Live tests require**: `-m live` flag to run
- **API keys**: Set `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` environment variables, or use `.env` file
- **Async support**: `asyncio_mode = "auto"` is configured, no need for `@pytest.mark.asyncio` on every test

## Common Patterns

```bash
# Run specific provider's live tests
uv run pytest tests/live/test_live_structured_output.py -m live -k anthropic

# Run with full traceback on failure
uv run pytest -m live --tb=long

# Run and stop on first failure
uv run pytest -m live -x
```
