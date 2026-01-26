# Testing Guide

## Running Tests

### Quick Start

```bash
# Run all non-live tests (recommended for development)
pytest tests/ -m "not live"

# Run all tests including live tests
pytest tests/

# Run only live tests
pytest tests/ -m live
```

### Non-Live Tests (Default)

These tests use mocks and don't make real API calls:

```bash
pytest tests/ -m "not live"
```

- ✅ Fast (no network calls)
- ✅ No API keys needed
- ✅ Safe for CI/CD
- ✅ Safe for parallel execution

### Live Tests

These tests make real API calls and require valid API keys:

```bash
# Set API keys first
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-..."

# Run live tests
pytest tests/ -m live
```

- ⚠️ Requires valid API keys
- ⚠️ Makes real API calls (costs money)
- ⚠️ Slower (network latency)

## Test Organization

### By Type

- **Unit tests**: Test individual components in isolation
  - `test_builder.py`, `test_conversation.py`, `test_message_list.py`
  
- **Integration tests**: Test component interactions
  - `test_integration.py`, `test_core_architecture.py`
  
- **Live API tests**: Test with real API calls
  - `test_live_api.py`, `test_live_api_openai.py`, `test_live_api_anthropic.py`

### By Marker

Tests are marked with pytest markers:

- `@pytest.mark.live` - Tests that make real API calls
- `@pytest.mark.unit` - Unit tests (optional, for filtering)
- `@pytest.mark.integration` - Integration tests (optional, for filtering)

## Running Specific Tests

```bash
# Run a specific test file
pytest tests/test_builder.py

# Run a specific test class
pytest tests/test_builder.py::TestBuilderImmutability

# Run a specific test function
pytest tests/test_builder.py::TestBuilderImmutability::test_agent_returns_new_instance

# Run with verbose output
pytest tests/ -v

# Run in parallel (requires pytest-xdist)
pytest tests/ -m "not live" -n auto
```

## Configuration

Test configuration is in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
markers = [
    "live: marks tests that make real API calls",
    "unit: marks unit tests",
    "integration: marks integration tests",
]
```

## API Keys for Live Tests

### Environment Variables

```bash
# Unix/macOS
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-..."

# Windows (PowerShell)
$env:OPENAI_API_KEY="sk-..."
$env:ANTHROPIC_API_KEY="sk-..."

# Windows (cmd)
set OPENAI_API_KEY=sk-...
set ANTHROPIC_API_KEY=sk-...
```

### Using .env File

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-...
```

The tests will automatically load these if the file exists.

## Continuous Integration

For CI/CD pipelines, run only non-live tests:

```bash
pytest tests/ -m "not live" --tb=short
```

This ensures:
- Fast test execution
- No API costs
- No API key management in CI
- Reliable, deterministic results

## Troubleshooting

### Import errors

Make sure you've installed the package in development mode:

```bash
uv sync --dev
```
