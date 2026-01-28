# Testing Guide

## Test Organization

```
tests/
├── unit/              # Unit tests (individual components, mocked)
├── integration/       # Integration tests (component interactions)
├── live/              # Live API tests (real API calls, require keys)
├── doctests/          # Doctest files (integration-level)
└── resources/         # Test assets (images, audio, etc.)
```

## Running Tests

### Quick Start

```bash
# Run all non-live tests (default - just run pytest!)
pytest

# Run all tests including live tests
pytest -m ""

# Run only live tests
pytest -m live

# Run specific category
pytest tests/unit/
pytest tests/integration/
pytest tests/live/ -m live
```

### Doctests

Doctests are automatically discovered and run:

```bash
# Run all tests (includes doctests)
pytest

# Run only doctests
pytest tests/doctests/

# Run integration tests with doctests
pytest tests/integration/ tests/doctests/
```

### Non-Live Tests (Default)

Just run `pytest` - it automatically excludes live tests:

```bash
pytest
```

- ✅ Fast (no network calls)
- ✅ No API keys needed
- ✅ Safe for CI/CD
- ✅ Safe for parallel execution
- ✅ Includes doctests

### Live Tests

Override the default to run live tests:

```bash
# Set API keys first
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-..."

# Run only live tests
pytest -m live

# Run ALL tests (non-live + live)
pytest -m ""
```

- ⚠️ Requires valid API keys
- ⚠️ Makes real API calls (costs money)
- ⚠️ Slower (network latency)

## Running Specific Tests

```bash
# Specific test file
pytest tests/unit/test_builder.py

# Specific test class
pytest tests/unit/test_builder.py::TestBuilderImmutability

# Specific test function
pytest tests/unit/test_builder.py::TestBuilderImmutability::test_agent_returns_new_instance

# Verbose output
pytest tests/ -v

# Parallel execution (requires pytest-xdist)
pytest tests/ -m "not live" -n auto
```

## Test Markers

Tests use pytest markers for filtering:

- `@pytest.mark.live` - Tests that make real API calls
- `@pytest.mark.integration` - Integration tests (optional)
- `@pytest.mark.unit` - Unit tests (optional)

## Configuration

Test configuration in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
testpaths = [
    "tests/unit",
    "tests/integration",
    "tests/live",
    "tests/doctests"
]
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

Create `.env` in project root:

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-...
```

## Continuous Integration

For CI/CD, just run pytest (non-live tests are the default):

```bash
pytest --tb=short
```

This ensures:
- Fast execution
- No API costs
- No API key management
- Deterministic results

## Troubleshooting

### Tests fail with "No API key found"

You're running live tests without API keys. Either:
- Set the required API keys (see above)
- Run only non-live tests: `pytest` (this is the default)

### Tests fail in parallel

Non-live tests support parallel execution. If you see failures:
- Try without parallel: `pytest`
- Check if you accidentally ran live tests in parallel

### Import errors

Install the package in development mode:

```bash
uv sync --dev
```

Or with pip:

```bash
pip install -e .
```
