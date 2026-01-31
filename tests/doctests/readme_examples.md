Integration Tests for fluent_llm
=================================

This file contains doctests that mirror the examples from the README, ensuring that the core functionality works as documented.

These are live tests that make real API calls. Run with: `uv run pytest tests/doctests/integration_doctest.md -m live`


Basic Prompt Usage
------------------

### Simple text prompt

The most basic usage - send a request and get a text response.

```
>>> response = llm.request("What is 2 + 2?").prompt()
>>> "4" in response
True

```

### Agent with context

Using an agent description to set the system behavior, combined with context.

```
>>> response = llm \
...     .agent("You are a helpful math tutor.") \
...     .context("The student is learning basic arithmetic.") \
...     .request("Explain what addition means in one sentence.") \
...     .prompt()
>>> "add" in response.lower() or "combine" in response.lower() or "sum" in response.lower() or "together" in response.lower()
True

```


Provider and Model Selection
----------------------------

### Using a specific provider

You can specify which provider to use for the request.

```
>>> response = llm \
...     .provider(Providers.ANTHROPIC) \
...     .request("Say 'hello' and nothing else.") \
...     .prompt()
>>> "hello" in response.lower()
True

```

### Using a specific model

You can also specify an exact model to use.

```
>>> response = llm \
...     .model(Models.SONNET_4) \
...     .request("What color is the sky on a clear day? Answer in one word.") \
...     .prompt()
>>> "blue" in response.lower()
True

```

### Combining provider and model

Provider and model can be combined for precise control.

```
>>> response = llm \
...     .provider(Providers.OPENAI) \
...     .model(Models.GPT_4O_MINI) \
...     .request("What is the capital of France? Answer in one word.") \
...     .prompt()
>>> "paris" in response.lower()
True

```


Assistant Message Injection
---------------------------

### Few-shot learning with assistant messages

The `.assistant()` method injects assistant messages for few-shot examples.

```
>>> response = llm \
...     .agent("You are a translator. Respond only with the translation.") \
...     .request("Translate 'hello' to Spanish") \
...     .assistant("Hola") \
...     .request("Translate 'goodbye' to Spanish") \
...     .prompt()
>>> "adiós" in response.lower() or "adios" in response.lower()
True

```


Multi-turn Conversations
------------------------

### Starting a conversation

Use `.begin_conversation()` to start an interactive conversation.

```
>>> import asyncio
>>> async def test_conversation():
...     conversation = llm \
...         .agent("You are a helpful assistant who gives brief answers.") \
...         .request("What is Python? Answer in one sentence.") \
...         .begin_conversation()
...     responses = []
...     async for message in conversation:
...         responses.append(message.text)
...     return responses
>>> result = asyncio.run(test_conversation())
>>> len(result) > 0
True
>>> "python" in result[0].lower() or "programming" in result[0].lower() or "language" in result[0].lower()
True

```

### Conversation continuation

After a conversation, use `.continuation` to follow up with more questions.

```
>>> import asyncio
>>> async def test_continuation():
...     # Start with a math question
...     conversation = llm \
...         .agent("You are a math tutor. Give brief answers.") \
...         .request("What is 5 + 5?") \
...         .begin_conversation()
...     first_response = None
...     async for message in conversation:
...         first_response = message.text
...     # Continue with a follow-up
...     follow_up = conversation.continuation \
...         .request("What is that result multiplied by 2?") \
...         .begin_conversation()
...     second_response = None
...     async for message in follow_up:
...         second_response = message.text
...     return first_response, second_response
>>> first, second = asyncio.run(test_continuation())
>>> "10" in first
True
>>> "20" in second
True

```


Structured Output
-----------------

### Getting structured responses with Pydantic models

Use `.prompt_for_type()` to get responses as Pydantic model instances.

```
>>> from pydantic import BaseModel
>>> class CityInfo(BaseModel):
...     name: str
...     country: str
...     is_capital: bool
>>> response = llm \
...     .request("Tell me about Paris, France.") \
...     .prompt_for_type(CityInfo)
>>> response.name.lower()
'paris'
>>> response.country.lower()
'france'
>>> response.is_capital
True

```

### Structured output with context

Combining context with structured output for more complex scenarios.

```
>>> from pydantic import BaseModel
>>> class MathResult(BaseModel):
...     expression: str
...     result: int
...     is_even: bool
>>> response = llm \
...     .agent("You are a math assistant.") \
...     .context("Evaluate the following expression and determine if the result is even.") \
...     .request("7 + 3") \
...     .prompt_for_type(MathResult)
>>> response.result
10
>>> response.is_even
True

```


Tool Calling
------------

### Basic tool usage

Register functions as tools that the LLM can call.

```
>>> def get_weather(city: str) -> str:
...     """Get the current weather for a city."""
...     return f"The weather in {city} is sunny and 72°F"
>>> response = llm \
...     .tool(get_weather) \
...     .request("What's the weather like in Seattle?") \
...     .prompt()
>>> "seattle" in response.lower()
True
>>> "sunny" in response.lower() or "72" in response
True

```

### Multiple tools

You can register multiple tools at once.

```
>>> def add_numbers(a: int, b: int) -> int:
...     """Add two numbers together."""
...     return a + b
>>> def multiply_numbers(a: int, b: int) -> int:
...     """Multiply two numbers together."""
...     return a * b
>>> response = llm \
...     .tools(add_numbers, multiply_numbers) \
...     .request("What is 5 plus 3, and what is 4 times 6?") \
...     .prompt()
>>> "8" in response
True
>>> "24" in response
True

```


Usage Tracking
--------------

### Accessing usage information

After a prompt, you can access usage statistics.

```
>>> response = llm.request("Say 'test'").prompt()
>>> llm.usage is not None
True
>>> llm.usage.cost.total_call_cost_usd >= 0
True

```

### Cost breakdown

Usage tracking includes cost estimates with detailed breakdown.

```
>>> response = llm.request("Hello").prompt()
>>> llm.usage.cost is not None
True
>>> "input_tokens" in llm.usage.cost.breakdown
True
>>> llm.usage.cost.breakdown["input_tokens"].count > 0
True

```


Async Usage
-----------

### Async prompt

The same API works seamlessly in async contexts with `await`.

```
>>> import asyncio
>>> async def async_prompt():
...     response = await llm \
...         .request("What is 3 + 3? Just give the number.") \
...         .prompt()
...     return response
>>> result = asyncio.run(async_prompt())
>>> "6" in result
True

```


Image Input (Multimodal)
------------------------

### Analyzing an image

Pass images to the LLM for analysis.

```
>>> response = llm \
...     .agent("You are an image analyst. Be brief.") \
...     .image("tests/resources/painting.png") \
...     .request("What type of image is this? Answer in a few words.") \
...     .prompt()
>>> len(response) > 0
True

```

### Image with context

Combine images with textual context for richer analysis.

```
>>> response = llm \
...     .agent("You are an art critic.") \
...     .context("Evaluate this artwork briefly.") \
...     .image("tests/resources/painting.png") \
...     .request("Is this a photograph or a painting/drawing?") \
...     .prompt()
>>> "paint" in response.lower() or "draw" in response.lower() or "art" in response.lower() or "image" in response.lower()
True

```


Verbose Mode for Debugging
--------------------------

### Using verbose mode

The `.call()` method supports `verbose=True` for debugging. It prints a conversation trace to stderr.

```
>>> import asyncio
>>> async def test_verbose():
...     response = await llm \
...         .request("Say 'debug test'") \
...         .call(verbose=True)
...     return response
>>> result = asyncio.run(test_verbose())
>>> "debug" in result.lower() or "test" in result.lower()
True

```

