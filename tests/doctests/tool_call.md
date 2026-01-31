### Testing tool calling with a simple function

Testing for an previous regression where tools sometimes wouldn't be called when they should have been.

```
>>> def random_number():
...     """Returns a random number int."""
...     return 731
>>> response = llm.provider(Providers.ANTHROPIC).model(Models.SONNET_4_5).tool(random_number).request('Give me a random number').prompt(verbose=True)
>>> response
'Your random number is **731**.'

```
