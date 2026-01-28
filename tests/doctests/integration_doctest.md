Integration Tests for fluent_llm
=================================

Basic imports and initialization
---------------------------------

>>> from fluent_llm import llm
>>> llm is not None
True

Builder immutability
--------------------

>>> builder1 = llm.agent("You are helpful")
>>> builder2 = builder1.request("Hello")
>>> builder1 is not builder2
True

Message building
----------------

>>> from fluent_llm.messages import TextMessage, Role
>>> msg = TextMessage("Test message", Role.USER)
>>> msg.role
<Role.USER: 'user'>
>>> msg.text
'Test message'

MessageList operations
----------------------

>>> from fluent_llm.conversation import MessageList
>>> messages = MessageList()
>>> len(messages)
0

>>> from fluent_llm.messages import AgentMessage
>>> messages.append(AgentMessage("You are helpful"))
>>> len(messages)
1

Conversation creation
---------------------

>>> conversation = llm.request("Hello").prompt_conversation()
>>> conversation is not None
True
>>> hasattr(conversation, 'messages')
True
>>> hasattr(conversation, 'continuation')
True
