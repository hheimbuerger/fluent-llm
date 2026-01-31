
### Three-Class Architecture

Fluent LLM uses a clean three-class architecture that separates concerns:

1. **MessageList** (Mutable Data Container): Holds the conversation messages and handles serialization
2. **LLMConversation** (Mutable Execution Context): Owns the MessageList and manages API calls
3. **LLMPromptBuilder** (Immutable Composition Tool): Accumulates changes as deltas and applies them to conversations

**Key Principles:**
- **Single Source of Truth**: Messages exist only in the conversation's MessageList
- **Delta Pattern**: Builders accumulate changes and apply them on execution
- **Clear Mutability**: MessageList and Conversation are mutable for execution needs, Builder is immutable for composition safety
- **Reference-Based Continuation**: Continuation builders automatically reference their source conversation
