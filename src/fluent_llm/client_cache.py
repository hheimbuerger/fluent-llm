"""Global client cache to prevent premature GC cleanup in REPL environments.

This module maintains singleton async clients for each provider, preventing
the "Event loop is closed" errors that occur when Python's garbage collector
cleans up httpx clients while the event loop is in an unexpected state.
"""
import atexit
from typing import Any

_clients: dict[str, Any] = {}


def get_client(provider: str, factory: callable) -> Any:
    """Get or create a cached client for the given provider.
    
    Args:
        provider: Provider identifier (e.g., 'openai', 'anthropic')
        factory: Callable that creates a new client instance
        
    Returns:
        Cached or newly created client
    """
    if provider not in _clients:
        _clients[provider] = factory()
    return _clients[provider]


def clear_cache():
    """Clear all cached clients. Useful for testing."""
    _clients.clear()


def _cleanup():
    """Best-effort cleanup of all cached clients on exit."""
    import asyncio
    
    for client in _clients.values():
        if hasattr(client, 'close'):
            try:
                loop = asyncio.get_event_loop()
                if not loop.is_running():
                    loop.run_until_complete(client.close())
            except:
                pass  # Best effort
    
    _clients.clear()


atexit.register(_cleanup)
