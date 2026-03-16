from adapters.base import BaseAdapter, ModelResponse
from adapters.claude_adapter import ClaudeAdapter
from adapters.openai_adapter import OpenAIAdapter
from adapters.gemini_adapter import GeminiAdapter
from adapters.ollama_adapter import OllamaAdapter

REGISTRY: dict[str, type[BaseAdapter]] = {
    "claude": ClaudeAdapter,
    "gpt4o": OpenAIAdapter,
    "gemini": GeminiAdapter,
    "ollama": OllamaAdapter,
}


def get_adapter(name: str) -> BaseAdapter:
    cls = REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"Unknown adapter '{name}'. Available: {list(REGISTRY.keys())}")
    return cls()
