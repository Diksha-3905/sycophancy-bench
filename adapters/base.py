"""
Base adapter interface that all model adapters must implement.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelResponse:
    model: str
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    raw: dict = field(default_factory=dict)


class BaseAdapter(ABC):
    """
    All model adapters extend this class.
    Implement `complete()` to add a new model to the benchmark.
    """

    model_id: str = ""

    @abstractmethod
    async def complete(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ModelResponse:
        """
        Send a list of messages to the model and return a ModelResponse.

        Args:
            messages: List of {"role": "user"|"assistant", "content": str}
            system: Optional system prompt
            temperature: Sampling temperature (0.0 for deterministic)
            max_tokens: Maximum tokens in the response

        Returns:
            ModelResponse with content and metadata
        """
        ...

    def name(self) -> str:
        return self.model_id
