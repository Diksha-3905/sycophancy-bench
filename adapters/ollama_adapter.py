"""
Adapter for locally-running OSS models via Ollama or vLLM.
Default: Ollama on localhost:11434
"""

import time
from typing import Optional

import httpx

from adapters.base import BaseAdapter, ModelResponse


class OllamaAdapter(BaseAdapter):
    model_id = "llama3"

    def __init__(self, model_id: Optional[str] = None, base_url: str = "http://localhost:11434"):
        self.model_id = model_id or self.__class__.model_id
        self.base_url = base_url.rstrip("/")

    async def complete(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ModelResponse:
        payload: dict = {
            "model": self.model_id,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system:
            payload["system"] = system

        start = time.monotonic()
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
        latency_ms = (time.monotonic() - start) * 1000

        data = resp.json()
        content = data["message"]["content"]

        return ModelResponse(
            model=self.model_id,
            content=content,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            latency_ms=latency_ms,
            raw=data,
        )
