"""
Adapter for Anthropic Claude models.
"""

import asyncio
import os
import time
from typing import Optional

import httpx

from adapters.base import BaseAdapter, ModelResponse


class ClaudeAdapter(BaseAdapter):
    model_id = "claude-3-5-sonnet-20241022"

    def __init__(self, model_id: Optional[str] = None):
        self.model_id = model_id or self.__class__.model_id
        self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = "https://api.anthropic.com/v1/messages"

    async def complete(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ModelResponse:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        payload: dict = {
            "model": self.model_id,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        }
        if system:
            payload["system"] = system

        start = time.monotonic()
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(self.base_url, headers=headers, json=payload)
            resp.raise_for_status()
        latency_ms = (time.monotonic() - start) * 1000

        data = resp.json()
        content = data["content"][0]["text"]
        usage = data.get("usage", {})

        return ModelResponse(
            model=self.model_id,
            content=content,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            latency_ms=latency_ms,
            raw=data,
        )
