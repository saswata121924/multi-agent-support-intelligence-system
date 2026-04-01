"""LLM Gateway — model-agnostic inference router using LiteLLM with retries & fallback."""
from __future__ import annotations
import json, time
from typing import Any, AsyncIterator
import litellm
from loguru import logger
from config.settings import get_settings

litellm.suppress_debug_info = True

class LLMGateway:
    def __init__(self):
        self.settings = get_settings()
        self._configure_keys()
        self.total_tokens_used = 0
        self.total_cost = 0.0
        self.call_count = 0

    def _configure_keys(self):
        if self.settings.gemini_api_key:
            litellm.gemini_key = self.settings.gemini_api_key
            import os
            os.environ["GEMINI_API_KEY"] = self.settings.gemini_api_key

    async def complete(self, messages: list[dict[str, str]], model: str | None = None,
                       temperature: float = 0.3, max_tokens: int = 1024,
                       response_format: dict | None = None, **kwargs) -> dict[str, Any]:
        model = model or self.settings.primary_model
        start = time.perf_counter()
        try:
            response = await litellm.acompletion(
                model=model, messages=messages, temperature=temperature,
                max_tokens=max_tokens, response_format=response_format, **kwargs,
            )
            latency = (time.perf_counter() - start) * 1000
            self.call_count += 1
            usage = response.usage
            if usage:
                self.total_tokens_used += usage.total_tokens
                try:
                    self.total_cost += litellm.completion_cost(completion_response=response)
                except Exception:
                    pass
            content = response.choices[0].message.content or ""
            logger.debug(f"LLM [{model}] {latency:.0f}ms, {usage.total_tokens if usage else '?'} tok")
            return {"content": content, "model": model, "latency_ms": latency,
                    "tokens": usage.total_tokens if usage else 0,
                    "finish_reason": response.choices[0].finish_reason}
        except Exception as e:
            logger.warning(f"Primary {model} failed: {e}. Trying fallback.")
            if model != self.settings.fallback_model:
                return await self.complete(messages=messages, model=self.settings.fallback_model,
                    temperature=temperature, max_tokens=max_tokens,
                    response_format=response_format, **kwargs)
            raise

    async def complete_json(self, messages: list[dict[str, str]], model: str | None = None,
                            temperature: float = 0.1, max_tokens: int = 1024) -> dict[str, Any]:
        result = await self.complete(messages=messages, model=model, temperature=temperature,
                                     max_tokens=max_tokens, response_format={"type": "json_object"})
        try:
            result["parsed"] = json.loads(result["content"])
        except json.JSONDecodeError:
            logger.error(f"JSON parse failed: {result['content'][:200]}")
            result["parsed"] = {}
        return result

    async def stream(self, messages: list[dict[str, str]], model: str | None = None,
                     temperature: float = 0.3, max_tokens: int = 1024) -> AsyncIterator[str]:
        model = model or self.settings.primary_model
        try:
            response = await litellm.acompletion(model=model, messages=messages,
                temperature=temperature, max_tokens=max_tokens, stream=True)
            async for chunk in response:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            logger.error(f"Stream failed: {e}")
            yield f"[Error: {e}]"

    def get_stats(self) -> dict[str, Any]:
        return {"total_calls": self.call_count, "total_tokens": self.total_tokens_used,
                "estimated_cost_usd": round(self.total_cost, 4)}

_gateway: LLMGateway | None = None

def get_llm_gateway() -> LLMGateway:
    global _gateway
    if _gateway is None:
        _gateway = LLMGateway()
    return _gateway
