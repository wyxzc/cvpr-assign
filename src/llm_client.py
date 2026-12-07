"""Unified OpenAI-compatible LLM client supporting DeepSeek API, vLLM, and OpenAI-compatible endpoints.

Priority for API key resolution:
  1. Explicit `api_key` argument
  2. Environment variable (e.g. DEEPSEEK_API_KEY / OPENAI_API_KEY / LLM_API_KEY)
  3. Local `private.py` module (ignored by git)
  4. Placeholder `"EMPTY"` for local vLLM servers (localhost / 127.0.0.1)
"""

from __future__ import annotations

import importlib
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

PROVIDER_PRESETS: Dict[str, Dict[str, str]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "env_var": "DEEPSEEK_API_KEY",
        "private_attr": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-chat",
    },
    "vllm": {
        "base_url": "http://localhost:8000/v1",
        "env_var": "VLLM_API_KEY",
        "private_attr": "VLLM_API_KEY",
        "default_model": "Qwen/Qwen2.5-7B-Instruct",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "env_var": "OPENAI_API_KEY",
        "private_attr": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
    },
    "dashscope": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "env_var": "DASHSCOPE_API_KEY",
        "private_attr": "DASHSCOPE_API_KEY",
        "default_model": "qwen2.5-7b-instruct",
    },
}


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


def _load_private_attr(attr_name: str) -> Optional[str]:
    """Load an attribute from project-root `private.py` if present."""
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    try:
        private_mod = importlib.import_module("private")
        val = getattr(private_mod, attr_name, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    except ImportError:
        return None
    return None


def estimate_tokens(text: str) -> int:
    """Fallback token estimator using tiktoken if available, else word heuristic."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, int(len(text.split()) * 1.35))


class OpenAICompatClient:
    """Thin, transparent wrapper over the OpenAI Python SDK for reproducible experiments."""

    def __init__(
        self,
        provider: str = "deepseek",
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        preset = PROVIDER_PRESETS.get(provider, {})
        self.provider = provider
        self.model = model or preset.get("default_model") or "deepseek-chat"
        self.base_url = base_url or os.environ.get("LLM_BASE_URL") or preset.get("base_url")
        self.max_retries = max_retries

        resolved_key = api_key
        if not resolved_key and preset.get("env_var"):
            resolved_key = os.environ.get(preset["env_var"])
        if not resolved_key:
            resolved_key = os.environ.get("LLM_API_KEY")
        if not resolved_key and preset.get("private_attr"):
            resolved_key = _load_private_attr(preset["private_attr"])
        if not resolved_key and (
            provider == "vllm"
            or (self.base_url and ("localhost" in self.base_url or "127.0.0.1" in self.base_url))
        ):
            resolved_key = "EMPTY"

        if not resolved_key:
            raise RuntimeError(
                f"API key not found for provider='{provider}'. "
                f"Set env var {preset.get('env_var', 'LLM_API_KEY')} or define it in private.py."
            )

        from openai import OpenAI

        self._client = OpenAI(
            api_key=resolved_key,
            base_url=self.base_url,
            timeout=timeout,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: Optional[Dict[str, Any]] = None,
        disable_thinking: bool = False,
    ) -> LLMResponse:
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if response_format is not None:
                    kwargs["response_format"] = response_format
                if disable_thinking:
                    if self.provider == "deepseek":
                        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                    else:
                        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

                resp = self._client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                content = (resp.choices[0].message.content or "").strip()
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                    total_tokens = int(
                        getattr(usage, "total_tokens", prompt_tokens + completion_tokens)
                        or (prompt_tokens + completion_tokens)
                    )
                else:
                    prompt_text = "\n".join(m.get("content", "") for m in messages)
                    prompt_tokens = estimate_tokens(prompt_text)
                    completion_tokens = estimate_tokens(content)
                    total_tokens = prompt_tokens + completion_tokens

                return LLMResponse(
                    content=content,
                    model=getattr(resp, "model", None) or self.model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    latency_ms=round(latency_ms, 2),
                )
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 * attempt, 6.0))
                else:
                    raise RuntimeError(
                        f"LLM request failed after {self.max_retries} attempts "
                        f"(provider={self.provider}, model={self.model}): {last_err}"
                    ) from last_err
        raise RuntimeError(f"Unexpected LLM failure: {last_err}")
