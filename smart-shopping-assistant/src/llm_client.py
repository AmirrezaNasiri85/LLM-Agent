"""OpenAI-compatible chat and embedding client for the configured provider.

Credentials are read from environment variables; never hard-code API keys.
"""
from __future__ import annotations
import os
from types import SimpleNamespace
from typing import Iterable

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class LLMConfigurationError(RuntimeError):
    pass


class _HTTPXOpenAICompat:
    """Small OpenAI-compatible REST adapter used when the OpenAI SDK is absent."""

    def __init__(self, api_key: str, base_url: str, timeout: float):
        try:
            import httpx
        except ImportError as exc:
            raise LLMConfigurationError(
                "برای اتصال API، یکی از کتابخانه‌های openai یا httpx باید نصب باشد."
            ) from exc
        self._httpx = httpx
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat_create))
        self.embeddings = SimpleNamespace(create=self._embedding_create)

    def _post(self, endpoint: str, payload: dict):
        try:
            response = self._httpx.post(
                f"{self._base_url}/{endpoint}",
                headers=self._headers,
                json=payload,
                timeout=self._timeout,
            )
            response.raise_for_status()
            return response.json()
        except self._httpx.TimeoutException as exc:
            raise TimeoutError(
                f"درخواست به API پس از {self._timeout} ثانیه timeout شد."
            ) from exc
        except self._httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            # Do not include request headers or credentials in error messages.
            detail = exc.response.text[:1200]
            raise RuntimeError(f"API HTTP {status}: {detail}") from exc
        except self._httpx.RequestError as exc:
            raise ConnectionError(
                f"اتصال به سرویس‌دهنده API برقرار نشد ({type(exc).__name__}). "
                "آدرس پایه، دسترسی شبکه و وضعیت Provider را بررسی کنید."
            ) from exc

    def _chat_create(self, **payload):
        data = self._post("chat/completions", payload)
        choices = [
            SimpleNamespace(message=choice.get("message", {}), finish_reason=choice.get("finish_reason"))
            for choice in data.get("choices", [])
        ]
        return SimpleNamespace(
            choices=choices,
            model=data.get("model", payload.get("model")),
            usage=data.get("usage"),
        )

    def _embedding_create(self, **payload):
        data = self._post("embeddings", payload)
        items = [
            SimpleNamespace(index=item.get("index", i), embedding=item.get("embedding", []))
            for i, item in enumerate(data.get("data", []))
        ]
        return SimpleNamespace(data=items, model=data.get("model", payload.get("model")))


class LLMClient:
    def __init__(self, api_key=None, base_url=None, chat_model=None,
                 embedding_model=None, timeout=45):
        self.api_key = api_key if api_key is not None else (os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"))
        self.base_url = (base_url if base_url is not None else (os.getenv("LLM_BASE_URL") or "https://193.93.169.12/v1")).rstrip("/")
        # مدل پیش‌فرض سریع‌تر؛ در .env قابل تغییر است
        self.chat_model = chat_model if chat_model is not None else os.getenv("LLM_CHAT_MODEL", "openai/gpt-4o-mini")
        self.embedding_model = embedding_model if embedding_model is not None else os.getenv(
            "LLM_EMBEDDING_MODEL", "openai/text-embedding-3-small"
        )
        self.timeout = timeout
        self._client = None

    @property
    def configured(self):
        return bool(self.api_key)

    def _get_client(self):
        if not self.api_key:
            raise LLMConfigurationError(
                "کلید API تنظیم نشده است. مقدار LLM_API_KEY را در فایل .env قرار دهید."
            )
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                self._client = _HTTPXOpenAICompat(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=self.timeout,
                )
            else:
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=self.timeout,
                    max_retries=1,
                )
        return self._client

    def chat(self, messages, model=None, temperature=0.2, max_tokens=1200, response_format=None):
        selected_model = model or self.chat_model
        request = {"model": selected_model, "messages": messages}
        # GPT-5 chat-completions endpoints may require max_completion_tokens and
        # may reject a non-default temperature. Other listed models use max_tokens.
        if "gpt-5" in selected_model.lower():
            request["max_completion_tokens"] = max_tokens
        else:
            request["temperature"] = temperature
            request["max_tokens"] = max_tokens
        if response_format is not None:
            request["response_format"] = response_format
        response = self._get_client().chat.completions.create(**request)
        message = response.choices[0].message
        content = message.get("content") if isinstance(message, dict) else message.content
        return {
            "content": content or "",
            "model": getattr(response, "model", selected_model),
            "usage": getattr(response, "usage", None),
        }

    def chat_with_tools(self, messages, tools, model=None, temperature=0.1,
                        max_tokens=1600, tool_choice="auto"):
        """Call an OpenAI-compatible chat-completions endpoint with function tools.

        Returns the assistant message object so callers can inspect tool_calls.
        """
        selected_model = model or self.chat_model
        request = {
            "model": selected_model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
        }
        if "gpt-5" in selected_model.lower():
            request["max_completion_tokens"] = max_tokens
        else:
            request["temperature"] = temperature
            request["max_tokens"] = max_tokens
        response = self._get_client().chat.completions.create(**request)
        return {
            "message": response.choices[0].message,
            "model": getattr(response, "model", selected_model),
            "usage": getattr(response, "usage", None),
        }

    def embed(self, texts: Iterable[str], model=None, batch_size=64):
        """Return a float32 matrix; batches requests to control payload size."""
        import numpy as np
        texts = [str(t or "") for t in texts]
        if not texts:
            return np.empty((0, 0), dtype="float32")
        client = self._get_client()
        chunks = []
        selected_model = model or self.embedding_model
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            response = client.embeddings.create(model=selected_model, input=batch)
            ordered = sorted(response.data, key=lambda item: item.index)
            chunks.extend(item.embedding for item in ordered)
        return np.asarray(chunks, dtype="float32")


def get_llm_client(required=False):
    client = LLMClient()
    if required and not client.configured:
        raise LLMConfigurationError(
            "LLM_API_KEY در محیط تنظیم نشده است. فایل .env.example را به .env کپی و کلید تازه را وارد کنید."
        )
    return client


def test_connection(client=None):
    """Send a minimal chat request to verify key, endpoint and model access."""
    client = client or get_llm_client(required=True)
    return client.chat(
        [{"role": "user", "content": "Reply with exactly: API connection successful."}],
        temperature=0, max_tokens=30,
    )
