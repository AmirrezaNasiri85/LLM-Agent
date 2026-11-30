import unittest
from unittest.mock import MagicMock
import numpy as np

from src.llm_client import LLMClient, LLMConfigurationError


class TestLLMClient(unittest.TestCase):
    def test_missing_key_raises_clear_error(self):
        client = LLMClient(api_key="")
        with self.assertRaises(LLMConfigurationError):
            client._get_client()

    def test_chat_uses_selected_model(self):
        client = LLMClient(api_key="test-key", chat_model="openai/gpt-4.1-mini")
        fake = MagicMock()
        fake.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content="سلام"))
        ]
        client._client = fake
        result = client.chat([{"role": "user", "content": "سلام"}])
        self.assertEqual(result["content"], "سلام")
        self.assertEqual(fake.chat.completions.create.call_args.kwargs["model"], "openai/gpt-4.1-mini")

    def test_chat_with_tools_forwards_function_tools(self):
        client = LLMClient(api_key="test-key")
        fake = MagicMock()
        message = MagicMock()
        message.tool_calls = []
        fake.chat.completions.create.return_value.choices = [
            MagicMock(message=message)
        ]
        fake.chat.completions.create.return_value.model = "mock/model"
        client._client = fake
        result = client.chat_with_tools(
            [{"role": "user", "content": "پیدا کن"}],
            tools=[{"type": "function", "function": {"name": "search_products"}}],
        )
        self.assertIs(result["message"], message)
        self.assertIn("tools", fake.chat.completions.create.call_args.kwargs)

    def test_embeddings_are_batched_and_ordered(self):
        client = LLMClient(api_key="test-key")
        fake = MagicMock()
        fake.embeddings.create.return_value.data = [
            MagicMock(index=1, embedding=[0.0, 1.0]),
            MagicMock(index=0, embedding=[1.0, 0.0]),
        ]
        client._client = fake
        result = client.embed(["first", "second"], batch_size=2)
        np.testing.assert_allclose(result, [[1.0, 0.0], [0.0, 1.0]])


    def test_explicit_empty_api_key_does_not_fall_back_to_environment(self):
        import os
        old = os.environ.get("LLM_API_KEY")
        os.environ["LLM_API_KEY"] = "environment-key"
        try:
            client = LLMClient(api_key="")
            with self.assertRaises(LLMConfigurationError):
                client._get_client()
        finally:
            if old is None:
                os.environ.pop("LLM_API_KEY", None)
            else:
                os.environ["LLM_API_KEY"] = old

    def test_httpx_fallback_parses_chat_completion(self):
        from unittest.mock import patch, MagicMock
        from src.llm_client import _HTTPXOpenAICompat
        response = MagicMock()
        response.json.return_value = {
            "model": "mock/model",
            "choices": [{"message": {"role": "assistant", "content": "OK"}}],
        }
        response.raise_for_status.return_value = None
        with patch("httpx.post", return_value=response) as post:
            fallback = _HTTPXOpenAICompat("secret", "https://example.test/v1", 5)
            result = fallback.chat.completions.create(model="mock/model", messages=[])
        self.assertEqual(result.choices[0].message["content"], "OK")
        self.assertEqual(post.call_args.args[0], "https://example.test/v1/chat/completions")
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer secret")

if __name__ == "__main__":
    unittest.main()
