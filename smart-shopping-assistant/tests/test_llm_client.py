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


if __name__ == "__main__":
    unittest.main()
