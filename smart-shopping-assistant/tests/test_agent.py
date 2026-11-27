import sys
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import prepare_data, ShoppingAgent


class FakeToolClient:
    chat_model = "mock/tool-model"

    def __init__(self):
        self.calls = 0

    def chat_with_tools(self, messages, tools, model=None, temperature=0.1,
                        max_tokens=1600, tool_choice="auto"):
        self.calls += 1
        if self.calls == 1:
            return {"model": "mock/tool-model", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "search_products",
                                 "arguments": '{"query":"گوشی الف","top_k":3}'}
                }]
            }}
        return {"model": "mock/tool-model", "message": {
            "role": "assistant", "content": "محصول پیدا شد؛ شناسه آن 10 است."
        }}


class ShoppingAgentTests(unittest.TestCase):
    def setUp(self):
        reviews = pd.DataFrame([
            {"id": 1, "product_id": 10, "rate": 4, "recommendation_status": "recommended",
             "title": "خوب", "body": "گوشی مناسب", "advantages": "[]", "disadvantages": "[]"},
            {"id": 2, "product_id": 11, "rate": 3, "recommendation_status": "not_recommended",
             "title": "معمولی", "body": "کیفیت متوسط", "advantages": "[]", "disadvantages": "[]"},
        ])
        products = pd.DataFrame([
            {"id": 10, "title_fa": "گوشی الف", "Category1": "موبایل", "Brand": "الف", "Price": 100},
            {"id": 11, "title_fa": "گوشی ب", "Category1": "موبایل", "Brand": "ب", "Price": 120},
        ])
        self.df = prepare_data(reviews, products)

    def test_agent_calls_selected_python_tool_and_returns_answer(self):
        client = FakeToolClient()
        agent = ShoppingAgent(self.df, client=client)
        result = agent.ask("یک گوشی الف پیدا کن")
        self.assertIn("شناسه آن 10", result["answer"])
        self.assertEqual(result["tool_calls"][0]["tool"], "search_products")
        self.assertTrue(result["tool_calls"][0]["ok"])
        self.assertEqual(client.calls, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
