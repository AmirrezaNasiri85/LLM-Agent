import json

from src.query_understanding import understand_query


class FakeLLMWrapper:
    def __init__(self):
        self.called = False

    def chat(self, messages, model=None, temperature=0, max_tokens=1200, response_format=None):
        self.called = True
        assert response_format == {"type": "json_object"}
        return {
            "content": json.dumps({
                "intent": "product_search",
                "product_type": "گوشی موبایل",
                "product_synonyms": ["موبایل"],
                "brand": "سامسونگ",
            }, ensure_ascii=False)
        }


def test_understand_query_supports_project_llm_client_wrapper():
    client = FakeLLMWrapper()
    result = understand_query("گوشی سامسونگ", client)
    assert client.called
    assert result["product_type"] == "گوشی موبایل"
    assert result["brand"] == "سامسونگ"
    assert result["original_query"] == "گوشی سامسونگ"
