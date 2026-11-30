import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import (
    prepare_data, answer_product_question_llm, compare_products_llm,
    answer_category_question_llm, search_products_with_llm, build_embedding_index,
    retrieve_reviews_with_embedding_index, semantic_top_k,
)


class FakeClient:
    configured = True
    chat_model = "mock/chat"
    embedding_model = "mock/embed"

    def chat(self, messages, model=None, temperature=0.2, max_tokens=1000):
        return {"content": "پاسخ آزمایشی مبتنی بر شواهد [Review ID: 1]", "model": model or "mock/chat"}

    def embed(self, texts, model=None, batch_size=64):
        if not texts:
            return np.empty((0, 0), dtype="float32")
        return np.asarray([[len(str(t)), sum(map(ord, str(t))) % 17 + 1] for t in texts], dtype="float32")


class LLMFeatureTests(unittest.TestCase):
    def setUp(self):
        reviews = pd.DataFrame([
            {"id": 1, "product_id": 10, "rate": 2, "recommendation_status": "not_recommended", "title": "باتری ضعیف", "body": "شارژ زود تمام می‌شود", "advantages": "[]", "disadvantages": "['باتری ضعیف']"},
            {"id": 2, "product_id": 10, "rate": 3, "recommendation_status": "not_recommended", "title": "کیفیت پایین", "body": "کیفیت بدنه مناسب نیست", "advantages": "[]", "disadvantages": "['کیفیت پایین']"},
            {"id": 3, "product_id": 11, "rate": 5, "recommendation_status": "recommended", "title": "عالی", "body": "کیفیت خوب", "advantages": "['کیفیت خوب']", "disadvantages": "[]"},
        ])
        products = pd.DataFrame([
            {"id": 10, "Category1": "موبایل", "Brand": "الف", "title_fa": "گوشی الف", "Price": 100},
            {"id": 11, "Category1": "موبایل", "Brand": "ب", "title_fa": "گوشی ب", "Price": 120},
        ])
        self.df = prepare_data(reviews, products)
        self.client = FakeClient()


    def test_llm_product_search_parses_filters_and_ranks_catalog(self):
        class SearchClient(FakeClient):
            def chat(self, messages, model=None, temperature=0.2, max_tokens=1000):
                return {"content": '{"keywords":"گوشی الف","category":"موبایل","brand":"الف","max_price":110,"min_rating":null,"min_recommendation_rate":null}', "model":"mock/chat"}
        result = search_products_with_llm(self.df, "یک گوشی از برند الف زیر ۱۱۰", client=SearchClient())
        self.assertEqual(result["parsed_request"]["brand"], "الف")
        self.assertEqual(result["products"].iloc[0]["product_id"], 10)

    def test_product_llm_answer_preserves_evidence_ids(self):
        result = answer_product_question_llm(self.df, 10, "ایرادهای این محصول چیست؟", client=self.client)
        self.assertEqual(result["model"], "mock/chat")
        self.assertTrue(result["evidence"])
        self.assertTrue(set(r["id"] for r in result["evidence"]).issubset({1, 2}))
        self.assertEqual(result["invalid_citations_removed"], [])


    def test_product_answer_can_rerank_with_provider_embeddings(self):
        result = answer_product_question_llm(
            self.df, 10, "باتری ضعیف", client=self.client,
            use_embeddings=True, embedding_candidate_limit=10
        )
        self.assertTrue(result["evidence"])
        self.assertIn("embedding_similarity", result["evidence"][0] if isinstance(result["evidence"], list) and result["evidence"] else {})

    def test_product_llm_rejects_unsupported_citation(self):
        class BadCitationClient(FakeClient):
            def chat(self, *args, **kwargs):
                return {"content": "ادعا [Review ID: 999]", "model": "mock/chat"}
        result = answer_product_question_llm(self.df, 10, "ایرادهای این محصول چیست؟", client=BadCitationClient())
        self.assertEqual(result["invalid_citations_removed"], [999])
        self.assertNotIn("Review ID: 999", result["answer"])

    def test_compare_llm_answer(self):
        result = compare_products_llm(self.df, [10, 11], client=self.client)
        self.assertEqual(len(result["products"]), 2)
        self.assertIn("پاسخ آزمایشی", result["answer"])

    def test_category_llm_answer(self):
        result = answer_category_question_llm(self.df, "موبایل", min_reviews=1, client=self.client)
        self.assertEqual(result["category"], "موبایل")
        self.assertTrue(result["evidence_review_ids"])

    def test_embedding_index_and_retrieval(self):
        matrix = build_embedding_index(self.df.search_text.tolist(), client=self.client)
        self.assertEqual(matrix.shape[0], len(self.df))
        index = {"matrix": matrix, "row_count": len(self.df), "review_ids": self.df.id.tolist(), "product_ids": self.df.product_id.tolist()}
        result = retrieve_reviews_with_embedding_index(self.df, 10, "باتری", index, top_k=2, client=self.client)
        self.assertTrue(set(result.review_id).issubset({1, 2}))

    def test_semantic_top_k(self):
        result = semantic_top_k("query", ["similar", "other"], top_k=1, client=self.client)
        self.assertEqual(len(result), 1)
        self.assertIn("score", result[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
