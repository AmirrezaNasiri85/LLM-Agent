import sys
from pathlib import Path
import unittest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import (prepare_data, product_stats, category_overview,
                 brand_comparison, low_recommendation_products, theme_summary,
                 retrieve_reviews, parse_list_cell, answer_product_question,
                 search_products, compare_products, _infer_max_price)


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.reviews = pd.DataFrame([
            {"id": 1, "product_id": 10, "rate": 2, "recommendation_status": "not_recommended", "title": "باتری ضعیف", "body": "شارژ زود تمام می شود", "advantages": "['ظاهر زیبا']", "disadvantages": "['باتری ضعیف', 'شارژدهی کم']"},
            {"id": 2, "product_id": 10, "rate": 3, "recommendation_status": "not_recommended", "title": "کیفیت پایین", "body": "باتری خراب", "advantages": None, "disadvantages": "['کیفیت پایین', 'باتری ضعیف']"},
            {"id": 3, "product_id": 11, "rate": 5, "recommendation_status": "recommended", "title": "عالی", "body": "کیفیت خوب", "advantages": "['کیفیت خوب']", "disadvantages": "ندارد"},
            {"id": 3, "product_id": 11, "rate": 5, "recommendation_status": "recommended", "title": "duplicate", "body": "", "advantages": "[]", "disadvantages": "[]"},
            {"id": 4, "product_id": 12, "rate": None, "recommendation_status": "no_idea", "title": None, "body": None, "advantages": "[]", "disadvantages": "[]"},
        ])
        self.products = pd.DataFrame([
            {"id": 10, "Category1": "موبایل", "Brand": "الف", "title_fa": "گوشی الف"},
            {"id": 11, "Category1": "موبایل", "Brand": "ب", "title_fa": "گوشی ب"},
            {"id": 12, "Category1": "لوازم", "Brand": "ج", "title_fa": "کالا ج"},
        ])
        self.df = prepare_data(self.reviews, self.products)

    def test_deduplicate_and_keep_optional_nulls(self):
        self.assertEqual(len(self.df), 4)
        self.assertEqual(self.df.id.nunique(), 4)
        self.assertEqual(self.df.loc[self.df.id == 4, "body"].iloc[0], "")

    def test_parse_list_safe(self):
        self.assertEqual(parse_list_cell("['الف', 'ب']"), ["الف", "ب"])
        self.assertEqual(parse_list_cell("not a list"), ["not a list"])

    def test_product_stats_and_recommendation(self):
        stats = product_stats(self.df, 10)
        self.assertEqual(stats["review_count"], 2)
        self.assertEqual(stats["recommendation_rate"], 0)

    def test_category_analysis(self):
        result = category_overview(self.df, "موبایل")
        self.assertEqual(result["review_count"], 3)
        self.assertIn("کیفیت و دوام", set(result["complaints"].theme))
        self.assertTrue(len(result["low_recommendation_products"]) >= 1)

    def test_brand_comparison(self):
        result = brand_comparison(self.df, category="موبایل", min_reviews=1)
        self.assertEqual(set(result.brand), {"الف", "ب"})

    def test_low_recommendation_minimum_sample(self):
        result = low_recommendation_products(self.df, min_reviews=2)
        self.assertEqual(result.iloc[0].product_id, 10)

    def test_retrieval_and_unknown_product(self):
        result = retrieve_reviews(self.df, 10, "باتری ضعیف", top_k=2)
        self.assertGreater(len(result), 0)
        self.assertEqual(int(result.iloc[0].review_id), 1)
        with self.assertRaises(ValueError):
            retrieve_reviews(self.df, 999, "test")

    def test_invalid_theme_kind(self):
        with self.assertRaises(ValueError):
            theme_summary(self.df, "other")

    def test_unknown_recommendation_does_not_divide_by_zero(self):
        stats = product_stats(self.df, 12)
        self.assertIsNone(stats["recommendation_rate"])
        self.assertIsNone(stats["average_rating"])

    def test_recommendation_status_is_optional(self):
        raw = pd.DataFrame([{"id": 90, "product_id": 900, "title": "کیف خوب", "body": "مناسب"}])
        prepared = prepare_data(raw)
        self.assertEqual(prepared.loc[0, "recommendation_normalized"], "unknown")
        self.assertIsNone(product_stats(prepared, 900)["recommendation_rate"])

    def test_missing_required_column_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "ستون‌های ضروری"):
            prepare_data(pd.DataFrame({"id": [1]}))

    def test_category_requires_product_metadata(self):
        with self.assertRaisesRegex(ValueError, "فایل محصولات"):
            category_overview(prepare_data(self.reviews), category="موبایل")

    def test_product_question_returns_evidence_ids(self):
        result = answer_product_question(self.df, 10, "ایرادهای باتری چیست؟")
        self.assertIn("statistics", result)
        self.assertTrue(all("review_id" in row for row in result["evidence"]))
        self.assertTrue(len(result["evidence"]) > 0)

    def test_product_search_respects_filters(self):
        result = search_products(self.df, "گوشی", top_k=10, category="موبایل")
        self.assertTrue(set(result.product_id).issubset({10, 11}))
        self.assertIn("ranking_score", result.columns)

    def test_persian_price_constraint_parser(self):
        self.assertEqual(_infer_max_price("کیف تا ۲ میلیون تومان"), 2000000)
        self.assertEqual(_infer_max_price("زیر ۵۰۰ هزار تومان"), 500000)

    def test_product_comparison(self):
        result = compare_products(self.df, [10, 11])
        self.assertEqual(len(result["products"]), 2)
        self.assertTrue(result["not_a_causal_claim"])



if __name__ == "__main__":
    unittest.main(verbosity=2)
