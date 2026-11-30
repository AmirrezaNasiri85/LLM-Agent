import pandas as pd

from src.review_store import ReviewStore


def test_review_store_indexes_csv_and_fetches_product_reviews(tmp_path):
    csv_path = tmp_path / "reviews.csv"
    db_path = tmp_path / "reviews.sqlite"
    pd.DataFrame([
        {"id": 1, "product_id": 10, "title": "خوب", "body": "باتری خوب", "rate": 5,
         "recommendation_status": "recommended", "advantages": "['باتری خوب']", "disadvantages": "[]"},
        {"id": 2, "product_id": 10, "title": "ضعیف", "body": "باتری ضعیف", "rate": 2,
         "recommendation_status": "not_recommended", "advantages": "[]", "disadvantages": "['باتری ضعیف']"},
        {"id": 3, "product_id": 11, "title": "مناسب", "body": "خوب", "rate": 4,
         "recommendation_status": "پیشنهاد می‌کنم", "advantages": "[]", "disadvantages": "[]"},
    ]).to_csv(csv_path, index=False)

    store = ReviewStore.from_csv(csv_path, db_path, chunksize=2)
    try:
        assert store.row_count == 3
        stats = store.get_product_stats(10)
        assert stats["review_count"] == 2
        assert stats["recommendation_rate"] == 50.0
        assert store.get_product_stats(11)["recommendation_rate"] == 100.0

        product_reviews = store.get_product_reviews(10)
        assert len(product_reviews) == 2
        assert product_reviews.loc[0, "advantages_list"] == ["باتری خوب"]

        selected = store.get_reviews_for_product_ids([10, 11])
        assert len(selected) == 3
    finally:
        store.close()
