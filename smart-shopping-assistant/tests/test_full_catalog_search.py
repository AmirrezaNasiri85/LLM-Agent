import pandas as pd

from src.query_understanding import _product_catalog, semantic_product_search


def test_catalog_includes_products_without_reviews():
    reviews = pd.DataFrame({"id": [1, 2], "product_id": [10, 10], "rate": [5, 4]})
    products = pd.DataFrame([
        {"id": 10, "title_fa": "گوشی سامسونگ Galaxy S25", "Category1": "موبایل", "Category2": "گوشی هوشمند", "Brand": "سامسونگ", "Price": 50_000_000},
        {"id": 11, "title_fa": "گوشی سامسونگ Galaxy A56", "Category1": "موبایل", "Category2": "گوشی هوشمند", "Brand": "سامسونگ", "Price": 30_000_000},
    ])

    catalog = _product_catalog(reviews, products=products)

    assert len(catalog) == 2
    assert catalog.loc[catalog.product_id == 11, "review_count"].iloc[0] == 0


def test_search_uses_full_catalog_and_keeps_product_family_filter():
    reviews = pd.DataFrame({"id": [1], "product_id": [10], "rate": [5]})
    products = pd.DataFrame([
        {"id": 10, "title_fa": "گوشی سامسونگ Galaxy S25", "Category1": "موبایل", "Brand": "سامسونگ", "Price": 50_000_000},
        {"id": 11, "title_fa": "گوشی سامسونگ Galaxy A56", "Category1": "موبایل", "Brand": "سامسونگ", "Price": 30_000_000},
        {"id": 12, "title_fa": "قاب گوشی سامسونگ", "Category1": "لوازم جانبی موبایل", "Brand": "متفرقه", "Price": 500_000},
    ])
    catalog = _product_catalog(reviews, products=products)
    intent = {
        "product_type": "گوشی موبایل",
        "product_synonyms": ["موبایل", "تلفن همراه"],
        "brand": "سامسونگ",
        "budget_min": None,
        "budget_max": 100_000_000,
        "price_unit": "toman",
    }

    result = semantic_product_search(reviews, intent, top_k=10, catalog=catalog)

    assert set(result.product_id) == {10, 11}
    assert 12 not in set(result.product_id)


def test_mobile_phone_search_does_not_return_stethoscopes_or_toys():
    reviews = pd.DataFrame(columns=["id", "product_id", "rate"])
    products = pd.DataFrame([
        {"id": 1, "title_fa": "گوشی پزشکی مدل X", "Category1": "لوازم پزشکی", "Category2": "تجهیزات معاینه پزشکی", "Brand": "الف", "Price": 100},
        {"id": 2, "title_fa": "اسباب بازی موبایل مدل موزیکال", "Category1": "اسباب بازی", "Category2": "فکری و آموزشی", "Brand": "متفرقه", "Price": 200},
        {"id": 3, "title_fa": "گوشی سامسونگ Galaxy S25", "Category1": "موبایل", "Category2": "گوشی هوشمند", "Brand": "سامسونگ", "Price": 50_000_000},
    ])
    catalog = _product_catalog(reviews, products=products)
    intent = {
        "original_query": "گوشی سامسونگ", "product_type": "گوشی موبایل",
        "product_synonyms": ["موبایل", "تلفن همراه"], "brand": "سامسونگ",
        "budget_min": None, "budget_max": None, "price_unit": "unknown",
    }
    result = semantic_product_search(reviews, intent, top_k=10, catalog=catalog)
    assert result.product_id.tolist() == [3]


def test_lazy_prepare_data_defers_list_and_search_features():
    from src import prepare_data
    raw = pd.DataFrame([
        {"id": 1, "product_id": 10, "title": "خوب", "body": "متن", "advantages": "['زیبا']", "disadvantages": "[]", "rate": 5}
    ])
    prepared = prepare_data(raw, parse_lists=False, build_search_text=False)
    assert "advantages_list" not in prepared.columns
    assert "disadvantages_list" not in prepared.columns
    assert "search_text" not in prepared.columns


def test_empty_reviews_can_build_full_product_catalog():
    reviews = pd.DataFrame(columns=["id", "product_id", "rate"])
    products = pd.DataFrame([{"id": 100, "title_fa": "تبلت نمونه", "Brand": "الف", "Price": 10}])
    catalog = _product_catalog(reviews, products=products)
    assert len(catalog) == 1
    assert catalog.loc[0, "review_count"] == 0


def test_bag_search_does_not_match_quality_word_in_unrelated_products():
    reviews = pd.DataFrame(columns=["id", "product_id", "rate"])
    products = pd.DataFrame([
        {"id": 1, "title_fa": "ساعت هوشمند با کیفیت ساخت بالا", "Category1": "ساعت", "Brand": "الف", "Price": 100},
        {"id": 2, "title_fa": "کتاب راهنمای خرید با کیفیت", "Category1": "کتاب", "Brand": "ب", "Price": 200},
        {"id": 3, "title_fa": "کیف زنانه روزمره", "Category1": "کیف و اکسسوری", "Brand": "ج", "Price": 300},
    ])
    catalog = _product_catalog(reviews, products=products)
    intent = {
        "original_query": "کیف روزمره",
        "product_type": "کیف", "product_synonyms": ["کیف"],
        "keywords": ["ارزان", "باکیفیت"], "use_case": ["روزمره"],
        "features": [], "excluded_terms": ["گران"],
        "brand": None, "budget_min": None, "budget_max": None,
        "price_unit": "unknown",
    }
    result = semantic_product_search(reviews, intent, top_k=10, catalog=catalog)
    assert result.product_id.tolist() == [3]
