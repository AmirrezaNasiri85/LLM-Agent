
"""LLM-based Persian shopping query understanding and semantic product search."""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

from .data import normalize_fa, normalize_fa_series, normalize_recommendation_series


SYSTEM_PROMPT = """
You are the query understanding engine of a Persian shopping assistant.

Your task is to understand the user's shopping intent and convert it into
a structured JSON object. Do not search for products and do not answer the user.

Return ONLY valid JSON with this exact schema:
{
  "intent": "product_search",
  "product_type": "canonical product type in Persian or null",
  "product_synonyms": ["synonyms and common names"],
  "brand": "brand name or null",
  "use_case": ["intended uses"],
  "features": ["desired features"],
  "keywords": ["important product-related keywords"],
  "excluded_terms": ["explicitly unwanted characteristics"],
  "budget_min": null,
  "budget_max": null,
  "price_unit": "toman | rial | unknown",
  "needs_clarification": false,
  "clarification_question": null
}

Rules:
- Understand meaning, not just the exact words.
- "گوشی" and "موبایل" refer to mobile phones.
- Distinguish bag subtypes: everyday handbag/shoulder bag, school backpack, wallet, pencil case, and bag accessories are different product types.
- For "کیف روزمره", do not treat a generic mention of "کیف" in a category or accessory title as a match.
- Do not replace the requested product with a different product category.
- Keep product type separate from intended use.
- Extract brand and budget only when explicitly stated or clearly implied.
- Do not invent product features or budget values.
- If the user gives a budget in millions of toman, convert it to toman.
- If the request is ambiguous, set needs_clarification to true.
- Synonyms must remain within the same product family. Never use broad synonyms that erase the requested subtype.
- Return JSON only.
"""


def _get_llm_text(client: Any, prompt: str, model: str | None = None) -> str:
    """Call an OpenAI-compatible chat client."""
    kwargs = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }

    if model:
        kwargs["model"] = model

    # Supports the standard OpenAI Python client and compatible clients.
    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or "{}"

    # Supports the project's LLMClient wrapper (which exposes chat() directly).
    if hasattr(client, "chat") and callable(client.chat):
        response = client.chat(
            messages=kwargs["messages"],
            model=model,
            temperature=0,
            max_tokens=1200,
            response_format=kwargs.get("response_format"),
        )
        if isinstance(response, dict):
            return response.get("content") or "{}"
        return getattr(response, "content", None) or "{}"

    # Supports wrappers that expose an underlying OpenAI client.
    if hasattr(client, "client"):
        inner = client.client
        if hasattr(inner, "chat") and hasattr(inner.chat, "completions"):
            response = inner.chat.completions.create(**kwargs)
            return response.choices[0].message.content or "{}"

    raise TypeError(
        "Unsupported LLM client. Pass an OpenAI-compatible client "
        "or adapt _get_llm_text to your LLMClient interface."
    )


def understand_query(
    query: str,
    client: Any,
    model: str | None = None,
) -> dict:
    """Extract structured shopping intent from a natural-language query."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("عبارت جست‌وجو نمی‌تواند خالی باشد.")

    raw = _get_llm_text(client, query.strip(), model=model)

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"مدل خروجی JSON معتبر تولید نکرد: {raw}") from exc

    required = {
        "intent": "product_search",
        "product_type": None,
        "product_synonyms": [],
        "brand": None,
        "use_case": [],
        "features": [],
        "keywords": [],
        "excluded_terms": [],
        "budget_min": None,
        "budget_max": None,
        "price_unit": "unknown",
        "needs_clarification": False,
        "clarification_question": None,
    }

    for key, default in required.items():
        parsed.setdefault(key, default)

    list_fields = [
        "product_synonyms",
        "use_case",
        "features",
        "keywords",
        "excluded_terms",
    ]

    for field in list_fields:
        value = parsed.get(field)
        if not isinstance(value, list):
            parsed[field] = []
        else:
            parsed[field] = [
                str(item).strip()
                for item in value
                if item is not None and str(item).strip()
            ]

    parsed["original_query"] = query.strip()
    return parsed


def _norm(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return normalize_fa(str(value))


def _phrase_pattern(phrase: str) -> str:
    """Build a whole-phrase regex after Persian text normalization.

    Substring matching is unsafe for short product names: for example,
    ``کیف`` is contained in ``کیفیت`` and would incorrectly classify books
    or watches whose metadata mentions build quality as bags.
    """
    normalized = _norm(phrase)
    if not normalized:
        return r"(?!)"
    words = [re.escape(part) for part in normalized.split()]
    body = r"\s+".join(words)
    return rf"(?<!\w){body}(?!\w)"


def _contains(text: str, phrase: str) -> bool:
    pattern = _phrase_pattern(phrase)
    return bool(re.search(pattern, _norm(text)))


def _series_contains_phrase(values: pd.Series, phrase: str) -> pd.Series:
    """Vectorized whole-word/whole-phrase matching for normalized catalog text."""
    return values.str.contains(_phrase_pattern(phrase), regex=True, na=False)


def _catalog_search_text(catalog: pd.DataFrame, columns: list[str]) -> pd.Series:
    combined = pd.Series("", index=catalog.index, dtype="string")
    for column in columns:
        values = catalog[column].astype("string").fillna("")
        combined = combined.str.cat(values, sep=" ")
    return normalize_fa_series(combined)


def _is_everyday_bag_intent(product_type: str, synonyms: list[str], original_query: str = "") -> bool:
    """Detect everyday-carry bag requests, excluding school/stationery/wallet items."""
    text = " ".join([_norm(product_type), *[_norm(x) for x in synonyms], _norm(original_query)])
    everyday_cues = ("کیف روزمره", "کیف دستی روزمره", "کیف دوشی روزمره", "کیف روزانه")
    return any(_contains(text, cue) for cue in everyday_cues)


def _everyday_bag_mask(candidates: pd.DataFrame) -> pd.Series:
    """Strict title-level filter for everyday bags; categories alone never qualify."""
    title = normalize_fa_series(
        candidates.get("title_fa", pd.Series("", index=candidates.index)).astype("string").fillna("")
    )
    # Product-like bag forms. The word کیف by itself is deliberately insufficient.
    positive = title.str.contains(
        r"کیف\s*(?:دوشی|دستی|رو دوشی|رودوشی|شانه ای|کراس بادی|زنانه|مردانه)|"
        r"توت\s*بگ|tote\s*bag|crossbody|shoulder\s*bag|handbag|"
        r"کوله\s*پشتی",
        regex=True, na=False,
    )
    # Explicit non-everyday bag types and bag-shaped accessories/toys.
    negative = title.str.contains(
        r"جامدادی|کیف\s*پول|کیف\s*مدرسه|مدرسه|کلاسوری|پاپکو|"
        r"کیف\s*ابزار|دسته\s*کیف|اسباب\s*بازی|عروسک|فیجت|"
        r"لوازم\s*آرایش|کیف\s*موبایل|کاور|محافظ",
        regex=True, na=False,
    )
    # Category2 is particularly informative in this catalog: its only 22 bag
    # entries are school bags, not everyday carry bags. Exclude that subtype.
    category_text = _catalog_search_text(
        candidates, [c for c in ["Category1", "Category2"] if c in candidates.columns]
    )
    school_or_stationery_category = category_text.str.contains(
        r"مدرسه|جامدادی|لوازم\s*تحریر", regex=True, na=False
    )
    return positive & ~negative & ~school_or_stationery_category


def _is_mobile_phone_intent(product_type: str, synonyms: list[str], original_query: str = "") -> bool:
    terms = [product_type, *synonyms, _norm(original_query)]
    text = " ".join(term for term in terms if term)
    if any(x in text for x in ["گوشی پزشکی", "گوشی طبی", "گوشی ویولن", "گوشی گیتار", "گوشی کمانچه"]):
        return False
    return any(x in text for x in [
        "گوشی موبایل", "گوشی هوشمند", "تلفن همراه", "موبایل",
        "smartphone", "smart phone", "mobile phone", "cell phone", "گوشی سامسونگ",
        "گوشی شیائومی", "گوشی اپل", "گوشی آیفون", "گوشی هواوی", "گوشی نوکیا"
    ]) or _norm(product_type) == "گوشی"


def _product_catalog(
    frame: pd.DataFrame | None,
    products: pd.DataFrame | None = None,
    review_stats: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the searchable catalog from ALL products, then attach review stats.

    ``frame`` contains prepared review rows and therefore only products that have
    at least one review. ``products`` is the complete source catalog and must be
    used for discovery so products without reviews are not silently excluded.
    """
    if products is not None:
        source = products.copy()
        if "product_id" not in source.columns:
            if "id" not in source.columns:
                raise ValueError("فایل محصولات باید ستون id یا product_id داشته باشد.")
            source = source.rename(columns={"id": "product_id"})

        source["product_id"] = pd.to_numeric(source["product_id"], errors="coerce")
        source = source.dropna(subset=["product_id"]).copy()
        source["product_id"] = source["product_id"].astype("int64")
        source = source.drop_duplicates("product_id", keep="first")

        # Keep the original catalog metadata; do not rebuild it from review rows.
        metadata_columns = [
            c for c in ["product_id", "title_fa", "Category1", "Category2", "Brand", "Price", "Rate"]
            if c in source.columns
        ]
        if "title_fa" not in metadata_columns:
            raise ValueError("ستون title_fa در فایل کامل محصولات وجود ندارد.")
        catalog = source[metadata_columns].copy()
    else:
        required = {"product_id", "title_fa"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"ستون‌های ضروری دیتاست موجود نیستند: {sorted(missing)}")
        columns = [c for c in ["product_id", "title_fa", "Category1", "Category2", "Brand", "Price", "Rate"] if c in frame.columns]
        catalog = frame[columns].drop_duplicates("product_id", keep="first").copy()

    # Review aggregates can come from an in-memory frame or a disk-backed store.
    if review_stats is None and frame is not None and not frame.empty:
        review_stats = frame.groupby("product_id", sort=False).agg(
            review_count=("id", "nunique"),
            average_review_rating=("rate", "mean"),
        ).reset_index()

        # Aggregate explicit buyer recommendations as a separate satisfaction
        # signal. Products with no reviews must not be presented as proven
        # high-quality options.
        if "recommendation_normalized" in frame.columns:
            recommendation = frame["recommendation_normalized"].astype("string")
        elif "recommendation_status" in frame.columns:
            recommendation = normalize_recommendation_series(frame["recommendation_status"])
        else:
            recommendation = pd.Series("unknown", index=frame.index, dtype="string")

        recommendation_frame = pd.DataFrame({
            "product_id": frame["product_id"],
            "_recommendation": recommendation,
        })
        recommendation_stats = recommendation_frame.groupby("product_id", sort=False).agg(
            recommended_count=("_recommendation", lambda values: int((values == "recommended").sum())),
            not_recommended_count=("_recommendation", lambda values: int((values == "not_recommended").sum())),
        ).reset_index()
        review_stats = review_stats.merge(
            recommendation_stats, on="product_id", how="left", validate="one_to_one"
        )
    if review_stats is not None and not review_stats.empty:
        keep = [c for c in ["product_id", "review_count", "average_review_rating", "recommended_count", "not_recommended_count"] if c in review_stats.columns]
        catalog = catalog.merge(review_stats[keep], on="product_id", how="left", validate="one_to_one")
    else:
        catalog["review_count"] = 0
        catalog["average_review_rating"] = np.nan

    catalog["review_count"] = catalog["review_count"].fillna(0)
    for col in ["recommended_count", "not_recommended_count"]:
        if col not in catalog.columns:
            catalog[col] = 0
        catalog[col] = catalog[col].fillna(0)

    decided_reviews = catalog["recommended_count"] + catalog["not_recommended_count"]
    calculated_recommendation_rate = (
        catalog["recommended_count"] / decided_reviews.replace(0, np.nan) * 100
    )
    if "recommendation_rate" in catalog.columns:
        catalog["recommendation_rate"] = catalog["recommendation_rate"].fillna(
            calculated_recommendation_rate
        )
    else:
        catalog["recommendation_rate"] = calculated_recommendation_rate

    if "Price" in catalog.columns:
        catalog["Price"] = pd.to_numeric(catalog["Price"], errors="coerce")
    return catalog.reset_index(drop=True)


def semantic_product_search(
    frame: pd.DataFrame,
    intent: dict,
    top_k: int = 10,
    catalog: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Search products using LLM-extracted meaning and deterministic matching.
    TF-IDF is not used.
    """
    if top_k < 1:
        raise ValueError("top_k باید حداقل ۱ باشد.")

    if catalog is None:
        catalog = _product_catalog(frame)

    searchable_columns = [
        c for c in ["title_fa", "Category1", "Category2", "Brand"]
        if c in catalog.columns
    ]
    if "review_count" not in catalog.columns:
        catalog = catalog.copy()
        catalog["review_count"] = 0
    if "average_review_rating" not in catalog.columns:
        catalog = catalog.copy()
        catalog["average_review_rating"] = np.nan

    if "_search_text" not in catalog.columns:
        catalog["_search_text"] = _catalog_search_text(catalog, searchable_columns)

    product_type = _norm(intent.get("product_type"))
    synonyms = [
        _norm(x) for x in intent.get("product_synonyms", [])
    ]
    synonyms = [x for x in synonyms if x]

    use_cases = [
        _norm(x) for x in intent.get("use_case", [])
    ]
    features = [
        _norm(x) for x in intent.get("features", [])
    ]
    keywords = [
        _norm(x) for x in intent.get("keywords", [])
    ]
    excluded = [
        _norm(x) for x in intent.get("excluded_terms", [])
    ]

    brand = _norm(intent.get("brand"))
    original_query = _norm(intent.get("original_query", ""))

    # A quality-oriented request must be supported by actual buyer evidence.
    # In particular, never return unrated products as if their quality had been
    # validated by customers.
    quality_cues = (
        "باکیفیت", "کیفیت بالا", "کیفیت خوب", "کیفیت عالی",
        "رضایت خریدار", "رضایت کاربران", "بازخورد مثبت",
        "امتیاز بالا", "نظرات مثبت", "پیشنهاد خریداران",
    )
    quality_requested = any(_contains(original_query, cue) for cue in quality_cues)
    cheap_cues = ("ارزان", "اقتصادی", "قیمت مناسب", "به صرفه", "کم هزینه")
    cheap_requested = any(_contains(original_query, cue) for cue in cheap_cues)

    # Product family matching is a hard relevance condition.
    # Use the product title as the primary evidence; parent categories can be
    # broad (e.g. "کیف، کوله و جامدادی") and must not qualify every child item.
    if _is_everyday_bag_intent(product_type, synonyms, intent.get("original_query", "")):
        candidates = catalog[_everyday_bag_mask(catalog)].copy()
    else:
        title_text = normalize_fa_series(
            catalog.get("title_fa", pd.Series("", index=catalog.index)).astype("string").fillna("")
        )
        family_terms = list(dict.fromkeys(([product_type] if product_type else []) + synonyms))
        if family_terms:
            family_mask = pd.Series(False, index=catalog.index)
            for term in family_terms:
                if term:
                    family_mask |= _series_contains_phrase(title_text, term)
            candidates = catalog[family_mask].copy()
        else:
            candidates = catalog.copy()

    # "گوشی" is highly ambiguous in Persian (stethoscopes and musical-instrument
    # tuning pegs also use this word). A phone request must match phone-specific
    # product titles or actual phone categories, not incidental title mentions.
    if _is_mobile_phone_intent(product_type, synonyms, intent.get("original_query", "")):
        title_text = normalize_fa_series(candidates.get("title_fa", pd.Series("", index=candidates.index)))
        category_columns = [c for c in ["Category1", "Category2"] if c in candidates.columns]
        category_text = _catalog_search_text(candidates, category_columns) if category_columns else pd.Series("", index=candidates.index)
        title_phone = title_text.str.contains(
            r"گوشی\s+(?:موبایل|هوشمند|سامسونگ|شیائومی|اپل|آیفون|هواوی|نوکیا)|تلفن\s+همراه|smart\s*phone|cell\s*phone|mobile\s*phone",
            regex=True, na=False
        )
        category_phone = category_text.str.contains(
            r"گوشی\s+موبایل|گوشی\s+هوشمند|تلفن\s+همراه|موبایل",
            regex=True, na=False
        )
        excluded_category = category_text.str.contains(
            r"آموزش|اسباب\s*بازی|لوازم\s+پزشکی|آلات\s+موسیقی|لوازم\s+جانبی",
            regex=True, na=False
        )
        candidates = candidates[(title_phone | category_phone) & ~excluded_category].copy()

    if brand:
        brand_values = normalize_fa_series(candidates.get("Brand", pd.Series("", index=candidates.index)))
        title_values = normalize_fa_series(candidates.get("title_fa", pd.Series("", index=candidates.index)))
        brand_mask = brand_values.str.contains(re.escape(brand), na=False) | title_values.str.contains(re.escape(brand), na=False)
        candidates = candidates[brand_mask].copy()

    if candidates.empty:
        return pd.DataFrame(columns=[
            "product_id", "title_fa", "Category1", "Category2",
            "Brand", "Price", "review_count", "average_review_rating",
            "recommendation_rate", "semantic_score",
        ])

    score = pd.Series(0.0, index=candidates.index)
    search_text = candidates["_search_text"]

    def add_match(terms, points):
        nonlocal score
        for term in terms:
            if term:
                score = score + _series_contains_phrase(search_text, term).astype(float) * points

    add_match([product_type], 5.0)
    add_match(synonyms, 3.0)
    add_match(keywords, 1.5)
    add_match(features, 1.5)
    add_match(use_cases, 1.0)
    add_match([brand], 2.0)
    for term in excluded:
        if term:
            score = score - _series_contains_phrase(search_text, term).astype(float) * 3.0

    candidates["semantic_score"] = score

    # Do not promote unrelated products using rating or review count.
    candidates = candidates[candidates["semantic_score"] > 0].copy()

    if candidates.empty:
        return candidates.drop(columns=["_search_text"], errors="ignore")

    # Apply price filters only when the price unit is known to match the catalog.
    price_unit = intent.get("price_unit", "unknown")
    catalog_price = pd.to_numeric(
        candidates.get("Price", pd.Series(index=candidates.index, dtype=float)),
        errors="coerce",
    )

    if price_unit == "toman" and "Price" in candidates.columns:
        budget_min = intent.get("budget_min")
        budget_max = intent.get("budget_max")

        if budget_min is not None:
            candidates = candidates[catalog_price >= float(budget_min)]

        if budget_max is not None:
            candidates = candidates[catalog_price <= float(budget_max)]

    candidates["average_review_rating"] = pd.to_numeric(
        candidates["average_review_rating"], errors="coerce"
    )
    candidates["review_count"] = pd.to_numeric(
        candidates["review_count"], errors="coerce"
    ).fillna(0)
    candidates["recommendation_rate"] = pd.to_numeric(
        candidates.get("recommendation_rate", pd.Series(np.nan, index=candidates.index)),
        errors="coerce",
    )

    # If the user asks for quality, require real review evidence: at least three
    # reviews, an average rating of 4/5 or higher, and (when available) at least
    # 70% positive recommendations. This excludes unrated catalog-only items.
    if quality_requested:
        quality_mask = (
            (candidates["review_count"] >= 3)
            & (candidates["average_review_rating"] >= 4.0)
            & (
                candidates["recommendation_rate"].isna()
                | (candidates["recommendation_rate"] >= 70.0)
            )
        )
        candidates = candidates[quality_mask].copy()
        if candidates.empty:
            return candidates.drop(columns=["_search_text"], errors="ignore")

    # Relevance dominates. Review evidence improves ranking; price is used as
    # the next preference when the query explicitly asks for an affordable item.
    candidates["ranking_score"] = (
        candidates["semantic_score"]
        + 0.05 * candidates["average_review_rating"].fillna(0)
        + 0.03 * candidates["recommendation_rate"].fillna(0) / 100
    )

    sort_columns = ["ranking_score", "average_review_rating", "review_count"]
    ascending = [False, False, False]
    if cheap_requested and "Price" in candidates.columns:
        candidates["Price"] = pd.to_numeric(candidates["Price"], errors="coerce")
        sort_columns = ["ranking_score", "Price", "average_review_rating", "review_count"]
        ascending = [False, True, False, False]

    candidates = candidates.sort_values(
        sort_columns,
        ascending=ascending,
        na_position="last",
    ).head(top_k)

    return candidates.drop(
        columns=["_search_text"], errors="ignore"
    ).reset_index(drop=True)


def smart_search_products(
    frame: pd.DataFrame,
    query: str,
    client: Any,
    top_k: int = 10,
    model: str | None = None,
) -> tuple[dict, pd.DataFrame]:
    """End-to-end: understand the query, then search the product catalog."""
    intent = understand_query(query, client, model=model)

    if intent.get("needs_clarification"):
        return intent, pd.DataFrame()

    results = semantic_product_search(
        frame=frame,
        intent=intent,
        top_k=top_k,
    )

    return intent, results
