"""Grounded LLM answers and optional embedding-based retrieval."""
from __future__ import annotations
import json
import re
import numpy as np
import pandas as pd
from .llm_client import get_llm_client
from .data import normalize_fa
from .discovery import retrieve_reviews, compare_products
from .analytics import category_overview

SYSTEM_PROMPT = """تو دستیار فارسی خرید و تحلیل محصولات هستی.
فقط از داده و شواهدی که در پیام کاربر داده شده استفاده کن.
هیچ مشخصه، قیمت، تجربه مشتری یا آماری را حدس نزن.
اطلاعات کاتالوگ را از برداشت کاربران جدا کن.
برای هر ادعای مربوط به تجربه کاربران، شناسه نظرهای پشتیبان را دقیقاً در قالب [Review ID: 123] ذکر کن.
فقط شناسه‌هایی را ذکر کن که در شواهد ورودی وجود دارند.
اگر شواهد کافی نیست، صریحاً بگو داده کافی نیست.
درصدها و تعدادها را از خلاصه آماری ورودی نقل کن و آن‌ها را تغییر نده.
پاسخ را فارسی، روشن و ساختاریافته بنویس."""


def _json_safe(value):
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    return value


def _ask(prompt, client=None, model=None, max_tokens=1400):
    client = client or get_llm_client(required=True)
    result = client.chat(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": prompt}],
        model=model, temperature=0.15, max_tokens=max_tokens,
    )
    return {"answer": result["content"], "model": result["model"]}




def _sanitize_citations(generated, allowed_ids):
    """Remove citation markers that do not refer to supplied evidence IDs."""
    allowed = {int(x) for x in allowed_ids}
    cited = {int(x) for x in re.findall(r"\[Review ID:\s*(\d+)\]", generated["answer"])}
    invalid = sorted(cited - allowed)
    for bad_id in invalid:
        generated["answer"] = re.sub(
            rf"\[Review ID:\s*{bad_id}\]", "[شناسه شاهد نامعتبر حذف شد]", generated["answer"]
        )
    generated["invalid_citations_removed"] = invalid
    return generated


def search_products_with_llm(frame, user_query, top_k=10, client=None, model=None):
    """Use the chat model to parse a Persian shopping request, then rank real catalog rows."""
    from .discovery import search_products
    if "title_fa" not in frame:
        raise ValueError("برای جست‌وجوی محصول، اطلاعات کاتالوگ و ستون title_fa لازم است.")
    categories = sorted(frame["Category1"].dropna().astype(str).unique().tolist())[:150] if "Category1" in frame else []
    brands = sorted(frame["Brand"].dropna().astype(str).unique().tolist())[:200] if "Brand" in frame else []
    prompt = {
        "user_request": user_query,
        "available_categories": categories,
        "available_brands": brands,
        "task": "درخواست فارسی خرید را به JSON تبدیل کن. فقط JSON معتبر برگردان.",
        "schema": {
            "keywords": "عبارت کوتاه برای جست‌وجوی عنوان/دسته/برند",
            "category": "نام دقیق از available_categories یا null",
            "brand": "نام دقیق از available_brands یا null",
            "min_price": "عدد یا null؛ فقط اگر صریحاً گفته شده",
            "max_price": "عدد یا null؛ فقط اگر صریحاً گفته شده",
            "min_rating": "عدد 0 تا 5 یا null؛ فقط اگر صریحاً خواسته شده",
            "min_recommendation_rate": "عدد 0 تا 100 یا null؛ فقط اگر صریحاً خواسته شده",
        },
        "rules": [
            "قیمت را بدون حدس و با واحد عددی همان ستون Price استخراج کن.",
            "اگر دسته یا برند با گزینه‌های موجود تطبیق دقیق ندارد، null قرار بده.",
            "برای عبارت‌هایی مثل اقتصادی/ارزان، سقف قیمت ساختگی نساز؛ فقط keywords را حفظ کن.",
            "مقادیر نامشخص را null قرار بده.",
        ],
    }
    raw = _ask(json.dumps(prompt, ensure_ascii=False), client, model, max_tokens=500)["answer"]
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        parsed = {"keywords": user_query}
    category = parsed.get("category")
    brand = parsed.get("brand")
    if category not in categories:
        category = None
    if brand not in brands:
        brand = None
    def numeric(name):
        value = parsed.get(name)
        try:
            normalized = normalize_fa(value).replace(",", "").replace(" ", "")
            return float(normalized) if normalized else None
        except (TypeError, ValueError):
            return None
    keywords = str(parsed.get("keywords") or user_query).strip()
    products = search_products(
        frame, keywords, top_k=top_k, category=category, brand=brand,
        min_price=numeric("min_price"), max_price=numeric("max_price"),
        min_rating=numeric("min_rating"),
        min_recommendation_rate=numeric("min_recommendation_rate"),
    )
    return {"products": products, "parsed_request": {
        "keywords": keywords, "category": category, "brand": brand,
        "min_price": numeric("min_price"), "max_price": numeric("max_price"),
        "min_rating": numeric("min_rating"),
        "min_recommendation_rate": numeric("min_recommendation_rate"),
    }, "model": model or (client.chat_model if client else get_llm_client().chat_model),
       "method": "LLM query parsing + structured filters + local catalog ranking"}


def answer_product_question_llm(frame, product_id, question, top_k=10, client=None, model=None,
                                use_embeddings=False, embedding_candidate_limit=100):
    """Generate a Persian answer grounded in retrieved real reviews and review IDs."""
    subset = frame[frame.product_id == int(product_id)]
    if subset.empty:
        raise ValueError(f"محصول با شناسه {product_id} در داده وجود ندارد.")
    evidence = retrieve_reviews(frame, product_id, question, top_k=top_k)
    if "review_id" in evidence.columns and "id" not in evidence.columns:
        evidence = evidence.rename(columns={"review_id": "id"})
    # For broad positive/negative questions, include actual structured advantage/disadvantage fields.
    q = normalize_fa(question)
    if any(w in q for w in ["ایراد", "عیب", "ضعف", "مشکل", "ناراضی", "شکایت"]):
        pool = subset[subset.disadvantages_text.astype(str).str.strip().ne("")]
        if len(pool):
            evidence = pd.concat([evidence, pool]).drop_duplicates("id").head(
                max(top_k, min(embedding_candidate_limit, 50)) if use_embeddings else top_k
            )
    elif any(w in q for w in ["مزیت", "نکته مثبت", "خوبی", "راضی", "قوت"]):
        pool = subset[subset.advantages_text.astype(str).str.strip().ne("")]
        if len(pool):
            evidence = pd.concat([evidence, pool]).drop_duplicates("id").head(
                max(top_k, min(embedding_candidate_limit, 50)) if use_embeddings else top_k
            )
    if use_embeddings and not evidence.empty:
        # Rerank a bounded TF-IDF candidate set with the provider's embedding model.
        client = client or get_llm_client(required=True)
        candidate_texts = evidence.search_text.fillna("").astype(str).tolist()
        vectors = client.embed([question] + candidate_texts)
        query_vector = vectors[0]
        query_vector = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)
        review_vectors = vectors[1:]
        norms = np.linalg.norm(review_vectors, axis=1, keepdims=True)
        review_vectors = review_vectors / np.maximum(norms, 1e-12)
        scores = review_vectors @ query_vector
        evidence = evidence.assign(embedding_similarity=scores)
        evidence = evidence.sort_values("embedding_similarity", ascending=False).head(top_k)
    evidence_cols = [c for c in ["id", "rate", "recommendation_status", "title", "body", "advantages_text", "disadvantages_text", "embedding_similarity"] if c in evidence]
    records = evidence[evidence_cols].to_dict("records")
    stats = {
        "review_count": int(subset.id.nunique()),
        "average_rating": float(subset.rate.mean()) if subset.rate.notna().any() else None,
        "recommendation_status_counts": subset.recommendation_normalized.value_counts().to_dict(),
    }
    payload = {"product_id": int(product_id), "question": question,
               "available_statistics": stats, "evidence_reviews": records}
    if not records:
        return {"product_id": int(product_id), "answer": "برای این پرسش در نظرات بازیابی‌شده شاهد متنی کافی پیدا نشد.",
                "evidence": [], "model": None, "statistics": stats}
    generated = _ask("به پرسش زیر فقط بر اساس JSON شواهد پاسخ بده. اگر شواهد برای بخشی کافی نیست، اعلام کن.\n\n" +
                     json.dumps(_json_safe(payload), ensure_ascii=False), client, model)
    allowed_ids = {int(r["id"]) for r in records}
    generated = _sanitize_citations(generated, allowed_ids)
    return {"product_id": int(product_id), **generated, "evidence": records,
            "allowed_review_ids": sorted(allowed_ids),
            "statistics": stats,
            "grounding_note": "شناسه‌های خارج از مجموعه شواهد بازیابی‌شده از پاسخ حذف می‌شوند."}


def compare_products_llm(frame, product_ids, client=None, model=None):
    comparison = compare_products(frame, product_ids)
    allowed_ids = set()
    for product in comparison["products"]:
        for theme_group in ["top_positive_themes", "top_complaints"]:
            for theme in product.get(theme_group, []):
                allowed_ids.update(int(x) for x in theme.get("review_ids", []))
    evidence_rows = frame[frame.id.isin(allowed_ids)]
    evidence_cols = [c for c in ["id", "product_id", "Brand", "title_fa", "rate", "title", "body", "advantages_text", "disadvantages_text"] if c in evidence_rows]
    payload = {
        "computed_comparison": _json_safe(comparison),
        "evidence_reviews": _json_safe(evidence_rows[evidence_cols]),
    }
    generated = _ask("محصولات را مقایسه کن. اطلاعات کاتالوگ را از تجربه کاربران جدا کن. "
                     "برتری قطعی یا رابطه علّی ادعا نکن؛ اندازه نمونه و نرخ پیشنهاد را در نظر بگیر. "
                     "برای ادعاهای تجربه کاربران فقط شناسه‌های شواهد ارائه‌شده را ارجاع بده. "
                     "اگر برای محصولی شواهد متنی کافی نیست، آن را روشن بیان کن.\n\n" +
                     json.dumps(payload, ensure_ascii=False), client, model)
    generated = _sanitize_citations(generated, allowed_ids)
    return {**comparison, **generated, "evidence_review_ids": sorted(allowed_ids)}


def answer_category_question_llm(frame, category, min_reviews=10, max_evidence=40, client=None, model=None):
    overview = category_overview(frame, category=category, min_reviews=min_reviews)
    ids = set(int(x) for x in overview["review_ids"])
    subset = frame[frame.id.isin(ids)]
    # Select evidence from the most frequent complaint/positive theme review IDs.
    selected_ids = []
    for table_name in ["complaints", "positive_themes"]:
        table = overview[table_name]
        if not table.empty:
            for values in table.review_ids:
                selected_ids.extend(int(x) for x in values)
    selected_ids = list(dict.fromkeys(selected_ids))[:max_evidence]
    evidence = subset[subset.id.isin(selected_ids)]
    cols = [c for c in ["id", "product_id", "Brand", "title_fa", "rate", "title", "body", "advantages_text", "disadvantages_text"] if c in evidence]
    payload = {
        "category": category,
        "aggregate_statistics": {k: v for k, v in overview.items() if k not in {"complaints", "positive_themes", "low_recommendation_products", "review_ids"}},
        "complaints": _json_safe(overview["complaints"]),
        "positive_themes": _json_safe(overview["positive_themes"]),
        "low_recommendation_products": _json_safe(overview["low_recommendation_products"]),
        "evidence_reviews": _json_safe(evidence[cols]),
    }
    generated = _ask("یک تحلیل مدیریتی از این دسته بنویس: شکایت‌های پرتکرار، ویژگی‌های مسئله‌دار، "
                     "محصولات دارای حجم نظر بالا و نرخ پیشنهاد پایین، و پیشنهادهای عملی مبتنی بر داده. "
                     "محدودیت نمونه و شناسه شواهد را حفظ کن؛ فراوانی را معادل شدت یا علت قطعی ندان.\n\n" +
                     json.dumps(payload, ensure_ascii=False), client, model, max_tokens=1800)
    generated = _sanitize_citations(generated, evidence.id.tolist())
    return {"category": category, **generated, "overview": overview,
            "evidence_review_ids": [int(x) for x in evidence.id.tolist()]}


def build_review_embedding_index(frame, client=None, batch_size=64):
    """Build an embedding index once for a review frame; keep row order unchanged."""
    texts = frame["search_text"].fillna("").astype(str).tolist()
    matrix = build_embedding_index(texts, client=client, batch_size=batch_size)
    return {"matrix": matrix, "row_count": len(frame),
            "review_ids": frame["id"].astype(int).tolist(),
            "product_ids": frame["product_id"].astype(int).tolist()}


def retrieve_reviews_with_embedding_index(frame, product_id, query, index, top_k=8, client=None):
    """Retrieve reviews by cosine similarity from a previously built embedding index."""
    if top_k < 1:
        raise ValueError("top_k باید حداقل ۱ باشد.")
    if index.get("row_count") != len(frame):
        raise ValueError("این embedding index با ترتیب/اندازه دیتافریم فعلی سازگار نیست؛ دوباره بسازید.")
    subset_positions = np.flatnonzero(frame.product_id.to_numpy() == int(product_id))
    if not len(subset_positions):
        raise ValueError(f"محصول با شناسه {product_id} در داده وجود ندارد.")
    client = client or get_llm_client(required=True)
    q = client.embed([query])[0]
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    scores = index["matrix"][subset_positions] @ q
    order = np.argsort(-scores)[:top_k]
    positions = subset_positions[order]
    result = frame.iloc[positions].copy()
    result["similarity"] = scores[order]
    return result.rename(columns={"id": "review_id"}).reset_index(drop=True)


def build_embedding_index(texts, client=None, batch_size=64):
    """Create an embedding matrix with the configured embedding model."""
    client = client or get_llm_client(required=True)
    matrix = client.embed(texts, batch_size=batch_size)
    if matrix.size == 0:
        return matrix.reshape(0, 0)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def semantic_top_k(query, texts, top_k=10, client=None, batch_size=64):
    """Small-corpus convenience helper. For large catalogs, persist/cache the index."""
    if top_k < 1:
        raise ValueError("top_k باید حداقل ۱ باشد.")
    if not texts:
        return []
    client = client or get_llm_client(required=True)
    index = build_embedding_index(texts, client=client, batch_size=batch_size)
    q = client.embed([query])[0]
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    scores = index @ q
    order = np.argsort(-scores)[:top_k]
    return [{"index": int(i), "score": float(scores[i]), "text": texts[i]} for i in order]
