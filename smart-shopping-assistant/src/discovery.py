"""Product discovery, evidence retrieval, product Q&A and comparison."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from .data import normalize_fa
from .analytics import product_stats, theme_summary, _stats

def build_retriever(frame: pd.DataFrame):
    corpus = frame.search_text.fillna("").tolist()
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, max_features=120_000, sublinear_tf=True)
    try: matrix = vectorizer.fit_transform(corpus)
    except ValueError: vectorizer, matrix = None, None
    return vectorizer, matrix

def retrieve_reviews(frame: pd.DataFrame, product_id, query: str, top_k=8, vectorizer=None, matrix=None) -> pd.DataFrame:
    if top_k < 1: raise ValueError("top_k باید حداقل ۱ باشد.")
    subset = frame[frame.product_id == int(product_id)]
    if subset.empty: raise ValueError(f"محصول با شناسه {product_id} در داده وجود ندارد.")
    if vectorizer is None or matrix is None: vectorizer, matrix = build_retriever(frame)
    q = normalize_fa(query)
    if not q or vectorizer is None: return pd.DataFrame(columns=["review_id", "product_id", "similarity"])
    qv = vectorizer.transform([q]); positions = subset.index.to_numpy()
    scores = (matrix[positions] @ qv.T).toarray().ravel()
    order = np.argsort(-scores, kind="stable"); order = order[scores[order] > 0][:top_k]
    if not len(order): return pd.DataFrame(columns=["review_id", "product_id", "similarity"])
    out = subset.iloc[order].copy(); out["similarity"] = scores[order]
    return out.rename(columns={"id": "review_id"}).reset_index(drop=True)

def answer_product_question(frame: pd.DataFrame, product_id, question: str, top_k=8) -> dict:
    """Extractive, evidence-first answer; does not invent a generative summary."""
    subset = frame[frame.product_id == int(product_id)]
    if subset.empty: raise ValueError(f"محصول با شناسه {product_id} در داده وجود ندارد.")
    q = normalize_fa(question)
    negative = any(w in q for w in map(normalize_fa, ["ایراد", "عیب", "ضعف", "مشکل", "ناراضی", "خرابی", "شکایت"]))
    positive = any(w in q for w in map(normalize_fa, ["مزایا", "نکات مثبت", "خوبی", "راضی", "نقاط قوت"]))
    kind = "disadvantages" if negative else "advantages" if positive else None
    themes = theme_summary(subset, kind, top_n=top_k, grouped=False) if kind else pd.DataFrame()
    # For broad questions such as "نقاط قوت چیست؟", lexical retrieval on the
    # question itself may be too generic. Prefer the actual advantage/disadvantage
    # records in that case and retain their original review IDs.
    if kind and not themes.empty:
        supporting_ids = [rid for ids in themes.review_ids.tolist() for rid in ids]
        supporting_ids = list(dict.fromkeys(supporting_ids))[:top_k]
        evidence = subset[subset.id.isin(supporting_ids)].copy()
        evidence["similarity"] = np.nan
        evidence = evidence.rename(columns={"id": "review_id"})
    else:
        evidence = retrieve_reviews(frame, product_id, question, top_k=top_k)
    stats = product_stats(frame, product_id)
    return {"product_id": int(product_id), "question": question, "statistics": stats,
            "focus": kind or "متن مرتبط", "frequent_phrases": themes.to_dict("records"),
            "evidence": evidence[[c for c in ["review_id", "rate", "recommendation_status", "title", "body", "advantages_text", "disadvantages_text", "similarity"] if c in evidence]].to_dict("records"),
            "limitations": "این خروجی مبتنی بر بازیابی و شمارش شواهد است؛ در صورت نبود متن مرتبط، نتیجه‌گیری قطعی انجام نمی‌شود."}

def _product_table(frame: pd.DataFrame) -> pd.DataFrame:
    if "title_fa" not in frame: raise ValueError("برای جست‌وجوی محصول، فایل محصولات با ستون title_fa لازم است.")
    aggregations = {"review_count": ("id", "nunique"), "average_review_rating": ("rate", "mean")}
    products = frame.groupby("product_id").agg(**aggregations).reset_index()
    for col in ["title_fa", "Category1", "Category2", "Brand", "Price"]:
        if col in frame:
            meta = frame.groupby("product_id")[col].first().reset_index()
            products = products.merge(meta, on="product_id", how="left", validate="one_to_one")
    rec_rows = []
    for pid, g in frame.groupby("product_id"):
        s = _stats(g); rec_rows.append((pid, s["recommendation_rate"], s["recommended_count"], s["not_recommended_count"]))
    rec = pd.DataFrame(rec_rows, columns=["product_id", "recommendation_rate", "recommended_count", "not_recommended_count"])
    return products.merge(rec, on="product_id", how="left", validate="one_to_one")

def _infer_max_price(query: str):
    """Parse common Persian price ceilings; returned unit follows the catalog Price unit."""
    q = normalize_fa(query)
    patterns = [
        (r"(?:تا|زیر|حداکثر|کمتر از)\s*([0-9]+(?:\.[0-9]+)?)\s*میلیون", 1_000_000),
        (r"(?:تا|زیر|حداکثر|کمتر از)\s*([0-9]+(?:\.[0-9]+)?)\s*هزار", 1_000),
        (r"(?:تا|زیر|حداکثر|کمتر از)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:تومان)?", 1),
    ]
    for pattern, multiplier in patterns:
        match = re.search(pattern, q)
        if match:
            return float(match.group(1)) * multiplier
    return None

def search_products(frame: pd.DataFrame, query: str, top_k=10, category=None, brand=None,
                    min_price=None, max_price=None, min_rating=None, min_recommendation_rate=None) -> pd.DataFrame:
    """Persian product discovery with explicit filters and review-aware ranking."""
    if top_k < 1: raise ValueError("top_k باید حداقل ۱ باشد.")
    products = _product_table(frame)
    candidates = products.copy()
    inferred_max_price = _infer_max_price(query) if max_price is None else None
    effective_max_price = max_price if max_price is not None else inferred_max_price
    if category is not None:
        col = "Category1" if "Category1" in candidates else None
        if col is None: raise ValueError("ستون Category1 در داده وجود ندارد.")
        candidates = candidates[candidates[col].astype(str).map(normalize_fa).str.contains(normalize_fa(category), na=False)]
    if brand is not None:
        if "Brand" not in candidates: raise ValueError("ستون Brand در داده وجود ندارد.")
        candidates = candidates[candidates.Brand.astype(str).map(normalize_fa).str.contains(normalize_fa(brand), na=False)]
    if "Price" in candidates:
        candidates["Price"] = pd.to_numeric(candidates.Price, errors="coerce")
        if min_price is not None: candidates = candidates[candidates.Price >= min_price]
        if effective_max_price is not None: candidates = candidates[candidates.Price <= effective_max_price]
    if min_rating is not None: candidates = candidates[candidates.average_review_rating >= min_rating]
    if min_recommendation_rate is not None: candidates = candidates[candidates.recommendation_rate >= min_recommendation_rate]
    text_query = normalize_fa(query)
    if text_query:
        text_cols = [c for c in ["title_fa", "Category1", "Category2", "Brand"] if c in frame]
        catalog = frame[["product_id"] + text_cols].drop_duplicates("product_id").copy()
        catalog["catalog_text"] = catalog[text_cols].fillna("").astype(str).agg(" ".join, axis=1).map(normalize_fa)
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1)
        try:
            mat = vec.fit_transform(catalog.catalog_text)
            qv = vec.transform([text_query]); sims = (mat @ qv.T).toarray().ravel()
            catalog["text_similarity"] = sims
        except ValueError: catalog["text_similarity"] = 0.0
        candidates = candidates.merge(catalog[["product_id", "text_similarity"]], on="product_id", how="left")
    else: candidates["text_similarity"] = 0.0
    candidates["text_similarity"] = candidates.text_similarity.fillna(0)
    candidates["recommendation_rate"] = candidates.recommendation_rate.fillna(0)
    candidates["average_review_rating"] = candidates.average_review_rating.fillna(0)
    # The blend rewards semantic match first, then observed satisfaction. Review count
    # is displayed but not allowed to dominate the ranking.
    candidates["ranking_score"] = (0.65 * candidates.text_similarity +
                                    0.20 * candidates.recommendation_rate / 100 +
                                    0.15 * candidates.average_review_rating / 5)
    # Relative affordability preference for natural-language cues such as
    # "ارزان", "اقتصادی" or "خیلی گران نباشد"; this does not invent a currency.
    if "Price" in candidates and candidates.Price.notna().any():
        q_norm = normalize_fa(query)
        cheap_cues = ["ارزان", "اقتصادی", "گرون نباشه", "گران نباشد", "قیمت مناسب", "به صرفه", "کم هزینه"]
        if any(normalize_fa(cue) in q_norm for cue in cheap_cues):
            p = candidates.Price.astype(float)
            affordability = 1 - p.rank(pct=True, method="average")
            candidates["ranking_score"] += 0.15 * affordability.fillna(0)
    return candidates.sort_values(["ranking_score", "review_count"], ascending=False).head(top_k).reset_index(drop=True)

def compare_products(frame: pd.DataFrame, product_ids: list[int]) -> dict:
    ids = list(dict.fromkeys(int(x) for x in product_ids))
    if len(ids) < 2: raise ValueError("برای مقایسه حداقل دو شناسه محصول لازم است.")
    results = []
    for pid in ids:
        g = frame[frame.product_id == pid]
        if g.empty: raise ValueError(f"محصول با شناسه {pid} در داده وجود ندارد.")
        s = product_stats(frame, pid)
        row = {"product_id": pid, **s}
        for c in ["title_fa", "Brand", "Category1", "Price"]:
            if c in g: row[c] = g[c].dropna().iloc[0] if g[c].notna().any() else None
        row["top_positive_themes"] = theme_summary(g, "advantages", 3)[["theme", "review_count", "review_ids"]].to_dict("records")
        row["top_complaints"] = theme_summary(g, "disadvantages", 3)[["theme", "review_count", "review_ids"]].to_dict("records")
        results.append(row)
    # Recommendation rate is descriptive and only comparable with its sample size.
    ranked = sorted(results, key=lambda x: (-1 if x["recommendation_rate"] is None else x["recommendation_rate"], x["review_count"]), reverse=True)
    return {"products": results, "descriptive_leader_product_id": ranked[0]["product_id"],
            "basis": "رتبه‌بندی توصیفی بر اساس نرخ پیشنهاد خرید؛ اندازه نمونه و تعداد نظرهای نامشخص را هم بررسی کنید.",
            "not_a_causal_claim": True}
