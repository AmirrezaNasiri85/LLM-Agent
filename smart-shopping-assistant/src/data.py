"""Data validation and Persian-text normalization utilities."""
from __future__ import annotations
import ast
import re
import unicodedata
import numpy as np
import pandas as pd

REVIEW_REQUIRED = {"id", "product_id"}
OPTIONAL_REVIEW_TEXT = {"title", "body", "advantages", "disadvantages"}
PERSIAN_TRANSLATION = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه",
    **{chr(0x06F0 + i): str(i) for i in range(10)},
    **{chr(0x0660 + i): str(i) for i in range(10)},
})
THEME_RULES = {
    "باتری و شارژ": ["باتری", "شارژ", "شارژدهی", "شارژر"],
    "قیمت و ارزش خرید": ["قیمت", "گران", "ارزان", "ارزش خرید", "صرفه", "اقتصادی"],
    "بسته‌بندی و ارسال": ["بسته بندی", "بسته‌بندی", "ارسال", "پست", "جعبه", "بسته"],
    "اصالت و تطابق کالا": ["اصل", "تقلبی", "فیک", "اصالت", "مغایرت", "متفاوت با عکس", "کپی"],
    "اندازه و ابعاد": ["اندازه", "ابعاد", "کوچک", "بزرگ", "سایز", "جاگیر"],
    "طراحی و ظاهر": ["ظاهر", "زیبا", "طراحی", "رنگ", "قیافه", "شکل"],
    "صدا و نویز": ["صدا", "نویز", "صدای", "پر سر و صدا"],
    "راحتی استفاده": ["راحت", "راحتی", "کاربری", "سخت", "آسان"],
    "کیفیت ساخت و جنس": ["جنس", "متریال", "ساخت", "بدنه", "پلاستیک", "فلز"],
    "کیفیت و دوام": ["کیفیت", "دوام", "خراب", "خرابی", "شکست", "عمر", "مستهلک", "بادوام"],
    "عملکرد و کارایی": ["عملکرد", "کارایی", "قدرت", "سرعت", "ضعیف", "کار نمی", "عمل نمی"],
}
PLACEHOLDERS = {"", "ندارد", "نداشته", "نداشتم", "نداره", "ندیدم", "نداشت", "چیزی ندیدم", "موردی ندارد", "عیبی ندارد", "هیچ", "هیچی", "بدون عیب", "بدون"}

def normalize_fa(value) -> str:
    if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
        return ""
    text = unicodedata.normalize("NFKC", str(value).translate(PERSIAN_TRANSLATION)).lower()
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text).replace("\u200c", " ")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def normalize_fa_series(values: pd.Series) -> pd.Series:
    """Vectorized equivalent of normalize_fa for large catalog/review columns."""
    result = values.astype("string").fillna("")
    result = result.str.normalize("NFKC").str.translate(PERSIAN_TRANSLATION).str.lower()
    result = result.str.replace(r"[\u064B-\u065F\u0670]", "", regex=True)
    result = result.str.replace("\u200c", " ", regex=False)
    result = result.str.replace(r"[^\w\s]", " ", regex=True)
    result = result.str.replace(r"\s+", " ", regex=True).str.strip()
    return result

def parse_list_cell(value) -> list[str]:
    if value is None or (not isinstance(value, (list, tuple)) and pd.isna(value)):
        return []
    if isinstance(value, (list, tuple)):
        items = value
    else:
        raw = str(value).strip()
        if not raw or raw.lower() in {"nan", "none", "null"}:
            return []
        try:
            parsed = ast.literal_eval(raw)
            items = parsed if isinstance(parsed, (list, tuple)) else [parsed]
        except (ValueError, SyntaxError):
            items = [raw]
    return [re.sub(r"\s+", " ", str(x).replace("\\r", " ").replace("\n", " ")).strip()
            for x in items if str(x).strip()]

def normalize_recommendation(value) -> str:
    v = normalize_fa(value).replace(" ", "_")
    if v in {"recommended", "recommend", "yes", "1", "پیشنهاد_میکنم", "پیشنهاد_می_کنم", "پیشنهاد_میشود", "پیشنهاد_میکند"}:
        return "recommended"
    if v in {"not_recommended", "not-recommended", "no", "0", "پیشنهاد_نمیکنم", "پیشنهاد_نمی_کنم", "عدم_پیشنهاد", "پیشنهاد_نمی_شود"}:
        return "not_recommended"
    if v in {"no_idea", "no_opinion", "نظری_ندارم", "مطمئن_نیستم", "بی_نظر", "نظری_ندارد"}:
        return "no_idea"
    return "unknown"

def normalize_recommendation_series(values: pd.Series) -> pd.Series:
    """Vectorized recommendation-status normalization for multi-million-row CSVs."""
    normalized = normalize_fa_series(values).str.replace(" ", "_", regex=False)
    mapping = {
        "recommended": "recommended", "recommend": "recommended", "yes": "recommended", "1": "recommended",
        "پیشنهاد_میکنم": "recommended", "پیشنهاد_می_کنم": "recommended",
        "پیشنهاد_میشود": "recommended", "پیشنهاد_میکند": "recommended",
        "not_recommended": "not_recommended", "not-recommended": "not_recommended",
        "no": "not_recommended", "0": "not_recommended", "پیشنهاد_نمیکنم": "not_recommended",
        "پیشنهاد_نمی_کنم": "not_recommended", "عدم_پیشنهاد": "not_recommended",
        "پیشنهاد_نمی_شود": "not_recommended",
        "no_idea": "no_idea", "no_opinion": "no_idea", "نظری_ندارم": "no_idea",
        "مطمئن_نیستم": "no_idea", "بی_نظر": "no_idea", "نظری_ندارد": "no_idea",
    }
    return normalized.map(mapping).fillna("unknown")


def prepare_data(
    reviews: pd.DataFrame,
    products: pd.DataFrame | None = None,
    *,
    parse_lists: bool = True,
    build_search_text: bool = True,
    copy: bool = True,
) -> pd.DataFrame:
    """Validate reviews. Expensive text/list features can be deferred until a product is queried.

    ``products`` is optional for backward compatibility. For large catalogs, keep the
    product table separate and pass it to ``create_agent`` instead of repeating product
    metadata on every review row.
    """
    missing = REVIEW_REQUIRED - set(reviews.columns)
    if missing:
        raise ValueError(f"ستون‌های ضروری فایل نظرات موجود نیستند: {sorted(missing)}")
    df = reviews.copy() if copy else reviews
    for col in OPTIONAL_REVIEW_TEXT:
        if col not in df:
            df[col] = ""
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df["product_id"] = pd.to_numeric(df["product_id"], errors="coerce")
    df = df.dropna(subset=["id", "product_id"]).drop_duplicates("id", keep="first")
    df["id"] = df["id"].astype("int64")
    df["product_id"] = df["product_id"].astype("int64")
    if "rate" not in df:
        df["rate"] = np.nan
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df.loc[~df["rate"].between(0, 5), "rate"] = np.nan
    for col in OPTIONAL_REVIEW_TEXT:
        df[col] = df[col].fillna("").astype("string")
    if parse_lists:
        df["advantages_list"] = df["advantages"].apply(parse_list_cell)
        df["disadvantages_list"] = df["disadvantages"].apply(parse_list_cell)
        df["advantages_text"] = df["advantages_list"].apply(" ".join)
        df["disadvantages_text"] = df["disadvantages_list"].apply(" ".join)

    if build_search_text:
        advantages_text = df.get("advantages_text", df["advantages"].fillna("").astype(str))
        disadvantages_text = df.get("disadvantages_text", df["disadvantages"].fillna("").astype(str))
        df["search_text"] = (
            df["title"] + " " + df["body"] + " " +
            advantages_text.astype(str) + " " + disadvantages_text.astype(str)
        ).map(normalize_fa)
    if "recommendation_status" not in df:
        df["recommendation_status"] = ""
    df["recommendation_normalized"] = normalize_recommendation_series(df["recommendation_status"])
    if products is not None:
        if "id" not in products:
            raise ValueError("فایل محصولات باید ستون id داشته باشد.")
        p = products.copy()
        p["id"] = pd.to_numeric(p["id"], errors="coerce")
        p = p.dropna(subset=["id"]).drop_duplicates("id", keep="first").rename(columns={"id": "product_id"})
        useful = [c for c in ["product_id", "title_fa", "Category1", "Category2", "Brand", "Price", "Rate"] if c in p]
        # Avoid duplicate metadata columns if callers pass already-enriched reviews.
        df = df.drop(columns=[c for c in useful if c != "product_id" and c in df], errors="ignore")
        df = df.merge(p[useful], on="product_id", how="left", validate="many_to_one")
    return df.reset_index(drop=True)
