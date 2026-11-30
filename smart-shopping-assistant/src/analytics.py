
"""Review-level and category-level descriptive analytics."""

from __future__ import annotations

from collections import Counter, defaultdict
from difflib import get_close_matches

import pandas as pd

from .data import normalize_fa, PLACEHOLDERS, THEME_RULES


# 1. Persian and English category aliases
CATEGORY_ALIASES = {
    "mobile_phone": [
        "موبایل",
        "گوشی",
        "گوشی موبایل",
        "تلفن همراه",
        "گوشی هوشمند",
        "گوشی تلفن همراه",
        "mobile",
        "mobile phone",
        "smartphone",
        "smart phone",
        "cell phone",
        "cellphone",
    ],

    "laptop": [
        "لپ تاپ",
        "لپتاپ",
        "نوت بوک",
        "نوتبوک",
        "کامپیوتر همراه",
        "laptop",
        "notebook",
    ],

    "tablet": [
        "تبلت",
        "tablet",
        "ipad",
    ],

    "television": [
        "تلویزیون",
        "تلویزیون هوشمند",
        "ال ای دی",
        "tv",
        "television",
        "smart tv",
    ],

    "headphones": [
        "هدفون",
        "هدست",
        "هندزفری",
        "ایرفون",
        "headphone",
        "headphones",
        "headset",
        "earphone",
        "earphones",
        "earbuds",
    ],

    "refrigerator": [
        "یخچال",
        "یخچال فریزر",
        "فریزر",
        "refrigerator",
        "fridge",
        "freezer",
    ],

    "washing_machine": [
        "ماشین لباسشویی",
        "لباسشویی",
        "washing machine",
        "washer",
    ],

    "camera": [
        "دوربین",
        "دوربین عکاسی",
        "camera",
        "digital camera",
    ],

    "smartwatch": [
        "ساعت هوشمند",
        "مچ بند هوشمند",
        "smartwatch",
        "smart watch",
        "fitness band",
    ],

    "speaker": [
        "اسپیکر",
        "بلندگو",
        "speaker",
        "speakers",
    ],
}


# These are related categories, but not necessarily mobile phones.
# We exclude them only when actual phone categories are also found.
CATEGORY_EXCLUSIONS = {
    "mobile_phone": [
        "آموزش",
        "تعمیرات",
        "لوازم جانبی",
        "قاب",
        "گلس",
        "محافظ صفحه",
    ]
}


# 2. Text normalization
def _normalize(value):
    """Safely normalize Persian/English text."""

    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return normalize_fa(str(value)).strip()


def _get_category_concept(query):
    """Find the alias family corresponding to a user query."""

    normalized_query = _normalize(query)

    for concept, aliases in CATEGORY_ALIASES.items():

        normalized_aliases = {
            _normalize(alias)
            for alias in aliases
        }

        if normalized_query in normalized_aliases:
            return concept

    return None


def _get_aliases(query):
    """Return aliases belonging to the exact matching category family."""

    normalized_query = _normalize(query)

    concept = _get_category_concept(normalized_query)

    if concept is None:
        return {normalized_query} if normalized_query else set()

    return {
        _normalize(alias)
        for alias in CATEGORY_ALIASES[concept]
        if _normalize(alias)
    }


# 3. Category resolution
def resolve_category_matches(
    frame: pd.DataFrame,
    query: str,
    category_cols=("Category1", "Category2"),
):
    """
    Resolve a category name against the real dataset values.

    Search order:
        1. Exact normalized match
        2. Persian/English alias match
        3. Phrase containment
        4. Conservative fuzzy matching

    Both Category1 and Category2 are checked.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("نام دسته‌بندی خالی است.")

    available_cols = [
        column
        for column in category_cols
        if column in frame.columns
    ]

    if not available_cols:
        raise ValueError(
            "اطلاعات دسته‌بندی موجود نیست؛ فایل محصولات باید ستون Category1 یا Category2 را فراهم کند."
        )

    normalized_query = _normalize(query)

    # Collect actual categories from the dataset.
    catalog_values = []

    for column in available_cols:

        values = (
            frame[column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        for original_value in values:

            normalized_value = _normalize(original_value)

            if normalized_value:
                catalog_values.append(
                    (column, original_value, normalized_value)
                )

    if not catalog_values:
        raise ValueError(
            "هیچ مقدار معتبری در ستون‌های دسته‌بندی وجود ندارد."
        )

    matched = []
    match_type = None

    # Step 1: Exact match
    matched = [
        item
        for item in catalog_values
        if item[2] == normalized_query
    ]

    if matched:
        match_type = "exact"

    # Step 2: Alias match
    if not matched:

        aliases = _get_aliases(query)

        matched = [
            item
            for item in catalog_values
            if item[2] in aliases
        ]

        if matched:
            match_type = "alias_exact"

    # Step 3: Phrase matching
    if not matched:

        aliases = _get_aliases(query)

        usable_aliases = [
            alias
            for alias in aliases
            if len(alias) >= 4
        ]

        matched = [
            item
            for item in catalog_values
            if any(
                alias in item[2] or item[2] in alias
                for alias in usable_aliases
            )
        ]

        if matched:
            match_type = "alias_phrase"

    # Step 4: Exclude unrelated subcategories if possible
    concept = _get_category_concept(query)

    if matched and concept in CATEGORY_EXCLUSIONS:

        exclusions = [
            _normalize(value)
            for value in CATEGORY_EXCLUSIONS[concept]
        ]

        filtered_matches = [
            item
            for item in matched
            if not any(
                exclusion in item[2]
                for exclusion in exclusions
            )
        ]

        if filtered_matches:
            matched = filtered_matches

    # Step 5: Fuzzy matching
    if not matched:

        unique_names = list(
            dict.fromkeys(
                item[2]
                for item in catalog_values
            )
        )

        close_names = set(
            get_close_matches(
                normalized_query,
                unique_names,
                n=5,
                cutoff=0.82,
            )
        )

        matched = [
            item
            for item in catalog_values
            if item[2] in close_names
        ]

        if matched:
            match_type = "fuzzy"

    # Step 6: No match
    if not matched:

        unique_names = list(
            dict.fromkeys(
                item[2]
                for item in catalog_values
            )
        )

        suggestions = get_close_matches(
            normalized_query,
            unique_names,
            n=5,
            cutoff=0.40,
        )

        readable_suggestions = []

        for suggestion in suggestions:

            original = next(
                (
                    value
                    for _, value, normalized in catalog_values
                    if normalized == suggestion
                ),
                suggestion,
            )

            readable_suggestions.append(original)

        suggestion_text = (
            "، ".join(readable_suggestions)
            if readable_suggestions
            else "مورد مشابهی پیدا نشد"
        )

        raise ValueError(
            f"دسته «{query}» در دیتاست پیدا نشد. "
            f"دسته‌های نزدیک: {suggestion_text}"
        )

    # Step 7: Create DataFrame mask
    row_mask = pd.Series(
        False,
        index=frame.index,
    )

    for column in available_cols:

        matched_values = {
            original_value
            for matched_column, original_value, _
            in matched
            if matched_column == column
        }

        if matched_values:

            row_mask |= (
                frame[column]
                .astype(str)
                .isin(matched_values)
            )

    subset = frame.loc[row_mask].copy()

    metadata = {
        "query": query,

        "matched_categories": sorted({
            original_value
            for _, original_value, _
            in matched
        }),

        "matched_columns": sorted({
            column
            for column, _, _
            in matched
        }),

        "match_type": match_type,

        "matched_review_count": (
            int(subset["id"].nunique())
            if "id" in subset.columns
            else len(subset)
        ),
    }

    return subset, metadata


# 4. Review phrase processing
def _valid_kind(kind: str) -> str:

    if kind not in {"advantages", "disadvantages"}:
        raise ValueError(
            "kind باید advantages یا disadvantages باشد."
        )

    return kind


def is_placeholder_phrase(phrase) -> bool:

    normalized_phrase = _normalize(phrase)

    return (
        normalized_phrase in PLACEHOLDERS
        or (
            "ندیدم" in normalized_phrase
            and not any(
                word in normalized_phrase
                for word in [
                    "کیفیت پایین",
                    "خراب",
                    "ضعیف",
                ]
            )
        )
    )


def _phrase_counts(
    frame: pd.DataFrame,
    kind: str,
) -> pd.DataFrame:

    kind = _valid_kind(kind)

    column = f"{kind}_list"

    if column not in frame.columns:
        raise ValueError(
            f"ستون {column} در دیتاست وجود ندارد."
        )

    if "id" not in frame.columns:
        raise ValueError(
            "ستون id در دیتاست وجود ندارد."
        )

    counts = Counter()
    review_ids = defaultdict(list)
    display_text = {}

    for _, row in frame.iterrows():

        phrases = row[column]

        if phrases is None:
            continue

        if isinstance(phrases, str):
            phrases = [phrases]

        if not isinstance(phrases, (list, tuple, set)):
            continue

        seen_in_review = set()

        for phrase in phrases:

            normalized_phrase = _normalize(phrase)

            if not normalized_phrase:
                continue

            if is_placeholder_phrase(phrase):
                continue

            if normalized_phrase in seen_in_review:
                continue

            seen_in_review.add(normalized_phrase)

            counts[normalized_phrase] += 1

            review_ids[normalized_phrase].append(
                int(row["id"])
            )

            display_text.setdefault(
                normalized_phrase,
                str(phrase).strip(),
            )

    rows = []

    for phrase, count in counts.most_common():

        rows.append({
            "phrase": display_text[phrase],
            "count": count,
            "review_ids": review_ids[phrase],
        })

    return pd.DataFrame(
        rows,
        columns=[
            "phrase",
            "count",
            "review_ids",
        ],
    )


# 5. Theme classification
def classify_theme(phrase: str) -> str:

    normalized_text = _normalize(phrase)

    for theme, keywords in THEME_RULES.items():

        if any(
            _normalize(keyword) in normalized_text
            for keyword in keywords
        ):
            return theme

    return "سایر / نیازمند بررسی"


def theme_summary(
    frame: pd.DataFrame,
    kind="disadvantages",
    top_n=10,
    grouped=True,
) -> pd.DataFrame:

    if top_n < 1:
        raise ValueError("top_n باید حداقل ۱ باشد.")

    phrases = _phrase_counts(frame, kind)

    grouped_columns = [
        "theme",
        "review_count",
        "share_of_reviews",
        "phrases",
        "review_ids",
    ]

    if phrases.empty:

        columns = (
            grouped_columns
            if grouped
            else ["phrase", "count", "review_ids"]
        )

        return pd.DataFrame(columns=columns)

    if not grouped:
        return phrases.head(top_n).reset_index(drop=True)

    phrases["theme"] = phrases["phrase"].map(classify_theme)

    denominator = max(
        1,
        frame["id"].nunique(),
    )

    rows = []

    for theme, group in phrases.groupby(
        "theme",
        sort=False,
    ):

        unique_ids = sorted({
            review_id
            for ids in group["review_ids"]
            for review_id in ids
        })

        rows.append({
            "theme": theme,

            "review_count": len(unique_ids),

            "share_of_reviews": (
                len(unique_ids) / denominator * 100
            ),

            "phrases": (
                group
                .sort_values("count", ascending=False)
                ["phrase"]
                .head(5)
                .tolist()
            ),

            "review_ids": unique_ids,
        })

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["review_count", "theme"],
            ascending=[False, True],
        )
        .head(top_n)
        .reset_index(drop=True)
    )


# 6. General statistics
def _stats(frame: pd.DataFrame) -> dict:

    if frame.empty:

        return {
            "review_count": 0,
            "average_rating": None,
            "recommended_count": 0,
            "not_recommended_count": 0,
            "recommendation_rate": None,
        }

    required_columns = [
        "recommendation_normalized",
        "id",
    ]

    for column in required_columns:

        if column not in frame.columns:
            raise ValueError(
                f"ستون {column} در دیتاست وجود ندارد."
            )

    recommendation = frame["recommendation_normalized"]

    recommended = int(
        (recommendation == "recommended").sum()
    )

    not_recommended = int(
        (recommendation == "not_recommended").sum()
    )

    decided = recommended + not_recommended

    average_rating = None

    if (
        "rate" in frame.columns
        and frame["rate"].notna().any()
    ):

        average_rating = float(
            frame["rate"].mean()
        )

    return {
        "review_count": int(frame["id"].nunique()),

        "average_rating": average_rating,

        "recommended_count": recommended,

        "not_recommended_count": not_recommended,

        "recommendation_rate": (
            recommended / decided * 100
            if decided
            else None
        ),
    }



# 7. Product statistics
def product_stats(
    frame: pd.DataFrame,
    product_id,
) -> dict:

    if "product_id" not in frame.columns:
        raise ValueError(
            "ستون product_id در دیتاست وجود ندارد."
        )

    try:
        product_id = int(product_id)

    except (TypeError, ValueError):
        raise ValueError(
            "شناسه محصول باید عددی باشد."
        )

    subset = frame[
        frame["product_id"] == product_id
    ]

    if subset.empty:
        raise ValueError(
            f"محصول با شناسه {product_id} در داده وجود ندارد."
        )

    return {
        "product_id": product_id,
        **_stats(subset),
        "review_ids": (
            subset["id"].astype(int).tolist()
        ),
    }


# 8. Low recommendation products
def low_recommendation_products(
    frame: pd.DataFrame,
    min_reviews=5,
    top_n=20,
) -> pd.DataFrame:

    if min_reviews < 1 or top_n < 1:
        raise ValueError(
            "min_reviews و top_n باید حداقل ۱ باشند."
        )

    if "product_id" not in frame.columns:
        raise ValueError(
            "ستون product_id در دیتاست وجود ندارد."
        )

    rows = []

    for product_id, group in frame.groupby(
        "product_id",
        dropna=True,
    ):

        stats = _stats(group)

        if (
            stats["review_count"] < min_reviews
            or stats["recommendation_rate"] is None
        ):
            continue

        row = {
            "product_id": int(product_id),
            **stats,
            "review_ids": (
                group["id"].astype(int).tolist()
            ),
        }

        for column in [
            "title_fa",
            "Category1",
            "Category2",
            "Brand",
            "Price",
        ]:

            if column in group.columns:

                values = group[column].dropna()

                row[column] = (
                    values.iloc[0]
                    if not values.empty
                    else None
                )

        rows.append(row)

    if not rows:

        return pd.DataFrame(
            columns=[
                "product_id",
                "review_count",
                "recommendation_rate",
            ]
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["recommendation_rate", "review_count"],
            ascending=[True, False],
        )
        .head(top_n)
        .reset_index(drop=True)
    )


# 9. Category overview
def category_overview(
    frame: pd.DataFrame,
    category=None,
    category_col="Category1",
    min_reviews=1,
) -> dict:

    if category is None:

        subset = frame.copy()

        resolution = {
            "query": None,

            "matched_categories": [],

            "matched_columns": [
                column
                for column in ["Category1", "Category2"]
                if column in frame.columns
            ],

            "match_type": "all_categories",
        }

    else:

        subset, resolution = resolve_category_matches(
            frame,
            str(category),
        )

    if subset.empty:
        raise ValueError(
            f"برای دسته {category!r} داده‌ای پیدا نشد."
        )

    return {
        "category": (
            category
            if category is not None
            else "همه دسته‌ها"
        ),

        "category_resolution": resolution,

        "category_column": ", ".join(
            resolution["matched_columns"]
        ),

        **_stats(subset),

        "complaints": theme_summary(
            subset,
            kind="disadvantages",
            top_n=10,
        ),

        "positive_themes": theme_summary(
            subset,
            kind="advantages",
            top_n=10,
        ),

        "low_recommendation_products": (
            low_recommendation_products(
                subset,
                min_reviews=min_reviews,
            )
        ),

        "review_ids": (
            subset["id"].astype(int).tolist()
            if "id" in subset.columns
            else []
        ),
    }


# 10. Brand comparison
def brand_comparison(
    frame: pd.DataFrame,
    category=None,
    category_col="Category1",
    min_reviews=5,
) -> pd.DataFrame:

    if "Brand" not in frame.columns:
        raise ValueError(
            "ستون Brand در داده وجود ندارد. "
            "مطمئن شو اطلاعات محصولات به نظرات متصل شده‌اند."
        )

    if min_reviews < 1:
        raise ValueError(
            "min_reviews باید حداقل ۱ باشد."
        )

    subset = frame.copy()

    if category is not None:

        subset, _ = resolve_category_matches(
            subset,
            str(category),
        )

    rows = []

    for brand, group in subset.groupby(
        "Brand",
        dropna=True,
    ):

        stats = _stats(group)

        if stats["review_count"] < min_reviews:
            continue

        complaints = theme_summary(
            group,
            kind="disadvantages",
            top_n=3,
        )

        rows.append({
            "brand": str(brand),

            **stats,

            "top_complaints": (
                complaints["theme"].tolist()
                if not complaints.empty
                else []
            ),

            "review_ids": (
                group["id"].astype(int).tolist()
            ),
        })

    if not rows:

        return pd.DataFrame(
            columns=[
                "brand",
                "review_count",
                "recommendation_rate",
            ]
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            "review_count",
            ascending=False,
        )
        .reset_index(drop=True)
    )
