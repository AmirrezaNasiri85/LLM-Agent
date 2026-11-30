
"""Tool-calling shopping assistant for Digikala data."""

from __future__ import annotations

import json
import math
import time

import pandas as pd

from .analytics import (
    product_stats,
    category_overview,
    brand_comparison,
)

from .discovery import (
    answer_product_question,
    compare_products,
)

from .llm_client import get_llm_client
from .query_understanding import semantic_product_search, _product_catalog
from .review_store import ReviewStore



AGENT_SYSTEM_PROMPT = """
تو یک دستیار هوشمند خرید و تحلیل داده‌های دیجی‌کالا هستی.
هدف تو پاسخ سریع، دقیق و مبتنی بر داده واقعی است.

=== قوانین سرعت و تعداد فراخوانی ===
- تا حد امکان در یک دور ابزار مناسب را صدا بزن و در دور بعد جواب نهایی بده.
- بعد از دریافت نتیجه جست‌وجو، معمولاً نیازی به ابزار دیگر نیست؛ مستقیم پاسخ نهایی بنویس.
- ابزارهای غیرضروری را صدا نزن. بیش از دو ابزار برای یک درخواست ساده استفاده نکن.

=== انتخاب ابزار ===
1. پیدا کردن یا پیشنهاد محصول → فقط semantic_search_products
2. سؤال درباره مزایا/معایب/تجربه یک محصول مشخص (با شناسه) → ask_product_question
3. آمار یک محصول مشخص → get_product_stats
4. مقایسه چند محصول (با شناسه) → compare_products
5. تحلیل دسته یا برند فقط وقتی کاربر صریحاً بخواهد → analyze_category یا compare_brands
6. فهرست دسته‌ها/برندها فقط وقتی صریحاً بخواهد → list_catalog_options

=== استخراج مفهوم برای جست‌وجو ===
قبل از صدا زدن semantic_search_products این فیلدها را پر کن:
- product_type: نوع اصلی محصول (مثال: گوشی موبایل، کیف زنانه)
- product_synonyms: مترادف‌های همان خانواده (گوشی → موبایل، تلفن همراه)
- brand, use_case, features, keywords, excluded_terms
- budget_min / budget_max و price_unit (toman یا rial)

مثال‌های درست:
- «کیف روزمره» → product_type=کیف ، use_case=["روزمره"]  (نه کفش)
- «گوشی سامسونگ تا ۱۵ میلیون» → product_type=گوشی موبایل ، brand=سامسونگ ، budget_max=15000000 ، price_unit=toman

=== قوانین داده و پاسخ ===
- فقط از خروجی ابزارها و داده‌های واقعی استفاده کن. هیچ قیمت یا ویژگی‌ای را حدس نزن.
- محصولات نامرتبط پیشنهاد نده. اگر چیزی پیدا نشد صادقانه بگو.
- پاسخ فارسی، مختصر، طبیعی و بدون اغراق باشد.
- هنگام ذکر تجربه کاربران، در صورت وجود شناسه نظر را بیاور.
- خطاهای داخلی ابزار را به کاربر نشان نده.
"""



def _json_safe(value):
    """Convert pandas and Python objects into JSON-compatible values."""

    if value is None:
        return None

    if value is pd.NA:
        return None

    if isinstance(value, pd.DataFrame):

        records = value.to_dict(
            orient="records"
        )

        return [
            _json_safe(record)
            for record in records
        ]

    if isinstance(value, pd.Series):

        return _json_safe(
            value.to_dict()
        )

    if isinstance(value, dict):

        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):

        return [
            _json_safe(item)
            for item in value
        ]

    if hasattr(value, "item"):

        try:
            return _json_safe(
                value.item()
            )

        except (ValueError, TypeError):
            pass

    if isinstance(value, float):

        if math.isnan(value) or math.isinf(value):
            return None

    if hasattr(value, "isoformat"):

        try:
            return value.isoformat()

        except (ValueError, TypeError):
            pass

    return value


def _trim_tool_result(result, max_items=8, max_chars=6000):
    """کوچک کردن خروجی ابزارها تا زمینه مدل سبک و سریع بماند."""
    if result is None:
        return None

    if isinstance(result, list):
        trimmed = result[:max_items]
        return _json_safe(trimmed)

    if isinstance(result, dict):
        out = {}
        for key, value in result.items():
            if isinstance(value, list) and len(value) > max_items:
                out[key] = value[:max_items]
            else:
                out[key] = value
        # اگر هنوز خیلی بزرگ است، رشته را کوتاه می‌کنیم
        text = json.dumps(out, ensure_ascii=False, default=str)
        if len(text) > max_chars:
            # فقط کلیدهای مهم را نگه دار
            keep_keys = [
                "product_id", "title_fa", "Brand", "Price",
                "average_review_rating", "review_count",
                "recommendation_rate", "semantic_score",
                "ranking_score", "products", "summary",
            ]
            slim = {k: out[k] for k in keep_keys if k in out}
            if not slim:
                slim = out
            return _json_safe(slim)
        return _json_safe(out)

    return _json_safe(result)


TOOLS = [    
    {
        "type": "function",
        "function": {
            "name": "semantic_search_products",
            "description": (
                "ابزار اصلی جست‌وجوی هوشمند محصولات. "
                "ابتدا منظور کاربر را استخراج کن و سپس اطلاعات زیر را ساختارمند بفرست. "
                "product_type نوع اصلی کالا است، product_synonyms مترادف‌های همان خانواده کالا هستند، "
                "use_case کاربرد محصول و features ویژگی‌های درخواستی هستند. "
                "هرگز یک خانواده محصول متفاوت را جایگزین محصول درخواستی نکن. "
                "مثلاً برای کیف روزمره، کفش پیشنهاد نده."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "original_query": {
                        "type": "string"
                    },
                    "product_type": {
                        "type": ["string", "null"]
                    },
                    "product_synonyms": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "brand": {
                        "type": ["string", "null"]
                    },
                    "use_case": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "features": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "excluded_terms": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "budget_min": {
                        "type": ["number", "null"]
                    },
                    "budget_max": {
                        "type": ["number", "null"]
                    },
                    "price_unit": {
                        "type": "string",
                        "enum": ["toman", "rial", "unknown"]
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20
                    }
                },
                "required": [
                    "original_query",
                    "product_type",
                    "product_synonyms",
                    "brand",
                    "use_case",
                    "features",
                    "keywords",
                    "excluded_terms",
                    "budget_min",
                    "budget_max",
                    "price_unit",
                    "top_k"
                ],
                "additionalProperties": False
            }
        }
    },



    {
        "type": "function",

        "function": {
            "name": "get_product_stats",

            "description": (
                "دریافت آمار واقعی یک محصول با استفاده از product_id."
            ),

            "parameters": {
                "type": "object",

                "properties": {
                    "product_id": {
                        "type": "integer",
                    },
                },

                "required": ["product_id"],

                "additionalProperties": False,
            },
        },
    },


    {
        "type": "function",

        "function": {
            "name": "ask_product_question",

            "description": (
                "تحلیل نظرات کاربران درباره یک محصول مشخص. "
                "برای سؤال درباره مزایا، معایب و تجربه خریداران استفاده کن."
            ),

            "parameters": {
                "type": "object",

                "properties": {

                    "product_id": {
                        "type": "integer",
                    },

                    "question": {
                        "type": "string",
                    },

                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                    },
                },

                "required": [
                    "product_id",
                    "question",
                ],

                "additionalProperties": False,
            },
        },
    },


    {
        "type": "function",

        "function": {
            "name": "compare_products",

            "description": (
                "مقایسه دو یا چند محصول بر اساس شناسه واقعی آن‌ها."
            ),

            "parameters": {
                "type": "object",

                "properties": {

                    "product_ids": {
                        "type": "array",

                        "items": {
                            "type": "integer",
                        },

                        "minItems": 2,
                        "maxItems": 10,
                    },
                },

                "required": ["product_ids"],

                "additionalProperties": False,
            },
        },
    },


    {
        "type": "function",

        "function": {
            "name": "analyze_category",

            "description": (
                "فقط برای درخواست صریح تحلیل آماری/تحلیلی نظرات یک دسته‌بندی استفاده کن؛ نه برای جست‌وجوی محصول یا پیشنهاد خرید. "
                "ابزار هر دو ستون Category1 و Category2 را بررسی می‌کند."
            ),

            "parameters": {
                "type": "object",

                "properties": {

                    "category": {
                        "type": ["string", "null"],
                    },

                    "min_reviews": {
                        "type": "integer",
                        "minimum": 1,
                    },
                },

                "required": [],

                "additionalProperties": False,
            },
        },
    },


    {
        "type": "function",

        "function": {
            "name": "compare_brands",

            "description": (
                "مقایسه عملکرد برندها بر اساس نظرات کاربران. "
                "می‌توان مقایسه را به یک دسته محدود کرد."
            ),

            "parameters": {
                "type": "object",

                "properties": {

                    "category": {
                        "type": ["string", "null"],
                    },

                    "min_reviews": {
                        "type": "integer",
                        "minimum": 1,
                    },
                },

                "required": [],

                "additionalProperties": False,
            },
        },
    },


    {
        "type": "function",

        "function": {
            "name": "list_catalog_options",

            "description": (
                "فقط وقتی کاربر صریحاً فهرست دسته‌بندی‌ها یا برندهای موجود در دیتاست را می‌خواهد، این گزینه‌ها را نمایش بده. "
                "برای جست‌وجوی محصول از search_products استفاده کن."
            ),

            "parameters": {
                "type": "object",

                "properties": {

                    "kind": {
                        "type": "string",

                        "enum": [
                            "categories",
                            "brands",
                            "both",
                        ],
                    },
                },

                "required": ["kind"],

                "additionalProperties": False,
            },
        },
    },
]


def _read_tool_call(call):
    """Read tool call information from an SDK object or dictionary."""

    if isinstance(call, dict):

        function = call.get("function") or {}

        name = function.get("name")

        call_id = call.get("id")

        arguments = function.get(
            "arguments",
            "{}",
        )

    else:

        function = getattr(
            call,
            "function",
            None,
        )

        name = getattr(
            function,
            "name",
            None,
        )

        call_id = getattr(
            call,
            "id",
            None,
        )

        arguments = getattr(
            function,
            "arguments",
            "{}",
        )

    if not name:
        raise ValueError(
            "نام ابزار در tool call وجود ندارد."
        )

    if not call_id:
        raise ValueError(
            "شناسه tool call وجود ندارد."
        )

    if isinstance(arguments, dict):

        parsed_arguments = arguments

    else:

        parsed_arguments = json.loads(
            arguments or "{}"
        )

    if not isinstance(parsed_arguments, dict):
        raise ValueError(
            "آرگومان‌های ابزار باید یک JSON object باشند."
        )

    return name, call_id, parsed_arguments


def _message_to_dict(message):
    """Convert an SDK message into a dictionary."""

    if isinstance(message, dict):
        return message

    if hasattr(message, "model_dump"):

        return message.model_dump(
            exclude_none=True
        )

    if hasattr(message, "dict"):

        try:
            return message.dict(
                exclude_none=True
            )

        except TypeError:
            return message.dict()

    return {
        "role": "assistant",
        "content": getattr(
            message,
            "content",
            None,
        ),
    }


class ShoppingAgent:
    """Tool-calling shopping assistant."""

    def __init__(
        self,
        frame: pd.DataFrame,
        client=None,
        model=None,
        max_tool_rounds=1,
        products: pd.DataFrame | None = None,
    ):

        if frame is None:
            raise ValueError(
                "ابتدا فایل نظرات را با ReviewStore یا prepare_data بارگذاری کنید."
            )

        self.review_store = frame if isinstance(frame, ReviewStore) else None
        self.frame = None if self.review_store is not None else frame
        if self.review_store is None and self.frame.empty:
            raise ValueError(
                "دیتاست نظرات خالی است؛ ابتدا فایل نظرات را بارگذاری کنید."
            )

        # Build the complete product catalog once. Review aggregates come from
        # SQLite for the disk-backed path, avoiding a 6.1M-row RAM DataFrame.
        if self.review_store is not None:
            review_stats = self.review_store.product_review_stats()
            self._product_catalog = _product_catalog(
                None, products=products, review_stats=review_stats
            )
        else:
            self._product_catalog = _product_catalog(self.frame, products=products)
        searchable_columns = [
            c for c in ["title_fa", "Category1", "Category2", "Brand"]
            if c in self._product_catalog.columns
        ]
        from .query_understanding import _catalog_search_text
        self._product_catalog["_search_text"] = _catalog_search_text(
            self._product_catalog, searchable_columns
        )

        self.client = (
            client
            if client is not None
            else get_llm_client(required=True)
        )

        self.model = model

        # پیش‌فرض ۳ دور برای سرعت بالاتر (قبلاً ۶ بود)
        self.max_tool_rounds = max(
            1,
            min(int(max_tool_rounds), 6),
        )

        self.tool_history = []


    def _reviews_with_catalog_metadata(self, category=None, product_ids=None) -> pd.DataFrame:
        """Fetch only selected review rows and attach product metadata on demand."""
        from .analytics import resolve_category_matches

        catalog = self._product_catalog
        if product_ids is None:
            if category is not None:
                matched_catalog, _ = resolve_category_matches(catalog, str(category))
                product_ids = matched_catalog["product_id"].dropna().unique()
            elif self.review_store is not None:
                raise ValueError("برای تحلیل روی فایل بزرگ، لطفاً نام دسته‌بندی را مشخص کن.")

        if self.review_store is not None:
            if product_ids is None:
                product_ids = catalog["product_id"].dropna().unique()
            reviews = self.review_store.get_reviews_for_product_ids(product_ids)
        elif product_ids is not None:
            reviews = self.frame[self.frame["product_id"].isin(product_ids)].copy()
        elif category is not None:
            matched_catalog, _ = resolve_category_matches(catalog, str(category))
            ids = matched_catalog["product_id"].dropna().unique()
            reviews = self.frame[self.frame["product_id"].isin(ids)].copy()
        else:
            reviews = self.frame.copy()

        metadata_columns = [
            c for c in ["product_id", "title_fa", "Category1", "Category2", "Brand", "Price"]
            if c in catalog.columns
        ]
        if not metadata_columns:
            raise ValueError("اطلاعات دسته‌بندی و برند در کاتالوگ محصولات موجود نیست.")
        return reviews.merge(
            catalog[metadata_columns].drop_duplicates("product_id"),
            on="product_id", how="left", validate="many_to_one"
        )

    def _dispatch(self, name: str, args: dict):
        """Execute the requested Python function."""

        if name in {"semantic_search_products", "search_products"}:

            intent = {
                "intent": "product_search",
                "product_type": args.get("product_type"),
                "product_synonyms": args.get("product_synonyms", []),
                "brand": args.get("brand"),
                "use_case": args.get("use_case", []),
                "features": args.get("features", []),
                "keywords": args.get("keywords", []),
                "excluded_terms": args.get("excluded_terms", []),
                "budget_min": args.get("budget_min"),
                "budget_max": args.get("budget_max"),
                "price_unit": args.get("price_unit", "unknown"),
                "original_query": args.get("original_query", ""),
                "needs_clarification": False,
            }

            result = semantic_product_search(
                frame=self.frame,
                intent=intent,
                top_k=args.get("top_k", 8),
                catalog=self._product_catalog,
            )

        elif name == "get_product_stats":

            product_id = int(args["product_id"])
            if self.review_store is not None:
                try:
                    result = self.review_store.get_product_stats(product_id)
                except ValueError:
                    known = self._product_catalog[self._product_catalog.product_id == product_id]
                    if known.empty:
                        raise
                    result = {
                        "product_id": product_id, "review_count": 0,
                        "average_rating": None, "recommended_count": 0,
                        "not_recommended_count": 0, "recommendation_rate": None,
                        "review_ids": [],
                    }
            else:
                result = product_stats(self.frame, product_id)

        elif name == "ask_product_question":

            product_id = int(args["product_id"])
            if self.review_store is not None:
                try:
                    product_reviews = self.review_store.get_product_reviews(product_id)
                except ValueError:
                    known = self._product_catalog[self._product_catalog.product_id == product_id]
                    if known.empty:
                        raise
                    result = {
                        "product_id": product_id,
                        "question": args["question"],
                        "statistics": {
                            "review_count": 0, "average_rating": None,
                            "recommendation_rate": None,
                        },
                        "evidence": [],
                        "limitations": "برای این محصول در فایل نظرات هیچ دیدگاه ثبت‌شده‌ای وجود ندارد؛ بنابراین امکان تحلیل تجربه خریداران نیست.",
                    }
                else:
                    result = answer_product_question(
                        product_reviews, product_id, args["question"],
                        top_k=args.get("top_k", 8),
                    )
            else:
                result = answer_product_question(
                    self.frame, product_id, args["question"],
                    top_k=args.get("top_k", 8),
                )

        elif name == "compare_products":

            compare_frame = self._reviews_with_catalog_metadata(
                product_ids=args["product_ids"]
            )
            result = compare_products(
                compare_frame,
                args["product_ids"],
            )

        elif name == "analyze_category":

            category_reviews = self._reviews_with_catalog_metadata(
                category=args.get("category")
            )
            result = category_overview(
                category_reviews,
                category=None,
                min_reviews=args.get("min_reviews", 5),
            )

        elif name == "compare_brands":

            category_reviews = self._reviews_with_catalog_metadata(
                category=args.get("category")
            )
            result = brand_comparison(
                category_reviews,
                category=None,
                min_reviews=args.get("min_reviews", 5),
            )

        elif name == "list_catalog_options":

            kind = args["kind"]
            result = {}

            if kind in ("categories", "both"):

                category_values = []

                for column in ("Category1", "Category2"):

                    if column in self._product_catalog.columns:

                        values = (
                            self._product_catalog[column]
                            .dropna()
                            .astype(str)
                            .unique()
                            .tolist()
                        )

                        category_values.extend(values)

                result["categories"] = sorted(set(category_values))

            if kind in ("brands", "both"):

                if "Brand" in self._product_catalog.columns:

                    result["brands"] = sorted(
                        self._product_catalog["Brand"]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                else:

                    result["brands"] = []

        else:

            raise ValueError(f"ابزار ناشناخته است: {name}")

        return _json_safe(result)


    def _chat(
        self,
        messages,
        tool_choice="auto",
        max_tokens=1200,
    ):
        # برای دورهای میانی توکن کمتر می‌گیریم تا سریع‌تر باشد
        return self.client.chat_with_tools(
            messages,
            tools=TOOLS,
            model=self.model,
            temperature=0.1,
            max_tokens=max_tokens,
            tool_choice=tool_choice,
        )

    def ask(
        self,
        user_query: str,
    ) -> dict:

        if (
            not isinstance(user_query, str)
            or not user_query.strip()
        ):

            raise ValueError(
                "متن سؤال کاربر خالی است."
            )

        messages = [

            {
                "role": "system",
                "content": AGENT_SYSTEM_PROMPT,
            },

            {
                "role": "user",
                "content": user_query.strip(),
            },
        ]

        self.tool_history = []
        total_started = time.perf_counter()
        llm_seconds = 0.0
        tool_seconds = 0.0

        for round_index in range(
            self.max_tool_rounds
        ):
            llm_started = time.perf_counter()
            # دورهای میانی با توکن کمتر → سرعت بالاتر
            response = self._chat(
                messages,
                tool_choice="auto",
                max_tokens=900,
            )
            llm_elapsed = time.perf_counter() - llm_started
            llm_seconds += llm_elapsed

            assistant_message = response["message"]

            assistant_payload = _message_to_dict(
                assistant_message
            )

            messages.append(
                assistant_payload
            )

            tool_calls = (
                assistant_payload.get("tool_calls")
                or []
            )

            if not tool_calls:

                return {

                    "answer": (
                        assistant_payload.get("content")
                        or ""
                    ),

                    "model": response.get(
                        "model",
                        self.model or getattr(
                            self.client,
                            "chat_model",
                            None,
                        ),
                    ),

                    "tool_calls": self.tool_history.copy(),

                    "rounds": round_index + 1,
                    "timing": {
                        "total_seconds": round(time.perf_counter() - total_started, 3),
                        "llm_seconds": round(llm_seconds, 3),
                        "tool_seconds": round(tool_seconds, 3),
                    },
                }

            for call in tool_calls:

                tool_name = "unknown"

                call_id = None

                arguments = {}

                try:

                    (
                        tool_name,
                        call_id,
                        arguments,
                    ) = _read_tool_call(call)

                    tool_started = time.perf_counter()
                    tool_result = self._dispatch(
                        tool_name,
                        arguments,
                    )
                    tool_elapsed = time.perf_counter() - tool_started
                    tool_seconds += tool_elapsed

                    # خروجی را کوچک می‌کنیم تا مدل سریع‌تر و متمرکزتر جواب بدهد
                    tool_payload = {
                        "ok": True,
                        "result": _trim_tool_result(tool_result),
                    }

                    self.tool_history.append({

                        "tool": tool_name,

                        "arguments": arguments,

                        "ok": True,
                        "seconds": round(tool_elapsed, 4),
                    })

                except Exception as error:

                    tool_payload = {

                        "ok": False,

                        "error": (
                            f"{type(error).__name__}: {error}"
                        ),
                    }

                    self.tool_history.append({

                        "tool": tool_name,

                        "arguments": arguments,

                        "ok": False,

                        "error": str(error),
                    })

                if call_id is None:

                    raise ValueError(
                        "شناسه tool call معتبر نیست. "
                        "امکان ادامه اجرای ابزار وجود ندارد."
                    )

                messages.append({

                    "role": "tool",

                    "tool_call_id": call_id,

                    "content": json.dumps(
                        tool_payload,
                        ensure_ascii=False,
                        default=str,
                    ),
                })

        messages.append({

            "role": "user",

            "content": (
                "با اطلاعاتی که تاکنون از ابزارها دریافت کرده‌ای "
                "پاسخ نهایی را ارائه بده. "
                "اگر اطلاعات کافی نیست، محدودیت را شفاف بیان کن."
            ),
        })

        llm_started = time.perf_counter()
        final_response = self._chat(
            messages,
            tool_choice="none",
            max_tokens=1400,
        )
        llm_seconds += time.perf_counter() - llm_started

        final_message = _message_to_dict(
            final_response["message"]
        )

        return {

            "answer": (
                final_message.get("content")
                or ""
            ),

            "model": final_response.get(
                "model",
                self.model,
            ),

            "tool_calls": self.tool_history.copy(),

            "rounds": self.max_tool_rounds,

            "max_rounds_reached": True,

            "timing": {
                "total_seconds": round(time.perf_counter() - total_started, 3),
                "llm_seconds": round(llm_seconds, 3),
                "tool_seconds": round(tool_seconds, 3),
            },
        }



def create_agent(
    frame: pd.DataFrame,
    client=None,
    model=None,
    max_tool_rounds=1,
    products: pd.DataFrame | None = None,
) -> ShoppingAgent:
    """ساخت دستیار با تنظیمات بهینه‌شده برای سرعت (پیش‌فرض ۳ دور)."""

    return ShoppingAgent(
        frame=frame,
        products=products,
        client=client,
        model=model,
        max_tool_rounds=max_tool_rounds,
    )
