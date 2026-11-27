
"""Tool-calling shopping assistant for Digikala data."""

from __future__ import annotations

import json
import math

import pandas as pd

from .analytics import (
    product_stats,
    category_overview,
    brand_comparison,
)

from .discovery import (
    search_products,
    answer_product_question,
    compare_products,
)

from .llm_client import get_llm_client


AGENT_SYSTEM_PROMPT = """
تو یک دستیار هوشمند خرید و تحلیل داده‌های دیجی‌کالا هستی.

وظیفه تو پاسخ دادن به سؤالات کاربران با استفاده از داده‌های واقعی
محصولات و نظرات کاربران است.

تو به مجموعه‌ای از ابزارهای Python دسترسی داری.
هر زمان برای پاسخ دقیق به داده نیاز داشتی، ابزار مناسب را فراخوانی کن.

قوانین اصلی:

1. فقط بر اساس داده‌های واقعی و خروجی ابزارها پاسخ بده.
2. قیمت، مشخصات، تعداد نظرات و آمار را حدس نزن.
3. اگر شناسه محصول را نمی‌دانی، ابتدا search_products را اجرا کن.
4. برای مقایسه محصولات، شناسه واقعی حداقل دو محصول لازم است.
5. برای تحلیل دسته‌بندی، از analyze_category استفاده کن.
6. برای مقایسه برندها، از compare_brands استفاده کن.
7. برای سؤال درباره تجربه خریداران، از ask_product_question استفاده کن.

قوانین دسته‌بندی:

- نام دسته‌بندی ممکن است فارسی یا انگلیسی باشد.
- کاربر ممکن است از مترادف استفاده کند.
- مثال:
    گوشی موبایل
    موبایل
    گوشی
    تلفن همراه
    Mobile
    Smartphone
    Cell Phone

- این عبارت‌ها می‌توانند به یک مفهوم اشاره کنند.
- نام دسته‌بندی را خودسرانه تغییر نده.
- عبارت اصلی کاربر را به ابزار analyze_category ارسال کن.
- ابزار دسته‌بندی‌های واقعی موجود در Category1 و Category2 را بررسی می‌کند.
- اگر دسته پیدا نشد، از پیشنهادهای ابزار استفاده کن.
- اگر نتیجه مبهم بود، از کاربر سؤال روشن‌کننده بپرس.

قوانین پاسخ:

- پاسخ‌ها را فارسی بنویس.
- پاسخ‌ها ساختارمند و قابل فهم باشند.
- اگر تعداد نمونه‌ها کم است، این موضوع را بیان کن.
- اگر ابزار خطا داد، خطا را پنهان نکن.
- بین داده واقعی و برداشت خودت تفاوت قائل شو.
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



TOOLS = [

    {
        "type": "function",

        "function": {
            "name": "search_products",

            "description": (
                "جست‌وجوی محصولات در دیتاست دیجی‌کالا. "
                "برای یافتن محصول بر اساس نام، نوع، برند یا ویژگی استفاده کن."
            ),

            "parameters": {
                "type": "object",

                "properties": {

                    "query": {
                        "type": "string",
                        "description": "عبارت جست‌وجوی محصول",
                    },

                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                    },

                    "category": {
                        "type": ["string", "null"],
                    },

                    "brand": {
                        "type": ["string", "null"],
                    },

                    "min_price": {
                        "type": ["number", "null"],
                    },

                    "max_price": {
                        "type": ["number", "null"],
                    },

                    "min_rating": {
                        "type": ["number", "null"],
                    },

                    "min_recommendation_rate": {
                        "type": ["number", "null"],
                    },
                },

                "required": ["query"],

                "additionalProperties": False,
            },
        },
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
                "تحلیل نظرهای کاربران در یک دسته‌بندی مشخص یا کل دیتاست. "
                "نام دسته می‌تواند فارسی، انگلیسی یا مترادف باشد. "
                "عبارت کاربر را بدون تغییر ارسال کن. "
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
                "نمایش دسته‌بندی‌های واقعی موجود در Category1 و Category2 "
                "و همچنین برندهای موجود در دیتاست."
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
        max_tool_rounds=6,
    ):

        if frame is None or frame.empty:
            raise ValueError(
                "ابتدا دیتاست را بارگذاری و با prepare_data آماده کنید."
            )

        self.frame = frame

        self.client = (
            client
            if client is not None
            else get_llm_client(required=True)
        )

        self.model = model

        self.max_tool_rounds = max(
            1,
            min(int(max_tool_rounds), 12),
        )

        self.tool_history = []

    def _dispatch(
        self,
        name: str,
        args: dict,
    ):
        """Execute the requested Python function."""
   
        if name == "search_products":

            result = search_products(
                self.frame,

                query=args["query"],

                top_k=args.get("top_k", 8),

                category=args.get("category"),

                brand=args.get("brand"),

                min_price=args.get("min_price"),

                max_price=args.get("max_price"),

                min_rating=args.get("min_rating"),

                min_recommendation_rate=args.get(
                    "min_recommendation_rate"
                ),
            )

        elif name == "get_product_stats":

            result = product_stats(
                self.frame,
                args["product_id"],
            )

        elif name == "ask_product_question":

            result = answer_product_question(
                self.frame,

                args["product_id"],

                args["question"],

                top_k=args.get("top_k", 8),
            )

        elif name == "compare_products":

            result = compare_products(
                self.frame,
                args["product_ids"],
            )

        elif name == "analyze_category":

            result = category_overview(
                self.frame,

                category=args.get("category"),

                min_reviews=args.get(
                    "min_reviews",
                    5,
                ),
            )

        elif name == "compare_brands":

            result = brand_comparison(
                self.frame,

                category=args.get("category"),

                min_reviews=args.get(
                    "min_reviews",
                    5,
                ),
            )

        elif name == "list_catalog_options":

            kind = args["kind"]

            result = {}

            if kind in ("categories", "both"):

                category_values = []

                for column in (
                    "Category1",
                    "Category2",
                ):

                    if column in self.frame.columns:

                        values = (
                            self.frame[column]
                            .dropna()
                            .astype(str)
                            .unique()
                            .tolist()
                        )

                        category_values.extend(values)

                result["categories"] = sorted(
                    set(category_values)
                )

            if kind in ("brands", "both"):

                if "Brand" in self.frame.columns:

                    result["brands"] = sorted(
                        self.frame["Brand"]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                else:

                    result["brands"] = []

        else:

            raise ValueError(
                f"ابزار ناشناخته است: {name}"
            )

        return _json_safe(result)

    def _chat(
        self,
        messages,
        tool_choice="auto",
    ):

        return self.client.chat_with_tools(
            messages,

            tools=TOOLS,

            model=self.model,

            temperature=0.1,

            max_tokens=1800,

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

        for round_index in range(
            self.max_tool_rounds
        ):

            response = self._chat(
                messages,
                tool_choice="auto",
            )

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

                    tool_result = self._dispatch(
                        tool_name,
                        arguments,
                    )

                    tool_payload = {
                        "ok": True,
                        "result": tool_result,
                    }

                    self.tool_history.append({

                        "tool": tool_name,

                        "arguments": arguments,

                        "ok": True,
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

        final_response = self._chat(
            messages,
            tool_choice="none",
        )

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
        }



def create_agent(
    frame: pd.DataFrame,
    client=None,
    model=None,
    max_tool_rounds=6,
) -> ShoppingAgent:

    return ShoppingAgent(
        frame=frame,

        client=client,

        model=model,

        max_tool_rounds=max_tool_rounds,
    )
