"""Public API for the smart shopping assistant."""
from .data import normalize_fa, parse_list_cell, normalize_recommendation, prepare_data
from .analytics import (is_placeholder_phrase, classify_theme, theme_summary, product_stats,
    low_recommendation_products, category_overview, brand_comparison)
from .discovery import (build_retriever, retrieve_reviews, answer_product_question,
    search_products, compare_products, _infer_max_price)

__all__ = ["normalize_fa", "parse_list_cell", "normalize_recommendation", "prepare_data",
"is_placeholder_phrase", "classify_theme", "theme_summary", "product_stats",
"low_recommendation_products", "category_overview", "brand_comparison", "build_retriever",
"retrieve_reviews", "answer_product_question", "search_products", "compare_products"]

from .llm_client import LLMClient, LLMConfigurationError, get_llm_client, test_connection
from .llm_features import (
    answer_product_question_llm, compare_products_llm, answer_category_question_llm,
    search_products_with_llm, build_embedding_index, semantic_top_k, build_review_embedding_index,
    retrieve_reviews_with_embedding_index,
)

__all__ += [
    "LLMClient", "LLMConfigurationError", "get_llm_client", "test_connection",
    "answer_product_question_llm", "compare_products_llm",
    "answer_category_question_llm", "search_products_with_llm", "build_embedding_index", "semantic_top_k",
    "build_review_embedding_index", "retrieve_reviews_with_embedding_index",
]

from .agent import ShoppingAgent, create_agent
from .review_store import ReviewStore

__all__ += ["ShoppingAgent", "create_agent", "ReviewStore"]

