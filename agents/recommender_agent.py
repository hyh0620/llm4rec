"""Historical compatibility wrapper.

This module is no longer the core recommendation chain.
It only exposes a thin optional natural-language formatting helper so
older imports do not point to a removed file.
"""

from llm4rec.explanation import maybe_upgrade_explanation


def format_recommendation_explanation(row: dict, user_profile: dict, query_text: str, use_llm: bool = False) -> str:
    return maybe_upgrade_explanation(row, user_profile, query_text, use_llm)
