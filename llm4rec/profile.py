from __future__ import annotations

import json
from collections import defaultdict

import pandas as pd


ACTION_TOPIC_WEIGHT = {
    "browse": 0.15,
    "click": 0.45,
    "watch": 0.8,
    "like": 1.15,
    "skip": -0.65,
}

ACTION_STYLE_WEIGHT = {
    "browse": 0.1,
    "click": 0.25,
    "watch": 0.5,
    "like": 0.7,
    "skip": -0.35,
}


def _recency_weight(reference_ts: pd.Timestamp, interaction_ts: pd.Timestamp, half_life_days: float = 20.0) -> float:
    age_days = max(0.0, (reference_ts - interaction_ts).total_seconds() / (60 * 60 * 24))
    return 0.5 ** (age_days / half_life_days)


def build_user_profile(
    user_id: str,
    interactions: pd.DataFrame,
    contents: pd.DataFrame,
    reference_ts: pd.Timestamp | None = None,
) -> dict:
    user_logs = interactions[interactions["user_id"] == user_id].copy()
    if user_logs.empty:
        return {
            "user_id": user_id,
            "topic_weights": {},
            "style_weights": {},
            "recent_actions": [],
            "seen_content_ids": set(),
            "positive_topics": [],
            "negative_topics": [],
            "profile_text": "",
        }

    if reference_ts is None:
        reference_ts = user_logs["timestamp"].max()

    contents_df = contents.copy()
    contents_df["tags"] = contents_df["tags"].apply(json.loads)
    content_lookup = contents_df.set_index("content_id").to_dict("index")

    topic_weights: dict[str, float] = defaultdict(float)
    style_weights: dict[str, float] = defaultdict(float)
    recent_actions: list[dict] = []
    seen_content_ids: set[str] = set()

    for row in user_logs.sort_values("timestamp").itertuples(index=False):
        content = content_lookup[row.content_id]
        recency = _recency_weight(reference_ts, row.timestamp)
        action_weight = ACTION_TOPIC_WEIGHT[row.action] * recency
        style_weight = ACTION_STYLE_WEIGHT[row.action] * recency
        topic_weights[content["topic"]] += action_weight
        style_weights[content["style"]] += style_weight
        seen_content_ids.add(row.content_id)
        recent_actions.append(
            {
                "content_id": row.content_id,
                "action": row.action,
                "timestamp": row.timestamp.isoformat(),
                "topic": content["topic"],
                "style": content["style"],
            }
        )

    sorted_topics = sorted(topic_weights.items(), key=lambda item: item[1], reverse=True)
    positive_topics = [topic for topic, weight in sorted_topics if weight > 0][:4]
    negative_topics = [topic for topic, weight in sorted(topic_weights.items(), key=lambda item: item[1]) if weight < 0][:3]
    positive_styles = [style for style, weight in sorted(style_weights.items(), key=lambda item: item[1], reverse=True) if weight > 0][:3]

    profile_parts = []
    if positive_topics:
        profile_parts.append(f"近期偏好主题：{'、'.join(positive_topics)}")
    if negative_topics:
        profile_parts.append(f"近期减少曝光主题：{'、'.join(negative_topics)}")
    if positive_styles:
        profile_parts.append(f"偏好风格：{'、'.join(positive_styles)}")

    return {
        "user_id": user_id,
        "topic_weights": dict(topic_weights),
        "style_weights": dict(style_weights),
        "recent_actions": recent_actions[-20:],
        "seen_content_ids": seen_content_ids,
        "positive_topics": positive_topics,
        "negative_topics": negative_topics,
        "positive_styles": positive_styles,
        "profile_text": "；".join(profile_parts),
    }

