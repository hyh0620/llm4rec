from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from llm4rec.paths import (
    SYNTHETIC_CONTENT_PATH,
    SYNTHETIC_INTERACTIONS_PATH,
    SYNTHETIC_USERS_PATH,
    ensure_directories,
)


GLOBAL_SEED = 20260625

TOPIC_CONFIG = {
    "科技": {
        "styles": ["轻松", "深度", "实测", "新鲜"],
        "keywords": ["AI", "数码", "芯片", "效率", "产品"],
        "negative_topics": ["体育"],
    },
    "旅行": {
        "styles": ["轻松", "治愈", "攻略", "城市漫游"],
        "keywords": ["周末", "海边", "城市", "攻略", "风景"],
        "negative_topics": ["职场"],
    },
    "体育": {
        "styles": ["热血", "高能", "赛事", "技巧"],
        "keywords": ["篮球", "足球", "训练", "比赛", "突破"],
        "negative_topics": ["轻松"],
    },
    "美食": {
        "styles": ["轻松", "烟火气", "探店", "教程"],
        "keywords": ["家常", "甜品", "餐厅", "下饭", "做法"],
        "negative_topics": ["健身"],
    },
    "宠物": {
        "styles": ["轻松", "治愈", "搞笑", "陪伴"],
        "keywords": ["猫咪", "狗狗", "日常", "训练", "萌宠"],
        "negative_topics": ["硬核"],
    },
    "音乐": {
        "styles": ["轻松", "氛围感", "现场", "分享"],
        "keywords": ["翻唱", "歌单", "演出", "节奏", "乐器"],
        "negative_topics": ["跳过"],
    },
    "影视": {
        "styles": ["轻松", "解说", "剧情", "高能"],
        "keywords": ["电影", "剧集", "角色", "名场面", "解析"],
        "negative_topics": ["剧透"],
    },
    "教育": {
        "styles": ["系统", "入门", "技巧", "拆解"],
        "keywords": ["学习", "方法", "知识", "效率", "总结"],
        "negative_topics": ["娱乐"],
    },
    "健康": {
        "styles": ["轻松", "科普", "自律", "改善"],
        "keywords": ["睡眠", "营养", "冥想", "体态", "恢复"],
        "negative_topics": ["熬夜"],
    },
    "游戏": {
        "styles": ["高能", "搞笑", "攻略", "上分"],
        "keywords": ["操作", "阵容", "版本", "开黑", "复盘"],
        "negative_topics": ["职场"],
    },
    "职场": {
        "styles": ["干货", "效率", "方法", "案例"],
        "keywords": ["面试", "汇报", "沟通", "晋升", "协作"],
        "negative_topics": ["摸鱼"],
    },
    "家居": {
        "styles": ["轻松", "治愈", "收纳", "改造"],
        "keywords": ["布置", "空间", "清洁", "收纳", "氛围"],
        "negative_topics": ["凌乱"],
    },
}

BEHAVIOR_CONFIG = {
    "browse": {"base_weight": 0.15, "positive": False},
    "click": {"base_weight": 0.45, "positive": True},
    "watch": {"base_weight": 0.75, "positive": True},
    "like": {"base_weight": 1.0, "positive": True},
    "skip": {"base_weight": -0.55, "positive": False},
}


@dataclass(frozen=True)
class SyntheticDataBundle:
    contents: pd.DataFrame
    users: dict[str, dict]
    interactions: pd.DataFrame


def _rng(seed: int) -> random.Random:
    return random.Random(seed)


def _np_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_synthetic_contents(
    num_contents: int = 240,
    seed: int = GLOBAL_SEED,
) -> pd.DataFrame:
    rng = _rng(seed)
    start_time = datetime(2026, 1, 1, 8, 0, tzinfo=timezone.utc)
    topics = list(TOPIC_CONFIG.keys())
    rows: list[dict] = []

    for idx in range(num_contents):
        topic = topics[idx % len(topics)]
        topic_cfg = TOPIC_CONFIG[topic]
        style = rng.choice(topic_cfg["styles"])
        keyword = rng.choice(topic_cfg["keywords"])
        secondary_topic = rng.choice([t for t in topics if t != topic])
        publish_ts = start_time + timedelta(hours=18 * idx)
        hot_score = round(0.35 + 0.65 * ((idx % 17) / 16), 4)
        duration_seconds = rng.randint(35, 420)
        tags = [topic, style, keyword]
        if rng.random() < 0.4:
            tags.append(secondary_topic)

        rows.append(
            {
                "content_id": f"content_{idx + 1:03d}",
                "title": f"{style}{topic}内容第{idx + 1:03d}期",
                "description": f"这是一条关于{topic}的{style}内容，覆盖{keyword}等主题，适合喜欢{topic}的用户浏览。",
                "topic": topic,
                "style": style,
                "tags": json.dumps(tags, ensure_ascii=False),
                "publish_ts": publish_ts.isoformat(),
                "hot_score": hot_score,
                "duration_seconds": duration_seconds,
            }
        )

    return pd.DataFrame(rows)


def generate_synthetic_users(
    num_users: int = 24,
    seed: int = GLOBAL_SEED,
) -> dict[str, dict]:
    rng = _rng(seed + 7)
    topics = list(TOPIC_CONFIG.keys())
    styles = sorted({style for cfg in TOPIC_CONFIG.values() for style in cfg["styles"]})
    users: dict[str, dict] = {}

    for idx in range(num_users):
        user_id = f"user_{idx + 1:03d}"
        preferred_topics = rng.sample(topics, k=3)
        avoided_topics = rng.sample([t for t in topics if t not in preferred_topics], k=2)
        preferred_styles = rng.sample(styles, k=2)
        users[user_id] = {
            "seed_topics": preferred_topics,
            "avoided_topics": avoided_topics,
            "preferred_styles": preferred_styles,
        }

    return users


def _action_from_score(score: float, rng: random.Random) -> str:
    jitter = rng.uniform(-0.08, 0.08)
    score = score + jitter
    if score >= 0.92:
        return "like"
    if score >= 0.72:
        return "watch"
    if score >= 0.50:
        return "click"
    if score >= 0.30:
        return "browse"
    return "skip"


def generate_synthetic_interactions(
    contents: pd.DataFrame,
    users: dict[str, dict],
    interactions_per_user: int = 56,
    seed: int = GLOBAL_SEED,
) -> pd.DataFrame:
    rng = _rng(seed + 29)
    np_rng = _np_rng(seed + 41)
    contents_df = contents.copy()
    contents_df["tags"] = contents_df["tags"].apply(json.loads)
    contents_df["publish_ts"] = pd.to_datetime(contents_df["publish_ts"], utc=True)

    rows: list[dict] = []
    base_time = datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc)

    for user_index, (user_id, profile) in enumerate(users.items()):
        current_time = base_time + timedelta(hours=user_index * 3)
        topic_preferences = {topic: (1.4 if topic in profile["seed_topics"] else -0.8 if topic in profile["avoided_topics"] else 0.0) for topic in TOPIC_CONFIG}
        style_preferences = {style: (0.6 if style in profile["preferred_styles"] else 0.0) for style in {cfg_style for cfg in TOPIC_CONFIG.values() for cfg_style in cfg["styles"]}}
        seen_content_ids: set[str] = set()

        for step in range(interactions_per_user):
            candidate_pool = contents_df[
                (contents_df["publish_ts"] <= current_time + timedelta(days=3))
                & (~contents_df["content_id"].isin(seen_content_ids))
            ].copy()
            if candidate_pool.empty:
                candidate_pool = contents_df[~contents_df["content_id"].isin(seen_content_ids)].copy()
            if candidate_pool.empty:
                candidate_pool = contents_df.copy()

            candidate_pool["topic_score"] = candidate_pool["topic"].map(lambda topic: topic_preferences.get(topic, 0.0))
            candidate_pool["style_score"] = candidate_pool["style"].map(lambda style: style_preferences.get(style, 0.0))
            candidate_pool["novelty_bonus"] = candidate_pool["publish_ts"].map(
                lambda ts: max(0.0, 1.0 - abs((current_time - ts).total_seconds()) / (60 * 60 * 24 * 21))
            )
            candidate_pool["sample_score"] = (
                candidate_pool["topic_score"]
                + candidate_pool["style_score"]
                + 0.35 * candidate_pool["novelty_bonus"]
                + 0.25 * candidate_pool["hot_score"]
            )

            logits = candidate_pool["sample_score"].to_numpy(dtype=np.float64)
            probabilities = np.exp(logits - logits.max())
            probabilities = probabilities / probabilities.sum()
            chosen_position = int(np_rng.choice(len(candidate_pool), p=probabilities))
            chosen = candidate_pool.iloc[chosen_position]

            action = _action_from_score(float(chosen["sample_score"]), rng)
            current_time += timedelta(hours=rng.randint(4, 20))
            dwell_ratio = {
                "browse": 0.18,
                "click": 0.35,
                "watch": 0.82,
                "like": 0.93,
                "skip": 0.06,
            }[action] + rng.uniform(-0.03, 0.03)
            dwell_ratio = max(0.01, min(1.0, dwell_ratio))

            rows.append(
                {
                    "interaction_id": f"{user_id}_{step + 1:03d}",
                    "user_id": user_id,
                    "content_id": chosen["content_id"],
                    "action": action,
                    "timestamp": current_time.isoformat(),
                    "topic": chosen["topic"],
                    "style": chosen["style"],
                    "dwell_ratio": round(dwell_ratio, 4),
                    "position_bias": round(1.0 / (1 + (step % 5)), 4),
                }
            )

            seen_content_ids.add(chosen["content_id"])
            topic_delta = BEHAVIOR_CONFIG[action]["base_weight"]
            style_delta = topic_delta * 0.65
            topic_preferences[chosen["topic"]] = topic_preferences.get(chosen["topic"], 0.0) + topic_delta
            style_preferences[chosen["style"]] = style_preferences.get(chosen["style"], 0.0) + style_delta

    interactions = pd.DataFrame(rows)
    interactions["timestamp"] = pd.to_datetime(interactions["timestamp"], utc=True)
    return interactions.sort_values("timestamp").reset_index(drop=True)


def generate_synthetic_dataset(seed: int = GLOBAL_SEED) -> SyntheticDataBundle:
    contents = generate_synthetic_contents(seed=seed)
    users = generate_synthetic_users(seed=seed)
    interactions = generate_synthetic_interactions(contents, users, seed=seed)
    return SyntheticDataBundle(contents=contents, users=users, interactions=interactions)


def save_synthetic_dataset(bundle: SyntheticDataBundle) -> None:
    ensure_directories()
    bundle.contents.to_csv(SYNTHETIC_CONTENT_PATH, index=False)
    with SYNTHETIC_USERS_PATH.open("w", encoding="utf-8") as file:
        json.dump(bundle.users, file, ensure_ascii=False, indent=2)
    bundle.interactions.to_csv(SYNTHETIC_INTERACTIONS_PATH, index=False)


def load_synthetic_dataset() -> SyntheticDataBundle:
    contents = pd.read_csv(SYNTHETIC_CONTENT_PATH)
    with SYNTHETIC_USERS_PATH.open("r", encoding="utf-8") as file:
        users = json.load(file)
    interactions = pd.read_csv(SYNTHETIC_INTERACTIONS_PATH)
    interactions["timestamp"] = pd.to_datetime(interactions["timestamp"], utc=True)
    return SyntheticDataBundle(contents=contents, users=users, interactions=interactions)


def generate_and_save(seed: int = GLOBAL_SEED) -> SyntheticDataBundle:
    bundle = generate_synthetic_dataset(seed=seed)
    save_synthetic_dataset(bundle)
    return bundle
