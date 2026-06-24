from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from llm4rec.recommender import RecommenderAssets, recommend, semantic_only_recommend
from llm4rec.profile import build_user_profile


POSITIVE_ACTIONS = {"click", "watch", "like"}


def _recall_at_k(predicted: list[str], actual: set[str], k: int) -> float:
    if not actual:
        return 0.0
    return len(set(predicted[:k]) & actual) / len(actual)


def _dcg(predicted: list[str], actual: set[str], k: int) -> float:
    score = 0.0
    for idx, content_id in enumerate(predicted[:k]):
        if content_id in actual:
            score += 1.0 / np.log2(idx + 2)
    return score


def _ndcg_at_k(predicted: list[str], actual: set[str], k: int) -> float:
    if not actual:
        return 0.0
    ideal = sum(1.0 / np.log2(idx + 2) for idx in range(min(k, len(actual))))
    return _dcg(predicted, actual, k) / ideal if ideal else 0.0


def _mrr(predicted: list[str], actual: set[str]) -> float:
    for idx, content_id in enumerate(predicted, start=1):
        if content_id in actual:
            return 1.0 / idx
    return 0.0


def _diversity_score(topics: list[str]) -> float:
    if not topics:
        return 0.0
    return len(set(topics)) / len(topics)


def evaluate_pipelines(
    assets: RecommenderAssets,
    top_k: int = 5,
    local_files_only: bool = False,
) -> dict:
    rng = np.random.default_rng(20260625)
    future = assets.test_interactions.copy()
    test_ids = set(future["interaction_id"])
    ordered_all = assets.interactions.sort_values("timestamp").reset_index(drop=True)

    metrics = {
        "semantic_only": {"recall": [], "ndcg": [], "mrr": [], "coverage_ids": set(), "latency_ms": [], "diversity": []},
        "full_pipeline": {"recall": [], "ndcg": [], "mrr": [], "coverage_ids": set(), "latency_ms": [], "diversity": []},
    }

    contents = assets.contents.copy()
    contents["publish_ts"] = pd.to_datetime(contents["publish_ts"], utc=True)
    seen_pairs: set[tuple[str, str]] = set()

    for target in ordered_all.itertuples(index=False):
        pair_key = (target.user_id, target.content_id)
        is_first_exposure = pair_key not in seen_pairs
        seen_pairs.add(pair_key)

        if target.interaction_id not in test_ids or target.action not in POSITIVE_ACTIONS or not is_first_exposure:
            continue

        user_id = target.user_id
        actual = {target.content_id}
        history = ordered_all[ordered_all["timestamp"] < target.timestamp].copy()
        user_history = history[history["user_id"] == user_id]
        if user_history.empty:
            continue

        user_profile = build_user_profile(user_id, history, assets.contents, target.timestamp)
        positive_topics = user_profile.get("positive_topics", [])[:2]
        positive_styles = user_profile.get("positive_styles", [])[:1]
        negative_topics = user_profile.get("negative_topics", [])[:1]

        query_text = "我想看"
        if positive_styles:
            query_text += f"{positive_styles[0]}一点的"
        query_text += "和".join(positive_topics or ["轻松内容"])
        if negative_topics:
            query_text += "，不想看" + "和".join(negative_topics)

        seen_ids = set(user_history["content_id"].tolist())
        eligible = contents[
            (contents["publish_ts"] <= target.timestamp)
            & (~contents["content_id"].isin(seen_ids))
        ]["content_id"].tolist()
        distractors = [content_id for content_id in eligible if content_id != target.content_id]
        if len(distractors) >= 19:
            sampled = rng.choice(distractors, size=19, replace=False).tolist()
        else:
            sampled = distractors
        candidate_pool_ids = set(sampled + [target.content_id])

        start = time.perf_counter()
        semantic_df = semantic_only_recommend(
            assets=assets,
            user_id=user_id,
            query_text=query_text,
            top_k=top_k,
            local_files_only=local_files_only,
            reference_ts=target.timestamp,
            interactions_override=history,
            candidate_pool_ids=candidate_pool_ids,
        )
        semantic_latency = (time.perf_counter() - start) * 1000
        semantic_pred = semantic_df["content_id"].tolist()
        semantic_topics = semantic_df["topic"].tolist()

        start = time.perf_counter()
        full_df = recommend(
            assets=assets,
            user_id=user_id,
            query_text=query_text,
            top_k=top_k,
            use_llm_explanations=False,
            local_files_only=local_files_only,
            reference_ts=target.timestamp,
            interactions_override=history,
            candidate_pool_ids=candidate_pool_ids,
        )
        full_latency = (time.perf_counter() - start) * 1000
        full_pred = full_df["content_id"].tolist()
        full_topics = full_df["topic"].tolist()

        for name, predicted, topics, latency in (
            ("semantic_only", semantic_pred, semantic_topics, semantic_latency),
            ("full_pipeline", full_pred, full_topics, full_latency),
        ):
            metrics[name]["recall"].append(_recall_at_k(predicted, actual, top_k))
            metrics[name]["ndcg"].append(_ndcg_at_k(predicted, actual, top_k))
            metrics[name]["mrr"].append(_mrr(predicted, actual))
            metrics[name]["coverage_ids"].update(predicted)
            metrics[name]["latency_ms"].append(latency)
            metrics[name]["diversity"].append(_diversity_score(topics))

    total_catalog = len(assets.contents)
    report = {}
    for name, values in metrics.items():
        report[name] = {
            "Recall@K": round(float(np.mean(values["recall"])) if values["recall"] else 0.0, 4),
            "NDCG@K": round(float(np.mean(values["ndcg"])) if values["ndcg"] else 0.0, 4),
            "MRR": round(float(np.mean(values["mrr"])) if values["mrr"] else 0.0, 4),
            "coverage_rate": round(len(values["coverage_ids"]) / total_catalog if total_catalog else 0.0, 4),
            "avg_latency_ms": round(float(np.mean(values["latency_ms"])) if values["latency_ms"] else 0.0, 2),
            "avg_topic_diversity": round(float(np.mean(values["diversity"])) if values["diversity"] else 0.0, 4),
            "evaluated_cases": len(values["recall"]),
        }
    return report


def render_markdown_report(report: dict) -> str:
    lines = [
        "# LLM4Rec Offline Evaluation",
        "",
        "| Pipeline | Recall@K | NDCG@K | MRR | Coverage | Avg Latency (ms) | Topic Diversity | Cases |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pipeline, values in report.items():
        lines.append(
            f"| {pipeline} | {values['Recall@K']} | {values['NDCG@K']} | {values['MRR']} | {values['coverage_rate']} | {values['avg_latency_ms']} | {values['avg_topic_diversity']} | {values['evaluated_cases']} |"
        )
    return "\n".join(lines) + "\n"


def save_evaluation_report(report: dict, json_path, markdown_path) -> None:
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown_report(report), encoding="utf-8")
