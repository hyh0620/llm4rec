from __future__ import annotations

import json
from dataclasses import dataclass

import faiss
import numpy as np
import pandas as pd

from llm4rec.data_generation import generate_and_save, load_synthetic_dataset
from llm4rec.data_split import split_interactions_by_time
from llm4rec.diversity import mmr_rerank
from llm4rec.explanation import maybe_upgrade_explanation
from llm4rec.indexing import ensure_vector_index, load_embedding_model
from llm4rec.paths import (
    RANKER_MODEL_PATH,
    SYNTHETIC_CONTENT_PATH,
    SYNTHETIC_INTERACTIONS_PATH,
    SYNTHETIC_USERS_PATH,
    ensure_directories,
)
from llm4rec.profile import build_user_profile
from llm4rec.query import parse_query_intent
from llm4rec.ranking import (
    TrainedRanker,
    load_ranker,
    build_feature_row,
    build_training_frame,
    save_ranker,
    score_candidates,
    train_ranker,
)
from llm4rec.schemas import unique_preserve_order


@dataclass
class RecommenderAssets:
    contents: pd.DataFrame
    users: dict[str, dict]
    interactions: pd.DataFrame
    embeddings: np.ndarray
    index: faiss.Index
    content_ids: list[str]
    ranker: TrainedRanker
    train_interactions: pd.DataFrame
    val_interactions: pd.DataFrame
    test_interactions: pd.DataFrame


RESULT_COLUMNS = [
    "content_id",
    "title",
    "topic",
    "style",
    "tags",
    "query_score",
    "profile_score",
    "source_flags",
    "rank_score",
    "explanation",
]

SEMANTIC_RESULT_COLUMNS = [
    "content_id",
    "title",
    "topic",
    "style",
    "tags",
    "query_score",
]


def _profile_query_text(user_profile: dict) -> str:
    pieces = []
    if user_profile.get("positive_topics"):
        pieces.append("喜欢" + "、".join(user_profile["positive_topics"]))
    if user_profile.get("positive_styles"):
        pieces.append("风格偏好" + "、".join(user_profile["positive_styles"]))
    if user_profile.get("negative_topics"):
        pieces.append("减少" + "、".join(user_profile["negative_topics"]))
    return "；".join(pieces) if pieces else "偏好轻松内容"


def load_assets(local_files_only: bool = False) -> RecommenderAssets:
    ensure_directories()
    if not (SYNTHETIC_CONTENT_PATH.exists() and SYNTHETIC_USERS_PATH.exists() and SYNTHETIC_INTERACTIONS_PATH.exists()):
        generate_and_save()
    bundle = load_synthetic_dataset()
    contents = bundle.contents.copy()
    interactions = bundle.interactions.copy()
    contents["publish_ts"] = pd.to_datetime(contents["publish_ts"], utc=True)
    interactions["timestamp"] = pd.to_datetime(interactions["timestamp"], utc=True)

    embeddings, index, content_ids = ensure_vector_index(contents, local_files_only=local_files_only)
    train_df, val_df, test_df = split_interactions_by_time(interactions)
    if RANKER_MODEL_PATH.exists():
        ranker = load_ranker(RANKER_MODEL_PATH)
    else:
        train_frame = build_training_frame(train_df, contents)
        ranker = train_ranker(train_frame)
        save_ranker(ranker, RANKER_MODEL_PATH)

    return RecommenderAssets(
        contents=contents,
        users=bundle.users,
        interactions=interactions,
        embeddings=embeddings,
        index=index,
        content_ids=content_ids,
        ranker=ranker,
        train_interactions=train_df,
        val_interactions=val_df,
        test_interactions=test_df,
    )


def _encode_query(model, text: str) -> np.ndarray:
    embedding = model.encode([text], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(embedding)
    return embedding


def _retrieve(
    assets: RecommenderAssets,
    query_text: str,
    profile_text: str,
    top_n: int,
    local_files_only: bool,
    candidate_pool_ids: set[str] | None = None,
) -> pd.DataFrame:
    model = load_embedding_model(local_files_only=local_files_only)
    query_vector = _encode_query(model, query_text)
    profile_vector = _encode_query(model, profile_text)
    merged: dict[str, dict] = {}

    if candidate_pool_ids is not None:
        id_to_index = {content_id: idx for idx, content_id in enumerate(assets.content_ids)}
        ordered_pool_ids = [content_id for content_id in assets.content_ids if content_id in candidate_pool_ids]
        pool_indices = [id_to_index[content_id] for content_id in ordered_pool_ids]
        if not pool_indices:
            return pd.DataFrame(columns=["content_id", "query_score", "profile_score", "source_flags"])

        pool_embeddings = assets.embeddings[pool_indices]
        query_scores = (pool_embeddings @ query_vector.T).reshape(-1)
        profile_scores = (pool_embeddings @ profile_vector.T).reshape(-1)
        for content_id, query_score, profile_score in zip(ordered_pool_ids, query_scores, profile_scores):
            sources = []
            if query_score > 0:
                sources.append("query")
            if profile_score > 0:
                sources.append("profile")
            merged[content_id] = {
                "query_score": float(query_score),
                "profile_score": float(profile_score),
                "sources": sources or ["query"],
            }
    else:
        query_scores, query_indices = assets.index.search(query_vector, top_n)
        profile_scores, profile_indices = assets.index.search(profile_vector, top_n)

        for score, idx in zip(query_scores[0], query_indices[0]):
            content_id = assets.content_ids[idx]
            merged.setdefault(content_id, {"query_score": 0.0, "profile_score": 0.0, "sources": []})
            merged[content_id]["query_score"] = float(score)
            merged[content_id]["sources"].append("query")

        for score, idx in zip(profile_scores[0], profile_indices[0]):
            content_id = assets.content_ids[idx]
            merged.setdefault(content_id, {"query_score": 0.0, "profile_score": 0.0, "sources": []})
            merged[content_id]["profile_score"] = float(score)
            merged[content_id]["sources"].append("profile")

    rows = []
    for content_id, info in merged.items():
        rows.append(
            {
                "content_id": content_id,
                "query_score": info["query_score"],
                "profile_score": info["profile_score"],
                "source_flags": tuple(unique_preserve_order(info["sources"])),
            }
        )
    return pd.DataFrame(rows)


def recommend(
    assets: RecommenderAssets,
    user_id: str,
    query_text: str,
    top_k: int = 5,
    use_llm_explanations: bool = False,
    local_files_only: bool = False,
    reference_ts: pd.Timestamp | None = None,
    interactions_override: pd.DataFrame | None = None,
    candidate_pool_ids: set[str] | None = None,
) -> pd.DataFrame:
    interactions = interactions_override if interactions_override is not None else assets.interactions
    if reference_ts is None:
        reference_ts = interactions["timestamp"].max()

    query_intent = parse_query_intent(query_text)
    user_profile = build_user_profile(user_id, interactions[interactions["timestamp"] <= reference_ts], assets.contents, reference_ts)
    profile_query = _profile_query_text(user_profile)
    candidate_sources = _retrieve(
        assets=assets,
        query_text=query_text,
        profile_text=profile_query,
        top_n=max(top_k * 12, 40),
        local_files_only=local_files_only,
        candidate_pool_ids=candidate_pool_ids,
    )

    candidate_df = assets.contents.merge(candidate_sources, on="content_id", how="inner")
    candidate_df = candidate_df[pd.to_datetime(candidate_df["publish_ts"], utc=True) <= reference_ts].copy()
    seen_content_ids = user_profile.get("seen_content_ids", set())
    candidate_df = candidate_df[~candidate_df["content_id"].isin(seen_content_ids)].copy()
    if query_intent.negative_topics:
        candidate_df = candidate_df[~candidate_df["topic"].isin(query_intent.negative_topics)].copy()
    if query_intent.negative_styles:
        candidate_df = candidate_df[~candidate_df["style"].isin(query_intent.negative_styles)].copy()
    if candidate_df.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    feature_rows = []
    for row in candidate_df.itertuples(index=False):
        feature = build_feature_row(
            content_row=pd.Series(row._asdict()),
            user_profile=user_profile,
            query_intent=query_intent,
            query_score=row.query_score,
            profile_score=row.profile_score,
            reference_ts=reference_ts,
            source_flags=row.source_flags,
        )
        feature_rows.append(feature)

    feature_frame = pd.DataFrame(feature_rows)
    model_scores = score_candidates(assets.ranker, feature_frame)
    candidate_df = candidate_df.reset_index(drop=True)
    candidate_df["rank_score"] = (
        0.55 * pd.Series(model_scores)
        + 0.2 * feature_frame["query_similarity"]
        + 0.1 * feature_frame["profile_similarity"]
        + 0.15 * feature_frame["positive_query_match"]
        - 0.1 * feature_frame["negative_query_match"]
    ).clip(lower=0.0)
    candidate_df["query_topics"] = [query_intent.positive_topics for _ in range(len(candidate_df))]

    reranked = mmr_rerank(candidate_df, top_k=top_k)
    reranked["explanation"] = reranked.apply(
        lambda row: maybe_upgrade_explanation(
            {
                **row.to_dict(),
                "query_topics": query_intent.positive_topics,
            },
            user_profile=user_profile,
            query_text=query_text,
            use_llm=use_llm_explanations,
        ),
        axis=1,
    )
    return reranked[RESULT_COLUMNS].reset_index(drop=True)


def semantic_only_recommend(
    assets: RecommenderAssets,
    user_id: str,
    query_text: str,
    top_k: int = 5,
    local_files_only: bool = False,
    reference_ts: pd.Timestamp | None = None,
    interactions_override: pd.DataFrame | None = None,
    candidate_pool_ids: set[str] | None = None,
) -> pd.DataFrame:
    interactions = interactions_override if interactions_override is not None else assets.interactions
    if reference_ts is None:
        reference_ts = interactions["timestamp"].max()

    query_intent = parse_query_intent(query_text)
    model = load_embedding_model(local_files_only=local_files_only)
    query_vector = _encode_query(model, query_text)
    candidate_rows = []
    seen_content_ids = build_user_profile(
        user_id,
        interactions[interactions["timestamp"] <= reference_ts],
        assets.contents,
        reference_ts,
    ).get("seen_content_ids", set())
    contents_lookup = assets.contents.set_index("content_id")
    id_to_index = {content_id: idx for idx, content_id in enumerate(assets.content_ids)}
    if candidate_pool_ids is not None:
        ordered_ids = [content_id for content_id in assets.content_ids if content_id in candidate_pool_ids]
        pool_embeddings = assets.embeddings[[id_to_index[content_id] for content_id in ordered_ids]]
        raw_scores = (pool_embeddings @ query_vector.T).reshape(-1)
        scored_items = list(zip(ordered_ids, raw_scores))
    else:
        scores, indices = assets.index.search(query_vector, max(top_k * 12, 40))
        scored_items = [(assets.content_ids[idx], float(score)) for score, idx in zip(scores[0], indices[0])]

    for content_id, score in scored_items:
        if content_id in seen_content_ids:
            continue
        row = contents_lookup.loc[content_id]
        publish_ts = pd.to_datetime(row["publish_ts"], utc=True)
        if publish_ts > reference_ts:
            continue
        if query_intent.negative_topics and row["topic"] in query_intent.negative_topics:
            continue
        candidate_rows.append(
            {
                "content_id": content_id,
                "title": row["title"],
                "topic": row["topic"],
                "style": row["style"],
                "tags": row["tags"],
                "query_score": float(score),
            }
        )

    semantic_df = pd.DataFrame(candidate_rows)
    if semantic_df.empty:
        return pd.DataFrame(columns=SEMANTIC_RESULT_COLUMNS)
    return semantic_df.sort_values(by="query_score", ascending=False).head(top_k).reset_index(drop=True)
