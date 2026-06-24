import json

import faiss
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from llm4rec.data_generation import GLOBAL_SEED, generate_synthetic_dataset
from llm4rec.data_split import split_interactions_by_time
from llm4rec.diversity import mmr_rerank
from llm4rec.evaluation import evaluate_pipelines
from llm4rec.profile import build_user_profile
from llm4rec.ranking import FEATURE_COLUMNS, PersonalizedRanker, TrainedRanker
from llm4rec.recommender import RecommenderAssets, recommend


class FakeEmbeddingModel:
    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
        rows = []
        for text in texts:
            vector = np.array([0.1, 0.1], dtype=np.float32)
            if "科技" in text:
                vector += np.array([1.0, 0.0], dtype=np.float32)
            if "旅行" in text:
                vector += np.array([0.0, 1.0], dtype=np.float32)
            if "体育" in text:
                vector += np.array([-0.8, -0.2], dtype=np.float32)
            norm = np.linalg.norm(vector)
            rows.append(vector / norm if norm else vector)
        return np.vstack(rows).astype(np.float32)


def _dummy_ranker():
    scaler = StandardScaler().fit(np.zeros((2, len(FEATURE_COLUMNS))))
    model = PersonalizedRanker(len(FEATURE_COLUMNS))
    return TrainedRanker(model=model, scaler=scaler, feature_columns=FEATURE_COLUMNS)


@pytest.fixture
def tiny_assets():
    contents = pd.DataFrame(
        [
            {
                "content_id": "content_001",
                "title": "轻松科技内容",
                "description": "科技分享",
                "topic": "科技",
                "style": "轻松",
                "tags": json.dumps(["科技", "轻松", "AI"], ensure_ascii=False),
                "publish_ts": "2026-01-01T00:00:00+00:00",
                "hot_score": 0.9,
                "duration_seconds": 120,
            },
            {
                "content_id": "content_002",
                "title": "旅行攻略内容",
                "description": "旅行分享",
                "topic": "旅行",
                "style": "攻略",
                "tags": json.dumps(["旅行", "攻略", "城市"], ensure_ascii=False),
                "publish_ts": "2026-01-02T00:00:00+00:00",
                "hot_score": 0.7,
                "duration_seconds": 180,
            },
            {
                "content_id": "content_003",
                "title": "体育赛事内容",
                "description": "体育分享",
                "topic": "体育",
                "style": "热血",
                "tags": json.dumps(["体育", "热血", "比赛"], ensure_ascii=False),
                "publish_ts": "2026-01-03T00:00:00+00:00",
                "hot_score": 0.8,
                "duration_seconds": 200,
            },
            {
                "content_id": "content_004",
                "title": "科技趋势内容",
                "description": "科技趋势",
                "topic": "科技",
                "style": "深度",
                "tags": json.dumps(["科技", "深度", "趋势"], ensure_ascii=False),
                "publish_ts": "2026-01-04T00:00:00+00:00",
                "hot_score": 0.85,
                "duration_seconds": 240,
            },
        ]
    )
    contents["publish_ts"] = pd.to_datetime(contents["publish_ts"], utc=True)

    interactions = pd.DataFrame(
        [
            {
                "interaction_id": "i1",
                "user_id": "user_001",
                "content_id": "content_001",
                "action": "like",
                "timestamp": pd.Timestamp("2026-01-05T00:00:00+00:00"),
                "topic": "科技",
                "style": "轻松",
                "dwell_ratio": 0.95,
                "position_bias": 1.0,
            },
            {
                "interaction_id": "i2",
                "user_id": "user_001",
                "content_id": "content_003",
                "action": "skip",
                "timestamp": pd.Timestamp("2026-01-06T00:00:00+00:00"),
                "topic": "体育",
                "style": "热血",
                "dwell_ratio": 0.05,
                "position_bias": 0.5,
            },
            {
                "interaction_id": "i3",
                "user_id": "user_001",
                "content_id": "content_002",
                "action": "watch",
                "timestamp": pd.Timestamp("2026-01-07T00:00:00+00:00"),
                "topic": "旅行",
                "style": "攻略",
                "dwell_ratio": 0.88,
                "position_bias": 0.33,
            },
        ]
    )
    train_df = interactions.iloc[:2].copy()
    val_df = interactions.iloc[2:3].copy()
    test_df = interactions.iloc[2:3].copy()

    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.8, 0.2],
        ],
        dtype=np.float32,
    )
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return RecommenderAssets(
        contents=contents,
        users={"user_001": {}},
        interactions=interactions,
        embeddings=embeddings,
        index=index,
        content_ids=contents["content_id"].tolist(),
        ranker=_dummy_ranker(),
        train_interactions=train_df,
        val_interactions=val_df,
        test_interactions=test_df,
    )


def test_synthetic_data_is_reproducible():
    bundle_a = generate_synthetic_dataset(seed=GLOBAL_SEED)
    bundle_b = generate_synthetic_dataset(seed=GLOBAL_SEED)
    pd.testing.assert_frame_equal(bundle_a.contents, bundle_b.contents)
    pd.testing.assert_frame_equal(bundle_a.interactions, bundle_b.interactions)
    assert bundle_a.users == bundle_b.users


def test_time_split_has_no_leakage():
    bundle = generate_synthetic_dataset(seed=GLOBAL_SEED)
    train_df, val_df, test_df = split_interactions_by_time(bundle.interactions)
    assert train_df["timestamp"].max() <= val_df["timestamp"].min()
    assert val_df["timestamp"].max() <= test_df["timestamp"].min()


def test_user_profile_changes_with_like_and_skip(tiny_assets):
    profile = build_user_profile("user_001", tiny_assets.interactions, tiny_assets.contents)
    assert profile["topic_weights"]["科技"] > 0
    assert profile["topic_weights"]["体育"] < 0
    assert "科技" in profile["positive_topics"]
    assert "体育" in profile["negative_topics"]


def test_seen_content_is_filtered_and_negative_topics_removed(monkeypatch, tiny_assets):
    monkeypatch.setattr("llm4rec.recommender.load_embedding_model", lambda local_files_only=False: FakeEmbeddingModel())
    monkeypatch.setattr(
        "llm4rec.recommender.score_candidates",
        lambda trained, frame: (
            frame["query_similarity"]
            + frame["profile_similarity"]
            + 0.3 * frame["topic_preference"]
            - 0.5 * frame["negative_query_match"]
        ).to_numpy()
    )
    results = recommend(
        assets=tiny_assets,
        user_id="user_001",
        query_text="我想看科技和旅行内容，不想看体育内容",
        top_k=3,
        use_llm_explanations=False,
        local_files_only=True,
        reference_ts=pd.Timestamp("2026-01-07T12:00:00+00:00"),
    )
    assert "content_001" not in results["content_id"].tolist()
    assert "content_003" not in results["content_id"].tolist()


def test_diversity_rerank_reduces_repetition():
    frame = pd.DataFrame(
        [
            {"content_id": "a", "rank_score": 0.95, "tags": json.dumps(["科技", "AI"], ensure_ascii=False)},
            {"content_id": "b", "rank_score": 0.93, "tags": json.dumps(["科技", "芯片"], ensure_ascii=False)},
            {"content_id": "c", "rank_score": 0.9, "tags": json.dumps(["旅行", "城市"], ensure_ascii=False)},
        ]
    )
    reranked = mmr_rerank(frame, top_k=2, lambda_weight=0.7)
    assert reranked.iloc[0]["content_id"] == "a"
    assert "c" in reranked["content_id"].tolist()


def test_core_recommendation_and_evaluation_run_without_api_key(monkeypatch, tiny_assets):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("llm4rec.recommender.load_embedding_model", lambda local_files_only=False: FakeEmbeddingModel())
    monkeypatch.setattr(
        "llm4rec.recommender.score_candidates",
        lambda trained, frame: (
            0.55 * frame["query_similarity"]
            + 0.35 * frame["profile_similarity"]
            + 0.25 * frame["topic_preference"]
            - 0.4 * frame["negative_query_match"]
        ).to_numpy()
    )
    results = recommend(
        assets=tiny_assets,
        user_id="user_001",
        query_text="我想看科技和旅行内容",
        top_k=2,
        use_llm_explanations=False,
        local_files_only=True,
        reference_ts=pd.Timestamp("2026-01-07T12:00:00+00:00"),
    )
    assert not results.empty
    report = evaluate_pipelines(tiny_assets, top_k=2, local_files_only=True)
    assert "semantic_only" in report
    assert "full_pipeline" in report
