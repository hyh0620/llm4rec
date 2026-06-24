from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from llm4rec.profile import build_user_profile


ACTION_TARGET = {
    "browse": 0.2,
    "click": 0.55,
    "watch": 0.8,
    "like": 1.0,
    "skip": 0.0,
}


FEATURE_COLUMNS = [
    "query_similarity",
    "profile_similarity",
    "topic_preference",
    "style_preference",
    "positive_query_match",
    "negative_query_match",
    "hot_score",
    "freshness_score",
    "duration_score",
    "source_query",
    "source_profile",
]


class PersonalizedRanker(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.layers(x)


@dataclass
class TrainedRanker:
    model: PersonalizedRanker
    scaler: StandardScaler
    feature_columns: list[str]


def _compute_freshness_score(publish_ts: pd.Timestamp, reference_ts: pd.Timestamp) -> float:
    delta_days = max(0.0, (reference_ts - publish_ts).total_seconds() / (60 * 60 * 24))
    return max(0.0, 1.0 - delta_days / 90.0)


def build_feature_row(
    content_row: pd.Series,
    user_profile: dict,
    query_intent,
    query_score: float,
    profile_score: float,
    reference_ts: pd.Timestamp,
    source_flags: tuple[str, ...],
) -> dict:
    tags = json.loads(content_row["tags"]) if isinstance(content_row["tags"], str) else content_row["tags"]
    topic = content_row["topic"]
    style = content_row["style"]
    return {
        "query_similarity": float(query_score),
        "profile_similarity": float(profile_score),
        "topic_preference": float(user_profile.get("topic_weights", {}).get(topic, 0.0)),
        "style_preference": float(user_profile.get("style_weights", {}).get(style, 0.0)),
        "positive_query_match": float(topic in query_intent.positive_topics or style in query_intent.positive_styles),
        "negative_query_match": float(topic in query_intent.negative_topics or style in query_intent.negative_styles),
        "hot_score": float(content_row["hot_score"]),
        "freshness_score": _compute_freshness_score(pd.to_datetime(content_row["publish_ts"], utc=True), reference_ts),
        "duration_score": min(float(content_row["duration_seconds"]) / 600.0, 1.0),
        "source_query": 1.0 if "query" in source_flags else 0.0,
        "source_profile": 1.0 if "profile" in source_flags else 0.0,
        "tags": tags,
    }


def build_training_frame(
    interactions: pd.DataFrame,
    contents: pd.DataFrame,
) -> pd.DataFrame:
    contents_df = contents.copy()
    contents_df["publish_ts"] = pd.to_datetime(contents_df["publish_ts"], utc=True)
    content_lookup = contents_df.set_index("content_id")

    rows: list[dict] = []
    for user_id, user_logs in interactions.groupby("user_id"):
        ordered_logs = user_logs.sort_values("timestamp").reset_index(drop=True)
        for idx in range(1, len(ordered_logs)):
            history = ordered_logs.iloc[:idx]
            target = ordered_logs.iloc[idx]
            profile = build_user_profile(user_id, history, contents_df, target["timestamp"])
            content_row = content_lookup.loc[target["content_id"]]

            pseudo_query = "我想看" + "和".join(profile.get("positive_topics", [])[:2]) if profile.get("positive_topics") else "我想看轻松内容"
            from llm4rec.query import parse_query_intent

            query_intent = parse_query_intent(pseudo_query)
            feature_row = build_feature_row(
                content_row=content_row,
                user_profile=profile,
                query_intent=query_intent,
                query_score=0.0,
                profile_score=max(profile.get("topic_weights", {}).get(content_row["topic"], 0.0), 0.0),
                reference_ts=target["timestamp"],
                source_flags=("profile",),
            )
            feature_row["label"] = ACTION_TARGET[target["action"]]
            rows.append(feature_row)

    return pd.DataFrame(rows)


def train_ranker(
    train_frame: pd.DataFrame,
    epochs: int = 12,
    learning_rate: float = 0.001,
    batch_size: int = 32,
) -> TrainedRanker:
    if train_frame.empty:
        raise ValueError("Training frame is empty.")

    scaler = StandardScaler()
    X = scaler.fit_transform(train_frame[FEATURE_COLUMNS].values)
    y = train_frame["label"].values.astype(np.float32)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=batch_size, shuffle=True)

    model = PersonalizedRanker(X.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            preds = model(xb)
            loss = criterion(preds, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    return TrainedRanker(model=model, scaler=scaler, feature_columns=FEATURE_COLUMNS)


def score_candidates(trained: TrainedRanker, feature_frame: pd.DataFrame) -> np.ndarray:
    scaled = trained.scaler.transform(feature_frame[trained.feature_columns].values)
    with torch.no_grad():
        scores = trained.model(torch.tensor(scaled, dtype=torch.float32)).squeeze().cpu().numpy()
    return np.atleast_1d(scores)


def save_ranker(trained: TrainedRanker, path: Path) -> None:
    payload = {
        "state_dict": trained.model.state_dict(),
        "scaler_mean": trained.scaler.mean_,
        "scaler_scale": trained.scaler.scale_,
        "scaler_var": trained.scaler.var_,
        "scaler_n_features_in": trained.scaler.n_features_in_,
        "scaler_n_samples_seen": trained.scaler.n_samples_seen_,
        "feature_columns": trained.feature_columns,
    }
    torch.save(payload, path)


def load_ranker(path: Path) -> TrainedRanker:
    payload = torch.load(path, map_location=torch.device("cpu"), weights_only=False)
    model = PersonalizedRanker(len(payload["feature_columns"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()

    scaler = StandardScaler()
    scaler.mean_ = payload["scaler_mean"]
    scaler.scale_ = payload["scaler_scale"]
    scaler.var_ = payload["scaler_var"]
    scaler.n_features_in_ = payload["scaler_n_features_in"]
    scaler.n_samples_seen_ = payload["scaler_n_samples_seen"]

    return TrainedRanker(model=model, scaler=scaler, feature_columns=payload["feature_columns"])
