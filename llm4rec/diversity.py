from __future__ import annotations

import json

import pandas as pd


def _jaccard_similarity(tags_a: list[str], tags_b: list[str]) -> float:
    set_a = set(tags_a)
    set_b = set(tags_b)
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def mmr_rerank(candidates: pd.DataFrame, top_k: int = 10, lambda_weight: float = 0.75) -> pd.DataFrame:
    if candidates.empty:
        return candidates.copy()

    working = candidates.copy().reset_index(drop=True)
    selected_indices: list[int] = []
    remaining_indices = list(range(len(working)))

    while remaining_indices and len(selected_indices) < top_k:
        best_idx = None
        best_score = None
        for idx in remaining_indices:
            row = working.iloc[idx]
            relevance = float(row["rank_score"])
            tags = json.loads(row["tags"]) if isinstance(row["tags"], str) else row["tags"]
            diversity_penalty = 0.0
            if selected_indices:
                similarities = []
                for selected_idx in selected_indices:
                    selected_tags = working.iloc[selected_idx]["tags"]
                    selected_tags = json.loads(selected_tags) if isinstance(selected_tags, str) else selected_tags
                    similarities.append(_jaccard_similarity(tags, selected_tags))
                diversity_penalty = max(similarities)

            mmr_score = lambda_weight * relevance - (1.0 - lambda_weight) * diversity_penalty
            if best_score is None or mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)

    selected = working.iloc[selected_indices].copy().reset_index(drop=True)
    selected["diversity_selected"] = True
    return selected

