from __future__ import annotations

import pandas as pd


def split_interactions_by_time(
    interactions: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if interactions.empty:
        return interactions.copy(), interactions.copy(), interactions.copy()

    ordered = interactions.sort_values("timestamp").reset_index(drop=True)
    train_end = int(len(ordered) * train_ratio)
    val_end = int(len(ordered) * (train_ratio + val_ratio))

    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()
    return train_df, val_df, test_df

