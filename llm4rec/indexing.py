from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

from llm4rec.paths import (
    CONTENT_EMBEDDINGS_PATH,
    CONTENT_ID_MAP_PATH,
    CONTENT_INDEX_PATH,
    SYNTHETIC_CONTENT_PATH,
    ensure_directories,
)


EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def build_content_text(contents: pd.DataFrame) -> pd.Series:
    return contents.apply(
        lambda row: f"{row['title']}。{row['description']}。主题：{row['topic']}。风格：{row['style']}。标签：{row['tags']}",
        axis=1,
    )


@lru_cache(maxsize=2)
def load_embedding_model(local_files_only: bool = False) -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=local_files_only)


def build_vector_index(contents: pd.DataFrame, local_files_only: bool = False) -> tuple[np.ndarray, faiss.Index]:
    ensure_directories()
    model = load_embedding_model(local_files_only=local_files_only)
    texts = build_content_text(contents)
    embeddings = model.encode(texts.tolist(), convert_to_numpy=True, show_progress_bar=True).astype("float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    np.save(CONTENT_EMBEDDINGS_PATH, embeddings)
    faiss.write_index(index, str(CONTENT_INDEX_PATH))
    CONTENT_ID_MAP_PATH.write_text("\n".join(contents["content_id"].tolist()) + "\n", encoding="utf-8")
    return embeddings, index


def load_vector_index() -> tuple[np.ndarray, faiss.Index, list[str]]:
    embeddings = np.load(CONTENT_EMBEDDINGS_PATH)
    index = faiss.read_index(str(CONTENT_INDEX_PATH))
    content_ids = CONTENT_ID_MAP_PATH.read_text(encoding="utf-8").strip().splitlines()
    return embeddings, index, content_ids


def ensure_vector_index(contents: pd.DataFrame, local_files_only: bool = False) -> tuple[np.ndarray, faiss.Index, list[str]]:
    if CONTENT_EMBEDDINGS_PATH.exists() and CONTENT_INDEX_PATH.exists() and CONTENT_ID_MAP_PATH.exists():
        return load_vector_index()
    embeddings, index = build_vector_index(contents, local_files_only=local_files_only)
    return embeddings, index, contents["content_id"].tolist()


def load_contents() -> pd.DataFrame:
    return pd.read_csv(SYNTHETIC_CONTENT_PATH)
