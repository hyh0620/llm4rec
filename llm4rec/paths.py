from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
GENERATED_DATA_DIR = DATA_DIR / "generated"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

SYNTHETIC_CONTENT_PATH = GENERATED_DATA_DIR / "synthetic_contents.csv"
SYNTHETIC_USERS_PATH = GENERATED_DATA_DIR / "synthetic_users.json"
SYNTHETIC_INTERACTIONS_PATH = GENERATED_DATA_DIR / "synthetic_interactions.csv"
CONTENT_EMBEDDINGS_PATH = GENERATED_DATA_DIR / "content_embeddings.npy"
CONTENT_INDEX_PATH = GENERATED_DATA_DIR / "content_index.faiss"
CONTENT_ID_MAP_PATH = GENERATED_DATA_DIR / "content_id_map.txt"
RANKER_MODEL_PATH = MODELS_DIR / "personalized_ranker.pt"
EVAL_JSON_PATH = REPORTS_DIR / "offline_eval_report.json"
EVAL_MARKDOWN_PATH = REPORTS_DIR / "offline_eval_report.md"
# Historical compatibility cleanup targets retained only so old generated
# artifacts can be ignored or cleaned without reintroducing legacy naming.
LEGACY_DATA_FILES = [
    DATA_DIR / "mini_youtube8m.csv",
    DATA_DIR / "user_behavior.json",
    DATA_DIR / "train_ctr_samples.csv",
    DATA_DIR / "video_embeddings.npy",
    DATA_DIR / "video_embeddings.faiss",
    DATA_DIR / "video_id_map.txt",
]


def ensure_directories() -> None:
    GENERATED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
