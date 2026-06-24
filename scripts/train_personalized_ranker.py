from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm4rec.data_generation import load_synthetic_dataset
from llm4rec.data_split import split_interactions_by_time
from llm4rec.paths import RANKER_MODEL_PATH
from llm4rec.ranking import build_training_frame, save_ranker, train_ranker


def main():
    bundle = load_synthetic_dataset()
    train_df, _, _ = split_interactions_by_time(bundle.interactions)
    train_frame = build_training_frame(train_df, bundle.contents)
    trained = train_ranker(train_frame)
    save_ranker(trained, RANKER_MODEL_PATH)
    print(f"已训练个性化排序模型：{RANKER_MODEL_PATH}")
    print(f"训练样本数：{len(train_frame)}")


if __name__ == "__main__":
    main()
