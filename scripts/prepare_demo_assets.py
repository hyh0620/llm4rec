from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm4rec.data_generation import GLOBAL_SEED, generate_and_save
from llm4rec.data_split import split_interactions_by_time
from llm4rec.indexing import build_vector_index
from llm4rec.paths import RANKER_MODEL_PATH, ensure_directories
from llm4rec.ranking import build_training_frame, save_ranker, train_ranker


def main():
    ensure_directories()
    bundle = generate_and_save(seed=GLOBAL_SEED)
    build_vector_index(bundle.contents, local_files_only=False)
    train_df, val_df, test_df = split_interactions_by_time(bundle.interactions)
    train_frame = build_training_frame(train_df, bundle.contents)
    trained = train_ranker(train_frame)
    save_ranker(trained, RANKER_MODEL_PATH)

    print("LLM4Rec 资产准备完成")
    print(f"内容数：{len(bundle.contents)}")
    print(f"用户数：{len(bundle.users)}")
    print(f"交互数：{len(bundle.interactions)}")
    print(f"时间切分：train={len(train_df)} / val={len(val_df)} / test={len(test_df)}")
    print(f"排序训练样本：{len(train_frame)}")
    print(f"模型路径：{RANKER_MODEL_PATH}")


if __name__ == "__main__":
    main()
