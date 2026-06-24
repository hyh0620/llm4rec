from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm4rec.data_generation import load_synthetic_dataset
from llm4rec.indexing import build_vector_index


def main():
    bundle = load_synthetic_dataset()
    _, index = build_vector_index(bundle.contents, local_files_only=False)
    print(f"已构建内容向量索引，向量数：{index.ntotal}")


if __name__ == "__main__":
    main()
