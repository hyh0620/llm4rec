from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm4rec.data_generation import GLOBAL_SEED, generate_and_save


def main():
    bundle = generate_and_save(seed=GLOBAL_SEED)
    print(f"已生成合成内容数据：{len(bundle.contents)} 条")
    print(f"已生成合成用户数据：{len(bundle.users)} 个")
    print(f"已生成合成交互数据：{len(bundle.interactions)} 条")


if __name__ == "__main__":
    main()
