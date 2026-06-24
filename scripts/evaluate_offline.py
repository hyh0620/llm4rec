from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm4rec.evaluation import evaluate_pipelines, save_evaluation_report
from llm4rec.paths import EVAL_JSON_PATH, EVAL_MARKDOWN_PATH
from llm4rec.recommender import load_assets


def main():
    assets = load_assets(local_files_only=False)
    report = evaluate_pipelines(assets, top_k=5, local_files_only=False)
    save_evaluation_report(report, EVAL_JSON_PATH, EVAL_MARKDOWN_PATH)
    print("离线评估完成")
    print(f"JSON 报告：{EVAL_JSON_PATH}")
    print(f"Markdown 报告：{EVAL_MARKDOWN_PATH}")
    for pipeline, metrics in report.items():
        print(pipeline, metrics)


if __name__ == "__main__":
    main()
