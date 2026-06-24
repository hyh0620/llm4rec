import argparse
import json

from llm4rec.recommender import load_assets, recommend


def format_results(results) -> str:
    if results.empty:
        return "未找到符合条件的推荐结果。"

    lines = []
    for idx, row in enumerate(results.itertuples(index=False), start=1):
        tags = json.loads(row.tags) if isinstance(row.tags, str) else row.tags
        lines.append(f"{idx}. {row.title}")
        lines.append(f"   主题：{row.topic} | 风格：{row.style} | 标签：{'、'.join(tags)}")
        lines.append(f"   召回来源：{', '.join(row.source_flags)} | 排序分数：{row.rank_score:.4f}")
        lines.append(f"   推荐理由：{row.explanation}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="LLM4Rec 智能内容推荐应用原型")
    parser.add_argument("--user-id", default="user_001", help="用于离线画像构建的用户 ID")
    parser.add_argument("--top-k", type=int, default=5, help="返回推荐数量")
    parser.add_argument("--use-llm-explanations", action="store_true", help="如果已配置 OpenAI，则使用模型润色推荐理由")
    args = parser.parse_args()

    assets = load_assets(local_files_only=False)
    print("LLM4Rec 智能内容推荐应用原型")
    print(f"当前用户：{args.user_id}")
    print("输入偏好示例：我想看轻松一点的科技和旅行视频；不想看体育内容\n")

    while True:
        user_input = input("你：").strip()
        if user_input.lower() in {"q", "quit", "exit", "退出"}:
            print("已退出。")
            break

        results = recommend(
            assets=assets,
            user_id=args.user_id,
            query_text=user_input,
            top_k=args.top_k,
            use_llm_explanations=args.use_llm_explanations,
            local_files_only=False,
        )
        print("推荐结果：")
        print(format_results(results))
        print()


if __name__ == "__main__":
    main()
