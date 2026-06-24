"""Historical compatibility entrypoint.

This file previously demonstrated the legacy recall-and-rank flow.
It now forwards to the current offline recommendation prototype for
backward compatibility with older commands.
"""

from llm4rec.recommender import load_assets, recommend


def main():
    assets = load_assets(local_files_only=False)
    results = recommend(
        assets=assets,
        user_id="user_001",
        query_text="我想看轻松一点的科技和旅行视频，不想看体育内容",
        top_k=5,
        use_llm_explanations=False,
        local_files_only=False,
    )
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
