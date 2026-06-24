from __future__ import annotations

import json

from llm4rec.llm_optional import maybe_generate_llm_explanation


def build_template_explanation(
    row: dict,
    user_profile: dict,
    positive_query_topics: list[str],
) -> str:
    reasons: list[str] = []
    topic = row["topic"]

    if topic in user_profile.get("positive_topics", []):
        reasons.append(f"与你近期喜欢的{topic}内容相似")

    overlap_topics = [value for value in positive_query_topics if value == topic]
    if overlap_topics:
        reasons.append(f"匹配你当前想看的{topic}偏好")

    if row.get("diversity_selected"):
        reasons.append("同时避免与已选结果过度重复")

    if row.get("source_flags"):
        if "query" in row["source_flags"] and "profile" in row["source_flags"]:
            reasons.append("同时命中了查询语义召回和用户兴趣召回")
        elif "query" in row["source_flags"]:
            reasons.append("由查询语义召回命中")
        elif "profile" in row["source_flags"]:
            reasons.append("由用户兴趣召回命中")

    if not reasons:
        reasons.append("与近期行为画像存在一定相关性")

    return "；".join(reasons) + "。"


def maybe_upgrade_explanation(
    row: dict,
    user_profile: dict,
    query_text: str,
    use_llm: bool,
) -> str:
    template = build_template_explanation(row, user_profile, row.get("query_topics", []))
    if not use_llm:
        return template

    prompt = (
        f"用户请求：{query_text}\n"
        f"用户画像：{user_profile.get('profile_text', '无')}\n"
        f"推荐内容标题：{row['title']}\n"
        f"推荐内容主题：{row['topic']}\n"
        f"推荐内容风格：{row['style']}\n"
        f"推荐内容标签：{', '.join(json.loads(row['tags']) if isinstance(row['tags'], str) else row['tags'])}\n"
        f"模板理由：{template}\n"
        "请基于以上信息输出一句简洁中文推荐理由。不要编造未提供的事实。"
    )
    generated = maybe_generate_llm_explanation(prompt)
    return generated or template

