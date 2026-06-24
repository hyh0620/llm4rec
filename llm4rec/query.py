from __future__ import annotations

from llm4rec.schemas import QueryIntent, unique_preserve_order


TOPIC_SYNONYMS = {
    "科技": ["科技", "数码", "ai", "人工智能", "技术", "芯片", "电子"],
    "旅行": ["旅行", "旅游", "出游", "citywalk", "攻略", "风景"],
    "体育": ["体育", "运动", "足球", "篮球", "跑步", "健身比赛"],
    "美食": ["美食", "吃", "探店", "做饭", "烘焙", "甜品"],
    "宠物": ["宠物", "猫", "猫咪", "狗", "萌宠"],
    "音乐": ["音乐", "唱歌", "乐器", "歌单", "演出"],
    "影视": ["影视", "电影", "电视剧", "剧集", "综艺"],
    "教育": ["教育", "学习", "知识", "课程", "考试"],
    "健康": ["健康", "睡眠", "营养", "养生", "冥想"],
    "游戏": ["游戏", "开黑", "上分", "手游", "主机"],
    "职场": ["职场", "工作", "面试", "汇报", "晋升"],
    "家居": ["家居", "收纳", "装修", "布置", "改造"],
}

STYLE_SYNONYMS = {
    "轻松": ["轻松", "放松", "治愈", "下饭", "日常"],
    "深度": ["深度", "硬核", "分析", "系统", "拆解"],
    "新鲜": ["新鲜", "最新", "热点", "趋势"],
    "搞笑": ["搞笑", "有趣", "好笑", "轻松一点"],
    "攻略": ["攻略", "指南", "怎么做", "推荐一下"],
}

NEGATION_MARKERS = ["不想看", "不要", "别给我", "排除", "避开", "不要看"]


def _extract_matches(text: str, vocabulary: dict[str, list[str]]) -> list[str]:
    matched = []
    lowered = text.lower()
    for canonical, synonyms in vocabulary.items():
        if any(synonym.lower() in lowered for synonym in synonyms):
            matched.append(canonical)
    return unique_preserve_order(matched)


def parse_query_intent(text: str) -> QueryIntent:
    normalized = text.strip()
    positive_topics = _extract_matches(normalized, TOPIC_SYNONYMS)
    positive_styles = _extract_matches(normalized, STYLE_SYNONYMS)
    negative_topics: list[str] = []
    negative_styles: list[str] = []

    for marker in NEGATION_MARKERS:
        if marker in normalized:
            neg_span = normalized.split(marker, 1)[1]
            negative_topics.extend(_extract_matches(neg_span, TOPIC_SYNONYMS))
            negative_styles.extend(_extract_matches(neg_span, STYLE_SYNONYMS))

    positive_topics = [topic for topic in positive_topics if topic not in negative_topics]
    positive_styles = [style for style in positive_styles if style not in negative_styles]

    return QueryIntent(
        raw_text=normalized,
        positive_topics=unique_preserve_order(positive_topics),
        negative_topics=unique_preserve_order(negative_topics),
        positive_styles=unique_preserve_order(positive_styles),
        negative_styles=unique_preserve_order(negative_styles),
    )

