# LLM4Rec 智能内容推荐应用原型

LLM4Rec 当前被重构为一个**可重复运行的离线推荐应用原型**。核心目标是验证一条完整、可复现实验的推荐链路，而不是包装为生产 Agent 或真实平台系统。

当前实现的主链路为：

**合成数据 → 行为反馈 → 动态兴趣画像 → 双路召回 → 个性化排序 → 多样性重排 → 推荐解释 → 离线评估**

## 项目定位

- 项目名称：`LLM4Rec 智能内容推荐应用原型`
- 运行方式：离线可运行
- 支持输入：中文自然语言偏好
- 支持能力：
  - 合成内容数据生成
  - 合成用户与带时间戳交互生成
  - 基于行为反馈的动态兴趣画像更新
  - 查询语义召回 + 用户兴趣召回
  - PyTorch 个性化排序模型
  - MMR 多样性重排
  - 模板推荐解释
  - 可选 OpenAI 兼容接口的自然语言说明增强
  - 统一离线评估

## 数据边界

本仓库中的数据**全部为可重复生成的合成 benchmark 数据**，仅用于验证推荐系统链路，不代表任何真实平台、真实用户或线上效果。

明确说明：

- 不使用 YouTube8M
- 不使用真实平台数据
- 不使用真实用户行为日志
- 不声明线上效果或生产环境指标

## 当前能力概览

| 模块 | 当前实现 |
|---|---|
| 内容数据 | 固定随机种子生成的中文合成短视频/内容数据 |
| 用户数据 | 固定随机种子生成的用户兴趣种子偏好 |
| 交互行为 | 浏览、点击、观看、喜欢、跳过，全部带时间戳 |
| 画像更新 | 喜欢/观看增强偏好，跳过降低偏好，近期行为权重更高 |
| 召回 | 查询语义召回 + 用户兴趣召回 |
| 排序 | 基于语义、兴趣、主题、热度、新鲜度等特征的个性化排序模型 |
| 重排 | MMR 多样性重排，避免高度重复内容 |
| 解释 | 默认模板解释；可选模型润色 |
| 评估 | Recall@K、NDCG@K、MRR、覆盖率、延迟、主题多样性 |

## 项目结构

```bash
LLM4Rec-main/
├── llm4rec/                       # 核心推荐原型代码
│   ├── data_generation.py         # 合成内容、用户、交互生成
│   ├── data_split.py              # 时间切分
│   ├── profile.py                 # 动态兴趣画像
│   ├── query.py                   # 中文查询意图解析
│   ├── indexing.py                # SentenceTransformer + FAISS 索引
│   ├── ranking.py                 # 个性化排序模型
│   ├── diversity.py               # MMR 多样性重排
│   ├── explanation.py             # 模板解释与可选模型说明
│   ├── recommender.py             # 双路召回 + 排序 + 重排总流程
│   ├── evaluation.py              # 离线评估
│   └── llm_optional.py            # 可选 OpenAI 接口说明增强
├── scripts/
│   ├── generate_synthetic_data.py
│   ├── build_content_index.py
│   ├── train_personalized_ranker.py
│   ├── prepare_demo_assets.py
│   └── evaluate_offline.py
├── agents/
│   └── recommender_agent.py       # 历史兼容包装，不是主链路
├── tools/
│   ├── recommend_tool.py          # 历史兼容包装，不是主链路
│   └── rec_explainer.py           # 历史兼容包装，不是主链路
├── run_chat.py                    # 离线交互式推荐 demo
├── Recall_and_Rank.py             # 历史兼容入口
├── tests/
│   └── test_pipeline.py
├── data/generated/                # 运行后生成的合成数据与索引
├── models/                        # 运行后生成的排序模型
├── reports/                       # 离线评估报告
├── requirements.txt
└── README.md
```

## 环境准备

安装依赖：

```bash
python3 -m pip install -r requirements.txt
```

如果需要可选模型说明增强，复制环境变量模板：

```bash
cp .env.example .env
```

填写：

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_API_BASE=https://api.openai.com/v1
```

没有 API Key 时，**核心推荐链路和离线评估仍然可以正常运行**。

## 生成合成数据与准备资产

一键准备：

```bash
python3 scripts/prepare_demo_assets.py
```

该命令会顺序完成：

1. 生成合成内容数据
2. 生成合成用户数据
3. 生成带时间戳的合成交互数据
4. 构建内容向量索引
5. 训练个性化排序模型

输出内容包括：

- `data/generated/synthetic_contents.csv`
- `data/generated/synthetic_users.json`
- `data/generated/synthetic_interactions.csv`
- `data/generated/content_embeddings.npy`
- `data/generated/content_index.faiss`
- `data/generated/content_id_map.txt`
- `models/personalized_ranker.pt`

## 推荐 demo

离线交互式 demo：

```bash
python3 run_chat.py --user-id user_001 --top-k 5
```

示例输入：

```text
我想看轻松一点的科技和旅行视频
不想看体育内容
```

示例输出结构：

```text
1. 轻松科技内容
   主题：科技 | 风格：轻松 | 标签：科技、轻松、AI
   召回来源：query, profile | 排序分数：0.8123
   推荐理由：与你近期喜欢的科技内容相似；匹配你当前想看的科技偏好；同时避免与已选结果过度重复。
```

如果希望在模板解释基础上使用兼容 OpenAI 接口的模型做自然语言润色：

```bash
python3 run_chat.py --user-id user_001 --use-llm-explanations
```

说明：

- 该能力只是**可选说明层**
- 不参与核心召回和排序
- 不应被描述为系统核心或自主 Agent

## 离线评估

运行评估：

```bash
python3 scripts/evaluate_offline.py
```

当前对比的两条流程：

1. `semantic_only`
   - 仅语义召回
2. `full_pipeline`
   - 双路召回 + 个性化排序 + 多样性重排

离线评估任务定义：

- 以测试时间段中的**未看正反馈内容**作为目标
- 仅使用目标时间点之前的历史行为构建用户画像
- 在包含目标内容的候选池中评估 Top-K 恢复能力

评估输出：

- `reports/offline_eval_report.json`
- `reports/offline_eval_report.md`

指标说明：

- `Recall@K`：Top-K 中命中测试期正反馈内容的比例
- `NDCG@K`：考虑命中位置的排序质量
- `MRR`：第一个正确推荐结果的倒数排名
- `coverage_rate`：推荐覆盖到的内容占全集内容的比例
- `avg_latency_ms`：平均推荐耗时
- `avg_topic_diversity`：Top-K 推荐中主题去重后的平均比例

## 测试

运行测试：

```bash
python3 -m pytest
```

当前覆盖：

- 合成数据可重复生成
- 时间切分无未来信息泄漏
- 用户画像因喜欢/跳过行为发生变化
- 已观看内容会被过滤
- 多样性重排生效
- 无 API Key 时核心推荐与评估可运行

## 历史兼容说明

以下路径仅作为历史兼容层保留，不再是核心实现：

- `agents/recommender_agent.py`
- `tools/recommend_tool.py`
- `tools/rec_explainer.py`
- `Recall_and_Rank.py`

旧的 `mini_youtube8m`、`CTR`、`LangChain Agent` 主链路已经移除，不再作为项目定位或核心能力表述。

## 当前未声明的内容

以下能力**未实现**，不应写入简历或对外宣称：

- 真实平台数据训练
- 真实线上流量实验
- 生产环境 CTR 预测系统
- 多 Agent 编排
- 自主规划式 Agent 系统
- 推荐大模型训练
- SFT / RLHF / 强化学习推荐训练
- 线上业务指标提升
