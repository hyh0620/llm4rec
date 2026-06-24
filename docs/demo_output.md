# Demo Output

本文档记录 LLM4Rec 离线推荐应用原型的一次本地真实运行输出节选。

## 准备资产

命令：

```bash
python3 scripts/prepare_demo_assets.py
```

输出节选：

```text
LLM4Rec 资产准备完成
内容数：240
用户数：24
交互数：1344
时间切分：train=940 / val=202 / test=202
排序训练样本：916
模型路径：/Users/hyh/Desktop/LLM4Rec-main/models/personalized_ranker.pt
```

## 运行推荐 Demo

命令：

```bash
python3 run_chat.py --user-id user_001 --top-k 5
```

输入：

```text
我想看轻松一点的科技和旅行视频，不想看体育内容
```

输出节选：

```text
LLM4Rec 智能内容推荐应用原型
当前用户：user_001
输入偏好示例：我想看轻松一点的科技和旅行视频；不想看体育内容

你：我想看轻松一点的科技和旅行视频，不想看体育内容
推荐结果：
1. 新鲜科技内容第013期
   主题：科技 | 风格：新鲜 | 标签：科技、新鲜、效率、影视
   召回来源：query, profile | 排序分数：0.8029
   推荐理由：匹配你当前想看的科技偏好；同时避免与已选结果过度重复；同时命中了查询语义召回和用户兴趣召回。
2. 轻松旅行内容第122期
   主题：旅行 | 风格：轻松 | 标签：旅行、轻松、海边
   召回来源：query | 排序分数：0.7888
   推荐理由：匹配你当前想看的旅行偏好；同时避免与已选结果过度重复；由查询语义召回命中。
3. 搞笑游戏内容第034期
   主题：游戏 | 风格：搞笑 | 标签：游戏、搞笑、操作
   召回来源：profile | 排序分数：0.6906
   推荐理由：同时避免与已选结果过度重复；由用户兴趣召回命中。
4. 攻略旅行内容第026期
   主题：旅行 | 风格：攻略 | 标签：旅行、攻略、风景
   召回来源：query | 排序分数：0.7517
   推荐理由：匹配你当前想看的旅行偏好；同时避免与已选结果过度重复；由查询语义召回命中。
5. 新鲜科技内容第037期
   主题：科技 | 风格：新鲜 | 标签：科技、新鲜、产品、游戏
   召回来源：query | 排序分数：0.7713
   推荐理由：匹配你当前想看的科技偏好；同时避免与已选结果过度重复；由查询语义召回命中。
```

## 运行离线评估

命令：

```bash
python3 scripts/evaluate_offline.py
```

输出节选：

```text
离线评估完成
JSON 报告：/Users/hyh/Desktop/LLM4Rec-main/reports/offline_eval_report.json
Markdown 报告：/Users/hyh/Desktop/LLM4Rec-main/reports/offline_eval_report.md
semantic_only {'Recall@K': 0.3614, 'NDCG@K': 0.2822, 'MRR': 0.2563, 'coverage_rate': 0.4375, 'avg_latency_ms': 54.36, 'avg_topic_diversity': 0.6267, 'evaluated_cases': 202}
full_pipeline {'Recall@K': 0.5396, 'NDCG@K': 0.4266, 'MRR': 0.3889, 'coverage_rate': 0.425, 'avg_latency_ms': 41.61, 'avg_topic_diversity': 0.903, 'evaluated_cases': 202}
```
