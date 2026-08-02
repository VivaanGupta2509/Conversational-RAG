# Evaluation Report

Generator used: `extractive (offline, no API key)`

## Summary (averaged across all turns in all conversations)

| Metric | basic | rewrite | extended |
|---|---|---|---|
| recall_at_k | 0.846 | 0.923 | 0.846 |
| precision_at_k | 0.308 | 0.333 | 0.308 |
| mrr | 0.795 | 0.846 | 0.808 |
| keyword_coverage | 0.590 | 0.692 | 0.718 |

## Isolated deltas (this is the actual ablation)

**rewrite_vs_basic (effect of query rewriting alone)**

- recall_at_k: +0.077
- precision_at_k: +0.026
- mrr: +0.051
- keyword_coverage: +0.103

**extended_vs_rewrite (effect of hybrid BM25+embeddings [+rerank] alone)**

- recall_at_k: -0.077
- precision_at_k: -0.026
- mrr: -0.038
- keyword_coverage: +0.026

## Per-turn detail (basic mode)

| Conversation | Query | Rewritten query | Retrieved | Relevant | Recall@k |
|---|---|---|---|---|---|
| conv1 | What are the pricing tiers for NimbusStack? | What are the pricing tiers for NimbusStack? | d1, d6, d14 | d1 | 1 |
| conv1 | Does the Enterprise tier include HIPAA compliance? | Does the Enterprise tier include HIPAA compliance? | d8, d15, d5 | d8 | 1 |
| conv1 | What about data retention for that tier? | What about data retention for that tier? | d7, d12, d15 | d7 | 1 |
| conv2 | How does authentication work for the API? | How does authentication work for the API? | d3, d15, d5 | d3 | 1 |
| conv2 | How often do I need to rotate it? | How often do I need to rotate it? | d1, d2, d3 | d3 | 1 |
| conv2 | Is there a rate limit I should know about? | Is there a rate limit I should know about? | d15, d1, d3 | d15 | 1 |
| conv3 | What's the uptime guarantee? | What's the uptime guarantee? | d5, d1, d3 | d5 | 1 |
| conv3 | What happens if you don't meet it? | What happens if you don't meet it? | d1, d2, d3 | d5 | 0 |
| conv3 | Can I get support during one of those? | Can I get support during one of those? | d6, d16, d2 | d16, d6 | 1 |
| conv4 | Can I restrict which regions my app deploys to? | Can I restrict which regions my app deploys to? | d4, d9, d2 | d4 | 1 |
| conv4 | Does that also apply to backups? | Does that also apply to backups? | d12, d5, d7 | d12 | 1 |
| conv5 | What triggers autoscaling? | What triggers autoscaling? | d10, d1, d3 | d10 | 1 |
| conv5 | Can I get notified before it gets there? | Can I get notified before it gets there? | d1, d2, d3 | d11 | 0 |

## Per-turn detail (rewrite mode)

| Conversation | Query | Rewritten query | Retrieved | Relevant | Recall@k |
|---|---|---|---|---|---|
| conv1 | What are the pricing tiers for NimbusStack? | What are the pricing tiers for NimbusStack? | d1, d6, d14 | d1 | 1 |
| conv1 | Does the Enterprise tier include HIPAA compliance? | Does the Enterprise tier include HIPAA compliance? | d8, d15, d5 | d8 | 1 |
| conv1 | What about data retention for that tier? | What about data retention for that tier? (regarding: enterprise tier include hipaa compliance) | d8, d7, d12 | d7 | 1 |
| conv2 | How does authentication work for the API? | How does authentication work for the API? | d3, d15, d5 | d3 | 1 |
| conv2 | How often do I need to rotate it? | How often do I need to rotate it? (regarding: authentication work api) | d3, d15, d14 | d3 | 1 |
| conv2 | Is there a rate limit I should know about? | Is there a rate limit I should know about? (regarding: often rotate regarding authentication api) | d15, d3, d14 | d15 | 1 |
| conv3 | What's the uptime guarantee? | What's the uptime guarantee? | d5, d1, d3 | d5 | 1 |
| conv3 | What happens if you don't meet it? | What happens if you don't meet it? (regarding: what's uptime guarantee service level) | d5, d1, d3 | d5 | 1 |
| conv3 | Can I get support during one of those? | Can I get support during one of those? (regarding: happens don't meet regarding service) | d6, d5, d16 | d16, d6 | 1 |
| conv4 | Can I restrict which regions my app deploys to? | Can I restrict which regions my app deploys to? | d4, d9, d2 | d4 | 1 |
| conv4 | Does that also apply to backups? | Does that also apply to backups? (regarding: restrict which regions app deployment) | d4, d12, d9 | d12 | 1 |
| conv5 | What triggers autoscaling? | What triggers autoscaling? | d10, d1, d3 | d10 | 1 |
| conv5 | Can I get notified before it gets there? | Can I get notified before it gets there? (regarding: triggers autoscaling) | d10, d1, d3 | d11 | 0 |

## Per-turn detail (extended mode)

| Conversation | Query | Rewritten query | Retrieved | Relevant | Recall@k |
|---|---|---|---|---|---|
| conv1 | What are the pricing tiers for NimbusStack? | What are the pricing tiers for NimbusStack? | d1, d4, d8 | d1 | 1 |
| conv1 | Does the Enterprise tier include HIPAA compliance? | Does the Enterprise tier include HIPAA compliance? | d8, d4, d12 | d8 | 1 |
| conv1 | What about data retention for that tier? | What about data retention for that tier? (regarding: enterprise tier include hipaa compliance) | d8, d7, d12 | d7 | 1 |
| conv2 | How does authentication work for the API? | How does authentication work for the API? | d3, d5, d15 | d3 | 1 |
| conv2 | How often do I need to rotate it? | How often do I need to rotate it? (regarding: authentication work api) | d3, d15, d9 | d3 | 1 |
| conv2 | Is there a rate limit I should know about? | Is there a rate limit I should know about? (regarding: often rotate regarding authentication api) | d15, d3, d10 | d15 | 1 |
| conv3 | What's the uptime guarantee? | What's the uptime guarantee? | d5, d11, d6 | d5 | 1 |
| conv3 | What happens if you don't meet it? | What happens if you don't meet it? (regarding: what's uptime guarantee service level) | d5, d16, d6 | d5 | 1 |
| conv3 | Can I get support during one of those? | Can I get support during one of those? (regarding: happens don't meet regarding service) | d16, d6, d5 | d16, d6 | 1 |
| conv4 | Can I restrict which regions my app deploys to? | Can I restrict which regions my app deploys to? | d4, d9, d7 | d4 | 1 |
| conv4 | Does that also apply to backups? | Does that also apply to backups? (regarding: restrict which regions app deployment) | d7, d9, d14 | d12 | 0 |
| conv5 | What triggers autoscaling? | What triggers autoscaling? | d10, d15, d16 | d10 | 1 |
| conv5 | Can I get notified before it gets there? | Can I get notified before it gets there? (regarding: triggers autoscaling) | d10, d13, d9 | d11 | 0 |
