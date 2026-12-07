# 数据集+架构介绍

整体流程为：数据处理（`data`）→ Query 构造（`query_builder`）→ 检索（`retriever`）→ 生成（`generator`）→ 评测（`evaluator`）
下面分步介绍

## 1. 数据和数据处理

我们使用的数据集为MTRAG，原始数据中，`mtrag-human/` 提供人工多轮对话和标注，`corpora/` 提供检索用的文档和段落。一篇文档（document）可以切成多个段落（passages）。

数据覆盖 4 个领域：`clapnq`（百科问答）、`cloud`（IBM Cloud 技术文档）、`fiqa`（金融问答）、`govt`（美国政府网站文档）。共 110 组对话、842 轮问题，其中 777 轮标注了相关段落。

### 处理后的数据放在哪里

- **本地调试**用 `data/processed/smoke_govt/`。其中有 2 组对话、14 轮问题，候选语料包含全部 20 个标注相关段落和 2,000 个干扰段落。
- **全量实验**用 `data/processed/all/` 中的问题和标注。检索语料按领域分别存放在 `clapnq/`、`cloud/`、`fiqa/`、`govt/`。

### 核心文件怎么用

| 文件 | 内容与用途 |
| --- | --- |
| `conversations.jsonl` | 每行是一轮任务，包含任务 ID（`task_id`）、领域（`domain`）、历史对话（`history`）、当前问题（`current_query`）和参考答案（`gold_answers`）。 |
| `corpus_passages.jsonl` | 官方切好的段落。Query 重写和默认检索实验都用它建索引。 |
| `corpus_documents.jsonl` | 完整文档。比较不同切块大小时，从这里读取原文并重新切分。 |
| `qrels.json` | 每道题对应的相关段落 ID 和相关性标注，用于评测段落检索。 |
| `qrels_doc.json` | 文档级相关性标注。重新切块后段落 ID 会变化，仍可用原始文档 ID 评测检索效果。 |

### 检索路由与模块交接

全量检索根据每道题的 `domain` 选择对应领域的索引。各模块通过 JSONL 文件传递结果，每行一条任务记录，用同一个 `task_id` 对齐：`conversations` → `queries` → `retrieved` → `answers`。

## 2. Query 构造

`src/query_builder/methods.py` 提供四种构造检索问题的方法。

| 方法 | 如何构造 Query |
| --- | --- |
| `current_turn` | 直接使用当前轮的用户问题，作为基线。 |
| `history_concat` | 默认取最近最多 4 条历史用户提问，按顺序与当前问题拼接。 |
| `llm_rewrite` | 把最近最多 6 条历史消息和当前问题交给大模型，改写成可独立理解的检索问题。没有历史消息时直接用原问题。 |
| `official_rewrite` | 读取预处理时保存在 `metadata.official_rewrite` 中的官方改写，用于对照。 |

## 3. 检索层（retriever）

检索器根据 Query 从语料中找出最相关的 K 个段落，按排名写入 `retrieved_*.jsonl`。

### 检索器接口

`BaseRetriever` 约定了四个操作：

| 方法 | 作用 |
| --- | --- |
| `build_index(corpus_path)` | 读取段落语料并建立索引。 |
| `save_index(index_dir)` | 将索引保存到磁盘。 |
| `load_index(index_dir)` | 加载已有索引，供后续检索复用。 |
| `retrieve(query, top_k=5)` | 返回排好序的段落，每段包含 `passage_id`、`doc_id`、`score`、`rank`、`title` 和 `text`。 |

### 内置检索方案

- **BM25 稀疏检索**（`bm25_retriever.py`）按查询词在段落中的匹配情况打分，同时考虑词频和段落长度。
- **BGE + FAISS 向量检索**（`dense_faiss_retriever.py`）用 `BAAI/bge-large-en-v1.5` 将问题和段落编码成归一化向量，再用 FAISS 的 `IndexFlatIP` 按内积排序。

### 自定义切块（方向 2）

`chunking.py` 从 `corpus_documents.jsonl` 读取整篇文档，按词数滑动切块。例如，`--chunk-size 256 --chunk-overlap 32` 表示每块最多 256 个词，相邻两块重叠 32 个词。新段落获得新的 `passage_id`，保留原来的 `doc_id`，因此可以用 `qrels_doc.json` 检查是否找到了相关文档。

## 4. 生成层（generator）

`prompts.py` 将系统指令、历史对话、检索段落和当前问题组织成模型输入。全量基线最多使用 5 个段落和最近 6 条历史消息。运行入口 `run_generate.py` 将每道题的答案、所用段落 ID、耗时和 token 用量写入 `answers_<run>.jsonl`。

## 5. 评测（evaluator）

`run_eval.py` 是统一评测入口。只看检索效果时，提供 `--retrieved` 和相关性标注即可；评估生成质量时，再提供 `--answers`。需要模型裁判评分时，加上 `--use-judge`。

### 检索质量

`@K` 表示只看前 K 个结果，默认分别看前 1、3、5 个。以下指标越高越好，先对每道有标注的题打分，再取平均。

| 指标 | 怎么读 |
| --- | --- |
| Recall@K（召回率） | 这道题的全部相关段落中，有多少比例出现在前 K 个结果里？ |
| Hit@K（命中率） | 前 K 个结果中只要有一个相关段落，这道题就记 1，否则记 0。 |
| MRR@K（平均倒数排名） | 看第一个相关段落排第几。排第 1 得 1 分，排第 2 得 1/2 分，前 K 个都没找到得 0 分。 |
| nDCG@K（排序质量） | 综合看相关程度和排名。越相关的段落排得越靠前，越接近理想排序，最高为 1。 |

例如，一道题有 4 个相关段落，前 5 个结果只找到了 1 个，排在第 2 位。这道题的 Recall@5 是 1/4，Hit@5 是 1，计入 MRR@5 的分数是 1/2。

做切块实验时，看文档级的 DocRecall@K、DocMRR@K 和 DocnDCG@K。评测器按检索顺序对 `doc_id` 去重，再计算这些指标。

### 答案质量

| 指标 | 怎么读 |
| --- | --- |
| Token F1 | 看生成答案和参考答案的用词重合程度，同时考虑多答了多少词、漏掉了多少词。 |
| ROUGE-L | 看两份答案中按相同顺序出现的最长公共词序列，兼顾用词和顺序。 |
| Exact Match（完全匹配） | 忽略大小写、标点、英文冠词和多余空白后，两份答案完全相同得 1，否则得 0。 |

以上三项都是越高越好。一道题有多个参考答案时，每项取该题的最高分。启用模型裁判后，另给两项 1～5 分的评分：**正确性**看答案是否正确回答了问题，**忠实度**看回答中的说法是否有检索段落支持。

### 效率

- **延迟**以毫秒计，分别统计 Query 构造、检索和生成耗时。总延迟是三者之和。P50 是中位数，P95 表示约 95% 的任务耗时不超过这个值。
- **Token 用量**记录生成答案时的输入、输出和总 token 数，可用来比较不同上下文长度带来的开销。
