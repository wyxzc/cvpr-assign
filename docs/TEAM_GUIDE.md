# 团队协作指南

本项目采用标准 JSONL 文件契约解耦：已冻结统一数据集（`IBM/mt-rag-benchmark`，共 4 个域、110 组多轮对话、842 轮任务）、默认检索器、默认生成器与统一评测脚本。
成员各自实现方法、运行对照实验并可用统一脚本出分。JSONL 是程序之间的输入输出，每行对应一道题。保留数据集原有的 `task_id`，后续步骤才能将同一题的查询、检索结果和答案对齐。

---

## 一、环境准备

1. **创建虚拟环境并安装依赖**
   全量实验使用Linux服务器。使用uv管理，在项目根目录创建 Python 3.11 虚拟环境并安装依赖。

   ```bash
   uv venv --python 3.11 .venv
   uv pip install --python .venv/bin/python --torch-backend=auto -r requirements.txt
   ```

   后续在项目根目录用 `uv run` 运行实验。

2. **准备标准化数据**：
   仓库中不包含原始数据和处理后的数据，这一步拉取原始数据，运行数据处理脚本，获得processed数据，之后实验都在processed上做。
   ```bash
   git clone --depth 1 https://github.com/IBM/mt-rag-benchmark.git data/raw/mt-rag-benchmark
   uv run python -m src.data.prepare_mtrag --raw-dir data/raw/mt-rag-benchmark --out-dir data/processed --include-documents
   ```

   查看对话样本（可选，熟悉数据）：
   ```bash
   uv run python -m src.data.inspect_data --data-dir data/processed/govt --conv-index 0 --max-turns 5
   ```


## 二、方向 1 任务说明（对话 Query 构造与重写）

### 工作目录
* 工作目录：`src/query_builder/`
* 比较已有方法时，切换 `--method` 即可。开发新方法时，在 `methods.py` 中实现如何从当前问题和历史生成 `QueryRecord`，在 `create_query_builder` 和 `run_build_queries.py` 的方法选项中注册。运行入口会自动写出 JSONL。
* 已有基线可直接运行参考（见 `src/query_builder/methods.py`）：
  * `current_turn`（当前轮原句）
  * `history_concat`（历史拼接）
  * `llm_rewrite`（基础 LLM 改写模板）
  * `official_rewrite`（MTRAG 官方参考改写，可作为上界参考）

### 验证 Query 重写的检索效果

可以根据原句和改写后query，比较两份 `eval.json` 中的 Recall@5、MRR@5 和 nDCG@5，分别看相关段落的覆盖率、首个相关段落的排名和整体排序质量。这个对照只需运行到检索评测，无需启动生成模型。可以在获得较好效果后再测试在回答上的整体评价。

### 模块输出（`queries_<方法名>.jsonl`）
每行一条 JSON，必须包含以下字段：
```json
{
  "task_id": "5b2404d71f9ff7edabddb3b1a8b329e7<::>3",
  "domain": "govt",
  "query": "Is the same three-day supply recommendation applicable for earthquakes?",
  "method": "my_rewrite_v1",
  "latency_ms": 312.5,
  "prompt_tokens": 180,
  "completion_tokens": 18
}
```


## 三、方向 2 任务说明（检索与效率优化）

### 工作目录
* 工作目录：`src/retriever/`
* 比较已有设置时，可直接调整 `--top-k` 等参数。开发新检索方法时，在此目录实现召回、融合或重排逻辑，并接入 `run_retrieve.py`。复用现有入口即可按统一格式输出排好序的段落。
* 已有基线与工具：
  * `src/retriever/bm25_retriever.py`（稀疏检索基线）
  * `src/retriever/dense_faiss_retriever.py`（`sentence-transformers` + `FAISS` 向量检索基线，默认 `BAAI/bge-large-en-v1.5`）
  * `src/retriever/chunking.py`（**文档重切块工具**）：
    * **提示**：MTRAG 官方 `qrels.json` 对齐的是官方 `passage_level` 切分。做 **Top-K / Embedding / Reranker / 上下文长度** 实验时，直接使用 `corpus_passages.jsonl` + `qrels.json` 计算精确段落级 `Recall@K / MRR / nDCG`；
    * 做 **`Chunk Size` 对比实验**（如 128/256/512/1024）时，对 `corpus_documents.jsonl` 运行 `src/retriever/chunking.py` 重切块（自动保留每块的原始 `doc_id`），然后用统一评测脚本的 `--qrels-doc data/processed/<split>/qrels_doc.json` 计算文档级 `DocRecall@K / DocMRR@K / DocnDCG@K` + 下游生成质量
  * **上下文长度对比**：生成脚本 `src/generator/run_generate.py` 已存在`--max-passages`、`--max-history-messages`、`--max-total-context-chars` ，可直接控制输入长度并自动记录 `prompt_tokens` 与生成耗时

### 模块输出（`retrieved_<方案名>.jsonl`）

每行一条 JSON，必须包含以下字段：

```json
{
  "task_id": "5b2404d71f9ff7edabddb3b1a8b329e7<::>3",
  "domain": "govt",
  "query": "...",
  "retriever_name": "hybrid_bge_rerank_top3",
  "latency_ms": 28.4,
  "query_latency_ms": 0.0,
  "retrieved_passages": [
    {
      "passage_id": "c8db6e06ff46669e-50302-52227",
      "doc_id": "c8db6e06ff46669e",
      "score": 0.8732,
      "rank": 1,
      "title": "...",
      "text": "..."
    }
  ]
}
```
