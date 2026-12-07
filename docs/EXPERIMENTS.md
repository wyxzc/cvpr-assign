# 实验运行指南

本基线覆盖 MTRAG 的 4 个领域、110 组对话，共 842 轮。每轮直接用当前用户的原始问题作为 Query，经 BGE-large 编码后，从所属领域的 FAISS 索引检索前 5 个段落。Qwen3-8B 结合当前问题、检索段落和最近最多 6 条历史消息生成答案（用户和助手各计一条），关闭思考模式，每次最多生成 512 个 token。

## 1. 环境数据准备

在装有 uv 的 Linux/CUDA 服务器上，从项目根目录执行以下命令。

```bash
# 1. 创建 Python 3.11 虚拟环境
uv venv --python 3.11 .venv

# 2. 安装全量实验依赖
uv pip install --python .venv/bin/python --torch-backend=auto -r requirements.txt

# 3. 配置裁判模型 API Key（仅步骤 3.5b 评分时需要）
# 在项目根目录的 private.py 中设置 DEEPSEEK_API_KEY，或在终端中 export DEEPSEEK_API_KEY="..."

# 4. 下载 MTRAG 并将标准化数据写入 data/processed
git clone --depth 1 https://github.com/IBM/mt-rag-benchmark.git data/raw/mt-rag-benchmark
uv run python -m src.data.prepare_mtrag \
  --raw-dir data/raw/mt-rag-benchmark \
  --out-dir data/processed \
  --include-documents
```


## 2. 构建全部数据的默认向量索引（`BAAI/bge-large-en-v1.5` + FAISS）

各领域的索引保存在 `indexes/bge_large_en_v15/{clapnq,cloud,fiqa,govt}`。使用相同语料、切块和编码模型时，可直接复用。

```bash
# （可选）先在 govt 单域验证建库
uv run python -m src.retriever.run_retrieve \
  --retriever dense \
  --model-name BAAI/bge-large-en-v1.5 \
  --corpus-path data/processed/govt/corpus_passages.jsonl \
  --index-dir indexes/bge_large_en_v15/govt \
  --batch-size 128 \
  --build-index-only

# 构建全部 4 域（clapnq / cloud / fiqa / govt，共 36.6 万段）
uv run python -m src.retriever.run_retrieve \
  --retriever dense \
  --model-name BAAI/bge-large-en-v1.5 \
  --data-root data/processed \
  --domains clapnq cloud fiqa govt \
  --index-dir indexes/bge_large_en_v15 \
  --batch-size 128 \
  --build-index-only
```


## 3. 运行全量基线

```bash
mkdir -p results/full

# Step 3.1 生成冻结的 Baseline Query（直接使用当前问题作为query）
uv run python -m src.query_builder.run_build_queries \
  --conversations data/processed/all/conversations.jsonl \
  --method current_turn \
  --output results/full/queries_current_turn.jsonl

# Step 3.2 BGE-large + FAISS 使用query进行 Top-5 检索（会按题目所属域自动路由）
uv run python -m src.retriever.run_retrieve \
  --retriever dense \
  --model-name BAAI/bge-large-en-v1.5 \
  --data-root data/processed \
  --index-dir indexes/bge_large_en_v15 \
  --queries results/full/queries_current_turn.jsonl \
  --top-k 5 \
  --output results/full/retrieved_bge_large_current_top5.jsonl
```

**3.3** 在单独终端进入项目根目录，将 `/path/to/Qwen3-8B` 换成本地模型目录，启动 vLLM 并保持服务运行。

```bash
uv run vllm serve /path/to/Qwen3-8B \
  --served-model-name qwen3-8b \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 8192

```

**3.4** 服务就绪后，回到原终端生成答案。生成器会逐条保存答案，并在答案文件旁写入 `.run.json`。生成中断后，用原命令续跑即可。若任务、模型输入或生成配置发生变化，或历史答案缺少配套配置，请使用新的 `--output` 路径，并在评测时同步修改 `--answers`。使用 `scripts/run_baseline_full_gpu.sh` 时，可通过 `OUT_DIR` 指定新的实验目录。

```bash
uv run python -m src.generator.run_generate \
  --conversations data/processed/all/conversations.jsonl \
  --retrieved results/full/retrieved_bge_large_current_top5.jsonl \
  --provider vllm \
  --base-url http://localhost:8000/v1 \
  --model qwen3-8b \
  --disable-thinking --max-tokens 512 \
  --max-passages 5 \
  --max-history-messages 6 \
  --output results/full/answers_baseline_qwen3-8b.jsonl \
  --resume
```

**3.5a** 离线评测检索质量、答案质量、延迟和 token 用量。

```bash
uv run python -m src.evaluator.run_eval \
  --run-name baseline_bge_qwen3-8b \
  --conversations data/processed/all/conversations.jsonl \
  --qrels data/processed/all/qrels.json \
  --qrels-doc data/processed/all/qrels_doc.json \
  --retrieved results/full/retrieved_bge_large_current_top5.jsonl \
  --answers results/full/answers_baseline_qwen3-8b.jsonl \
  --output results/full/eval_baseline_bge_qwen3-8b_offline.json
```

**3.5b（可选）** 对同一批答案增加 DeepSeek 裁判评分。

在项目根目录运行。选择 `--judge-provider deepseek` 后，客户端依次查找环境变量 `DEEPSEEK_API_KEY`、`LLM_API_KEY`，再读取根目录 `private.py` 中的 `DEEPSEEK_API_KEY`。
下方命令复用 3.4 的答案和检索结果，对全部答案评分。小规模验证时可加 `--judge-max-samples 5`，并为两个输出文件另取文件名。沿用同一模型和 `--judge-cache` 跑全量时，已缓存的相同答案和检索结果会直接复用。

```bash
uv run python -m src.evaluator.run_eval \
  --run-name baseline_bge_qwen3-8b \
  --conversations data/processed/all/conversations.jsonl \
  --qrels data/processed/all/qrels.json \
  --qrels-doc data/processed/all/qrels_doc.json \
  --retrieved results/full/retrieved_bge_large_current_top5.jsonl \
  --answers results/full/answers_baseline_qwen3-8b.jsonl \
  --use-judge --judge-provider deepseek --judge-model deepseek-flash \
  --judge-cache results/cache/llm_judge_cache.json \
  --output results/full/eval_baseline_bge_qwen3-8b.json \
  --details-output results/full/details_baseline_bge_qwen3-8b.jsonl
```
