# 多轮对话检索增强生成（MTRAG）研究项目框架

基于 **IBM `mt-rag-benchmark`**（4 领域：ClapNQ / Cloud / FiQA / Govt，共 110 组多轮对话、842 轮任务）构建的**低耦合、全链路可评测**多轮对话 RAG 基础底座。

---

## 1. 项目架构

```text
.
├── data/
│   ├── raw/mt-rag-benchmark/        # 原始数据
│   └── processed/                   # 标准化数据
│       ├── {clapnq,cloud,fiqa,govt}/
│       │   ├── conversations.jsonl  # 对话任务
│       │   ├── qrels.json           # 段落相关性标注
│       │   ├── qrels_doc.json       # 文档相关性标注
│       │   ├── corpus_passages.jsonl
│       │   └── corpus_documents.jsonl
│       ├── all/                     # 全量任务与标注
│       └── smoke_govt/              # 冒烟测试子集
├── configs/
│   ├── smoke_deepseek.yaml          # BM25 + DeepSeek
│   └── full_qwen7b_bge_large.yaml   # BGE + Qwen2.5-7B
├── src/
│   ├── run_pipeline.py              # 按配置运行实验
│   ├── schemas.py                   # JSONL 格式定义与校验
│   ├── io_utils.py                  # JSON 和 JSONL 读写
│   ├── llm_client.py                # 模型 API 客户端
│   ├── data/                        # 数据准备
│   │   ├── prepare_mtrag.py         # 预处理与子集生成
│   │   └── inspect_data.py          # 查看数据样本
│   ├── query_builder/               # Query 构造与重写
│   │   ├── base.py                  # Query 构造接口
│   │   ├── methods.py               # Query 构造方法
│   │   └── run_build_queries.py     # 批量生成 Query
│   ├── retriever/                   # 段落检索
│   │   ├── base.py                  # 检索器接口
│   │   ├── bm25_retriever.py        # BM25 稀疏检索
│   │   ├── dense_faiss_retriever.py # BGE + FAISS 向量检索
│   │   ├── chunking.py              # 文档切块
│   │   └── run_retrieve.py          # 建索引与检索
│   ├── generator/                   # 答案生成
│   │   ├── prompts.py               # 组装提示词与上下文
│   │   └── run_generate.py          # 批量生成答案
│   └── evaluator/                   # 实验评测
│       ├── metrics.py               # 检索与生成指标
│       ├── llm_judge.py             # 模型裁判评分
│       ├── run_eval.py              # 生成评测报告
│       └── compare_runs.py          # 汇总对比结果
├── scripts/
│   ├── run_smoke_deepseek.sh        # 冒烟测试
│   └── run_baseline_full_gpu.sh     # 全量基线
├── docs/
│   ├── TEAM_GUIDE.md                # 实验与协作指南
│   ├── EXPERIMENTS.md               # 全量基线运行步骤
│   └── NOTES.md                     # 项目流程与评测指标
├── tests/                           # 单元测试
├── private.py                       # 本地 API 密钥配置
└── requirements.txt                 # 项目依赖
```

---

## 2. 快速开始：Smoke Test

可通过Smoke Test低成本验证全流程。默认取 `govt` 子集的前 6 轮问题，对比原始问题和 DeepSeek 改写后的query。两组都用 BM25 检索前 5 个段落，再由 DeepSeek API 生成答案并评分，用来验证从 Query 构造到评测的整条流程。

**1. 创建环境。** 克隆本项目后，进入仓库根目录，使用uv管理环境，然后执行：

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --torch-backend=auto -r requirements.txt
```

**2. 下载并处理数据。** 预处理会自动生成 `data/processed/smoke_govt/`，其中包含 2 组对话（共 14 轮）、用于建索引的 2,020 个候选段落，以及用于评测的相关性标注。

```bash
git clone --depth 1 https://github.com/IBM/mt-rag-benchmark.git data/raw/mt-rag-benchmark
uv run python -m src.data.prepare_mtrag \
  --raw-dir data/raw/mt-rag-benchmark \
  --out-dir data/processed --include-documents
```

**3. 配置 DeepSeek API Key。** 在项目根目录新建 `private.py`，填入自己的密钥：
根据自己的情况配置。

```python
DEEPSEEK_API_KEY = "你的 DeepSeek API Key"
```

**4. 运行并查看结果。** 在项目根目录执行：

```bash
bash scripts/run_smoke_deepseek.sh
```

首次运行会自动建立 BM25 索引。完成后打开 `results/smoke_deepseek/comparison.md`，即可对比两种 Query 的检索指标、答案质量和裁判评分。

---

## 3. 详细文档导航

- [项目笔记](docs/NOTES.md)：数据文件、模块流程与评测指标等的详细介绍。
- [团队指南](docs/TEAM_GUIDE.md)：后续协作请参考。
- [全量实验指南](docs/EXPERIMENTS.md)：基础全量实验的过程。

---

## 4. 安全与协作提醒

* `private.py` 已列入 `.gitignore`，**切勿强制提交 API Key 到 Git 仓库**；
* `data/raw/`、`data/processed/`、`indexes/` 体积较大，默认不纳入 Git 版本控制，按 `docs/TEAM_GUIDE.md` 一行命令即可重建完全一致的冻结数据。
