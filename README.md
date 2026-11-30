# 保研政策 RAG

一个面向院系推免细则、可本地运行、带可读来源引用和可复现评测的 RAG 项目。

## 目录

- [项目简介](#项目简介)
- [架构](#架构)
- [快速开始](#快速开始)
- [本地版](#本地版)
- [配置](#配置)
- [真实语料实测](#真实语料实测)
- [评测结果](#评测结果)
- [测试](#测试)
- [已知限制](#已知限制)
- [目录](#目录)
- [许可证](#许可证)

## 项目简介

项目不依赖 LangChain、向量数据库或深度学习框架：默认使用自写 BM25、中文分词和启发式加权；LLM 与 embedding 都是可选能力。

## 架构

```mermaid
flowchart LR
    A[PDF / DOCX / MD 语料] --> B[文件哈希与增量清单]
    B --> C[解析为章节或页级父块]
    C --> D[400-700 字子块]
    D --> E[自写 BM25 索引]
    D --> F[可选 embedding]
    Q[用户问题] --> G[BM25 + 院校/年份/标题启发式]
    F --> H[可选向量混合召回]
    G --> H
    H --> I[可选 LLM 重排]
    I --> J[无 Key: 抽取式答案]
    I --> K[有 Key: OpenAI 兼容 LLM 答案]
    J --> L[答案 + 文件/页码/章节引用]
    K --> L
    L --> M[golden_dev / golden_test 评测]
```

## 快速开始

要求 Python 3.11+；本项目已在 Python 3.14.7 上实测。

真实政策 PDF、DOCX、MD 受版权和体积限制，不随仓库分发。语料需自行准备，并通过环境变量 `BAOYAN_CORPUS_DIR` 或 `ingest.py --data <目录>` 指定。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env

$env:BAOYAN_CORPUS_DIR = "D:\path\to\your\corpus"
.\.venv\Scripts\python.exe ingest.py --data "$env:BAOYAN_CORPUS_DIR"
.\.venv\Scripts\python.exe ask.py --question "上海理工大学直博生一次性资助金额是多少？"
.\.venv\Scripts\python.exe eval.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe tools\verify.py
```

验证入口以 `python tools/verify.py` 为主；本机没有 `make`，该命令会运行 pytest，并在 `examples/` 的合成语料上完成端到端 ingest 与 ask。安装了 Make 的环境也可以使用 `make ingest DATA="D:/path/to/your/corpus"`、`make ask Q="..."`、`make eval`、`make test` 和 `make verify`。Windows 环境使用 Make 时需确保 `python` 指向虚拟环境。

`ask.py` 先用 `--top-k` 取回候选，再用 `--min-score` 过滤；阈值默认是 `0`。例如 `ask.py --question "云岭大学英语六级和绩点要求是什么？" --top-k 3 --min-score 0` 只保留正相关片段，引用列表不会混入负分片段。所有候选都被过滤掉时，回答会说明“在现有语料中没有找到与……直接相关的依据”，不会声称语料之外不存在答案。

合成语料演示的关键输出：

```text
问题：云岭大学英语六级和绩点要求是什么？
模式：extractive

答案：
- 云岭大学2027年推免生遴选办法 一、基本条件 专业平均绩点不得低于3.20,全国大学英语六级成绩不得低于425分。 [1]

引用来源：
[1] 云岭大学 · 云岭大学2027年推免生遴选办法 · 第1节 · （源文件：policy_b.docx） | 得分 1.5957 | BM25 4.9452 | 启发式 0.5957
```

阈值调高到没有任何候选可保留时：

```text
问题：火星基地的招生名额是多少？
模式：extractive

答案：
在现有语料中没有找到与“火星基地的招生名额是多少？”直接相关的依据。
```

## 本地版

**双击仓库根目录的 `启动.bat`** 即可启动服务并自动打开浏览器。脚本会检查 `.venv`，启动默认监听 `127.0.0.1:8765` 的本地 Web 服务，然后打开 `http://127.0.0.1:8765/`。不要直接双击打开 `web/index.html`，页面必须通过本地 HTTP 服务访问。

命令行方式（备选）：

```powershell
.\.venv\Scripts\python.exe serve.py
```

可以通过 `--port` 换端口，通过 `--index` 指定已构建的索引目录：

```powershell
.\.venv\Scripts\python.exe serve.py --port 8765 --index .\index
```

前端会把问题、可选的 DeepSeek Key、学校和年份筛选发送给本机服务。服务只把请求体中的 Key 用于当次 DeepSeek 调用，不读取环境变量，不写日志，也不落盘；没有 Key 或模型调用失败时，自动返回“原文片段模式”的抽取式答案。索引和语料只在本机读取，使用 DeepSeek 时问题与命中片段会发送到 DeepSeek API，不经过第三方中转。

接口为 `GET /api/meta` 和 `POST /api/ask`；请求体上限为 1MB。服务不会绑定 `0.0.0.0`。

## 配置

复制 `.env.example` 后按需配置：

- `RAG_LLM_BASE_URL`、`RAG_LLM_MODEL`、`RAG_LLM_API_KEY`：OpenAI 兼容的生成和重排接口。默认 `https://api.deepseek.com` 和 `deepseek-chat`。
- `RAG_EMBEDDINGS_ENABLED`：默认 `false`。需要向量混合检索时再开启。
- `RAG_EMBEDDING_BASE_URL`、`RAG_EMBEDDING_MODEL`、`RAG_EMBEDDING_API_KEY`：OpenAI 兼容 embedding 接口。
- `BAOYAN_CORPUS_DIR`：本地语料目录；未设置且未传 `--data` 时默认使用被忽略的 `data/corpus/`。

没有 LLM Key 时，`ask.py` 自动使用抽取式答案；没有 embedding 配置时，只使用 BM25 和启发式分数。

## 真实语料实测

2026-11-28 在本地自备的真实政策语料上执行：

```powershell
.\.venv\Scripts\python.exe ingest.py --data "D:\path\to\your\corpus" --force
```

| 项目 | 实测结果 |
|---|---:|
| 发现文件 | 120 |
| 可用文件 | 111（PDF 96、DOCX 13、MD 2） |
| 扫描件/无文本 | 3 |
| 损坏或解析失败 | 6 |
| 父块 | 2,231 |
| 子块 | 4,665 |
| 提取字符数 | 2,747,698 |
| 少于 400 字的子块 | 50（1.07%） |
| 超过 700 字的子块 | 0 |
| 源文件体积 | 112,809,307 bytes |
| 强制全量耗时 | 61.064 秒 |
| 索引体积 | 20,660,369 bytes（约 19.7 MiB） |

解析时会从正文、标题样式或元数据中提取政策标题，并从目录推断学校、学院和政策类型。子块按段落边界合并到目标 400-700 字；仍不足 400 字的主要是短章节或父块末尾。
标题年份与源文件名年份不一致时，以文件名年份为准修正标题，并在 `index/ingest_report.json` 的 `title_year_conflicts` 中逐条记录修正前后值。

引用格式示例：

```text
南京农业大学 · 食品科学技术学院 · 食品科技学院推荐免试研究生综合考核计分细则 · 第3页 · （源文件：附件_b9304216.docx）
```

没有页码的 DOCX 或 Markdown 会使用真实章节标题；只有章节和页码都无法识别时才回退到父块序号，不再显示无信息量的“章节：正文”。

### 未解析文件

3 份 PDF 没有可提取文本：

- `历年补充/2024届录取名单/南昌大学/校级/【录取名单】南昌大学2024年推荐免试研究生（含直博生）拟录取名单.pdf`
- `历年补充/2025届录取名单/湖南大学/校级/【录取名单】湖南大学2025年推荐免试研究生（含直博生）拟录取名单公示.pdf`
- `历年补充/2026届录取名单/湖南大学/校级/【录取名单】湖南大学2026年推荐免试研究生拟录取名单公示.pdf`

6 份附件损坏或格式与扩展名不符：

- `推荐政策/华北电力大学/校级/附件/附件_a48ca38e.docx`：`BadZipFile`
- `推荐政策/华北电力大学/校级/附件/附件_c9c30d87.pdf`：`FileDataError`
- `推荐政策/广西大学/校级/附件/附件_38a5dc2e.docx`：`BadZipFile`
- `推荐政策/广西大学/校级/附件/附件_5e4319ff.docx`：`BadZipFile`
- `推荐政策/广西大学/校级/附件/附件_86089618.docx`：`BadZipFile`
- `推荐政策/广西大学/校级/附件/附件_ddeaf310.docx`：`BadZipFile`

完整错误记录见 `reports/ingest-output.txt` 和 `index/ingest_report.json`。

## 评测结果

主指标使用 `data/golden_test.jsonl`。`test` 集与语料分离构造，题目为人工编写，不照抄原文；共 20 题，其中 17 道可回答、3 道应拒答，包含 5 道跨文档比较、5 道版本变化、5 道多跳、3 道拒答和 2 道口语化问题。

| 指标 | 实测结果 |
|---|---:|
| 题目数 | 20 |
| 可回答题数 | 17 |
| 全源 Recall@5 | 1.0000 |
| 全源 MRR | 0.5588 |
| 答案要点覆盖率 | 0.9559 |
| 答案要点全命中率 | 0.8824 |
| 引用准确率 | 1.0000 |
| 拒答准确率 | 1.0000 |
| 忠实度 | 0.9500 |

原 26 题保留为 `data/golden_dev.jsonl`，没有隐藏其高分，也不把它和 `test` 集混在一起。`dev` 集结果如下：

| 指标 | 实测结果 |
|---|---:|
| 题目数 | 26 |
| 可回答题数 | 24 |
| 全源 Recall@5 | 1.0000 |
| 全源 MRR | 1.0000 |
| 答案要点覆盖率 | 0.7500 |
| 答案要点全命中率 | 0.7500 |
| 引用准确率 | 0.9615 |
| 拒答准确率 | 0.9231 |
| 忠实度 | 0.9231 |

`test` 集的高 Recall 不等于答案质量满分：`t02` 的答案要点覆盖率为 0.75，`t11` 为 0.50；`t19` 的事实要点全部命中，但 LLM 忠实度裁判给出 0，说明裁判存在误判风险。完整逐题证据见 `reports/eval-test-glm.md` 和 `reports/eval-dev-glm.md`。

忠实度由 LLM 裁判。`glm-4-flash` 通过 OpenAI 兼容接口完成了生成、重排和裁判路径的验证。环境中的 `DEEPSEEK_API_KEY` 实测返回 HTTP 401，`deepseek-chat` 未验证；因此这些指标不能表述为 DeepSeek 实测。DeepSeek 认证失败时，程序会降级为抽取式回答，降级输出保存在 `reports/deepseek-key-test.txt`。

## 测试

`examples/` 中有 3 份合成政策文件，覆盖 Markdown、DOCX 和 PDF。测试不访问真实语料或网络，验证：

1. 三种格式的解析、切片和索引。
2. BM25 与院校/标题启发式召回。
3. 无模型抽取式回答及引用，包括 `--min-score` 过滤后的拒答。

`python tools/verify.py`（或已安装 Make 时的 `make verify`）会先跑完整 pytest，再使用临时目录在合成语料上执行 ingest 和 ask，因此不会污染真实索引，也不依赖网络。

## 已知限制

- 扫描 PDF 没有 OCR，当前明确列为未解析，不会静默跳过。
- 6 个损坏附件无法恢复；解析器会展示完整错误清单。
- 仍有 50/4,665 个短于 400 字的子块，占 1.07%；它们主要受短章节、短页或父块边界限制。
- 抽取式回答仍弱于 LLM，尤其容易受文号、日期等非答案数字干扰。
- embedding 接口已实现但未配置模型实测。
- `test` 集只有 20 题，适合作品集演示，但样本量仍不足以代表全部院校；LLM 裁判也可能误判。
- 真实语料中没有可用于同一口径比较的 2026 推荐政策，版本变化题使用可核验的 2024 与 2025 中国政法大学招生计划，不虚构 2026 数据。
- 同一文档的多个高分块可能同时进入上下文，去重粒度目前是块而不是事实句。

## 目录

```text
baoyan-policy-rag/
├── baoyan_rag/
│   ├── bm25.py
│   ├── chunking.py
│   ├── config.py
│   ├── evaluation.py
│   ├── generation.py
│   ├── index_store.py
│   ├── llm.py
│   ├── models.py
│   ├── parsing.py
│   ├── retrieval.py
│   └── text.py
├── data/golden_dev.jsonl
├── data/golden_test.jsonl
├── examples/
├── reports/
├── tests/test_smoke.py
├── tools/verify.py
├── web/index.html
├── ask.py
├── eval.py
├── ingest.py
├── serve.py
├── requirements.txt
├── Makefile
├── LICENSE
└── .env.example
```

## 许可证

本项目使用 [MIT License](LICENSE)。
