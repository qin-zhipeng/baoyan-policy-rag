# 保研政策 RAG

一个面向院系推免细则、可本地运行、带可读来源引用和可复现评测的 RAG 项目。

## 目录

- [项目简介](#项目简介)
- [架构](#架构)
- [快速开始](#快速开始)
- [本地版](#本地版)
- [在线版](#在线版)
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

模型配置写在服务端 `.env`（已 gitignore），浏览器不再接收或保存 API Key；`/api/meta` 只返回 `llm_ready` 布尔值。默认使用智谱 `glm-4-flash`（OpenAI 兼容端点 `https://open.bigmodel.cn/api/paas/v4`），环境变量里若同时存在 DeepSeek Key，程序会用各自匹配的 key/地址/模型，不会串用。没有配置 Key 或模型调用失败时自动返回“原文片段模式”的抽取式答案。索引和语料只在本机读取；开启大模型时，问题与命中片段会直接发送到所选模型厂商，不经过第三方中转。

接口为 `GET /api/meta`、`POST /api/ask` 和 `GET /api/doc?source=...`（查看原文，严格校验路径在语料目录内）。请求体上限为 1MB。服务默认只绑定 `127.0.0.1`，云端通过 `BAOYAN_HOST=0.0.0.0` 覆盖。

## 在线版

**在线问答：** https://baoyan-d8gol3gogc3e5a65d.service.tcloudbase.com/policy/

同一套索引与检索逻辑部署在腾讯云开发 CloudBase 的 HTTP 云函数 `baoyan-policy` 上，网关路径 `/policy`，与现有 `/`（agent-me）、`/tcm`（tcm-quiz）共存、互不影响。前端与 API 同源，浏览器无需配置任何密钥。

实现要点：

- 云函数是 Python 3.9 事件函数（`handler=index.main`），由 `deploy/index.py` 把 HTTP event 适配到本机的 `answer_question`；不重写检索逻辑，在线与本机答案一致。
- 运行时只上传 `chunks.jsonl.gz`（14 MB）与 `bm25.json.gz`（11 MB）；ingest 产生的 documents / parent_chunks 不上传。索引约 54,509 块，常驻约 600 MB，函数内存配 2 GB、超时 120 秒。
- 云函数不会执行 pip 安装，依赖随代码打包：`jieba` 放在 `deploy/vendor/`（纯 Python，剔除平台扩展）；HTTP 调用改用标准库 `urllib`，不需要 requests。
- 密钥只放在服务端的 `deploy/runtime.env` / 函数环境变量里，`.env`、`runtime.env`、`cloudbaserc.json`、`vendor/`、`index/` 均已 gitignore。

重新部署（在 PowerShell 中，避免 Git Bash 转义 `/policy`）：

```powershell
$envId = "baoyan-d8gol3gogc3e5a65d"
.\.venv\Scripts\python.exe ingest.py --data "D:\2027届最新保研政策（claude）" --force
# 同步运行时模块、压缩索引、vendor 依赖到 deploy/ 后：
cloudbase --config-file deploy\cloudbaserc.json -e $envId fn deploy baoyan-policy --dir deploy --path /policy --force
```

已知限制：空闲后首次访问有约 20 秒冷启动（加载索引）；「查看原文」只在本地版可用（云端语料不上传）；云函数为体验版环境，资源到期时间以控制台为准。

## 配置

复制 `.env.example` 后按需配置：

- `ZHIPU_API_KEY`、`ZHIPU_BASE_URL`、`ZHIPU_MODEL`：默认方案，智谱 GLM-4-Flash（免费）与 `https://open.bigmodel.cn/api/paas/v4`。
- `RAG_LLM_BASE_URL`、`RAG_LLM_MODEL`、`RAG_LLM_API_KEY`：自定义 OpenAI 兼容接口；设置后优先于智谱配置。
- `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL`：DeepSeek 方案；未配置 RAG_LLM_* 与 ZHIPU_* 时生效。
- `RAG_EMBEDDINGS_ENABLED`：默认 `false`。需要向量混合检索时再开启。
- `RAG_EMBEDDING_BASE_URL`、`RAG_EMBEDDING_MODEL`、`RAG_EMBEDDING_API_KEY`：OpenAI 兼容 embedding 接口。
- `BAOYAN_CORPUS_DIR`：本地语料目录；未设置且未传 `--data` 时默认使用被忽略的 `data/corpus/`。

没有 LLM Key 时，`ask.py` 自动使用抽取式答案；没有 embedding 配置时，只使用 BM25 和启发式分数。

## 真实语料实测

2026-11-30 在 2027 届真实政策语料上全量重建（HTML 归档页已纳入解析）：

```powershell
.\.venv\Scripts\python.exe ingest.py --data "D:\2027届最新保研政策（claude）" --force
```

| 项目 | 实测结果 |
|---|---:|
| 发现文件 | 11,432 |
| 入库文件 | 11,423（HTML 11,312、PDF 96、DOCX 13、MD 2） |
| 扫描件/无文本 | 3 |
| 损坏或解析失败 | 6 |
| 父块 | 95,791 |
| 子块 | 54,509 |
| 提取字符数 | 28,017,249 |
| 少于 400 字的子块 | 6,672（12.2%，主要是「参照××办法执行」的短页） |
| 超过 700 字的子块 | 0 |
| 源文件体积 | 488,271,421 bytes |
| 强制全量耗时 | 197.8 秒 |
| 索引体积 | 约 313 MB（chunks 105 MB、父块 107 MB、文档 87 MB、BM25 11 MB） |
| 索引加载 / 单次检索 | 约 10 秒 / 0.2–0.8 秒 |

HTML 归档页由标准库 `html.parser` 解析：只取 `<article class="content">` / `<div class="content">` 正文，过滤页眉、页脚、附件列表、样式与脚本；`<p><strong>` 章节标题、`<h1>–<h4>` 与表格分别转成章节和行文本。标题优先取 `<title>`，并以学校名前缀补全「2027年推荐办法」这类过短标题；学校、学院、政策类型仍从目录推断。

**年份口径**：HTML 文件名末尾是发布日期（如 `_2026-09-14`），不是政策届别；索引以标题中的届别（2027）作为 `year_terms`，且不对 HTML 做「以文件名年份修正标题」的逻辑，避免把「2027届」误改成 2026。PDF/DOCX 仍保留原有年份一致性校验与冲突记录。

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

忠实度由 LLM 裁判。`glm-4-flash` 通过 OpenAI 兼容接口完成了生成、重排和裁判路径的验证。环境中的 `DEEPSEEK_API_KEY` 实测返回 HTTP 401，`deepseek-chat` 未验证；因此这些指标不能表述为 DeepSeek 实测。模型调用失败时程序会降级为抽取式回答，历史降级输出保存在 `reports/deepseek-key-test.txt`。

**全量语料复测（11,423 文件 / 54,509 块，2026-11-30）**，逐题证据见 `reports/eval-test-full.md`：

| 指标 | 全量语料 | 早期 120 文件基线 |
|---|---:|---:|
| 全源 Recall@5 | 0.8824 | 1.0000 |
| 全源 MRR | 0.3745 | 0.5588 |
| 答案要点覆盖率 | 0.7206 | 0.9559 |
| 答案要点全命中率 | 0.5294 | 0.8824 |
| 引用准确率 | 0.8000 | 1.0000 |
| 拒答准确率 | 0.9500 | 1.0000 |
| 忠实度 | 0.9500 | 0.9500 |

语料规模扩大约 95 倍后，召回仍接近 0.88，但排序（MRR）与要点覆盖明显下降：同类文件与「参照执行」短页大量并存，跨年份、跨文档的精确来源更难排到前列。这是如实记录的现状，不用早期小样本的高分代替。

## 测试

`examples/` 中有 3 份合成政策文件，覆盖 Markdown、DOCX 和 PDF。测试不访问真实语料或网络，验证：

1. 三种格式的解析、切片和索引。
2. BM25 与院校/标题启发式召回。
3. 无模型抽取式回答及引用，包括 `--min-score` 过滤后的拒答。

`python tools/verify.py`（或已安装 Make 时的 `make verify`）会先跑完整 pytest，再使用临时目录在合成语料上执行 ingest 和 ask，因此不会污染真实索引，也不依赖网络。

## 已知限制

- 扫描 PDF 没有 OCR，当前明确列为未解析，不会静默跳过。
- 6 个损坏附件无法恢复；解析器会展示完整错误清单。
- 全量语料中有 6,672/54,509 个短于 400 字的子块（12.2%），主要来自「参照××办法执行」的短页；这类页面保留了原文表述，不会强行拼接成假条款。
- 同一政策的多个院系页面可能内容高度重复；检索端按每份文件最多 2 个块做多样性截断，避免单个文件占满上下文。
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
