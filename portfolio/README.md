# 保研作品集 · 使用说明

## 当前状态

| 文件 | 状态 | 说明 |
| --- | --- | --- |
| `作品集01-保研政策智能问答.html` | **已做实** | 指标全部来自本机真实语料实测 |
| `作品集02-文书智能质检Multi-Agent.html` | 暂缓 | 缺真实文书样本，先不做 |

选项目一的原因：你 D 盘有 2027 届真实政策语料（120 份文件、270 万字），而作品集二需要的文书样本没有——没有真数据，写出来的东西经不起追问。

---

## 一、项目在哪

代码仓库：`D:\codex\baoyan-policy-rag`（自包含的 git 仓库，可整体移动）

```
baoyan_rag/      核心模块（解析、切片、BM25 检索、生成、评测）
data/            golden_dev.jsonl (26 题) / golden_test.jsonl (20 题)
examples/        3 份合成测试文件，供别人 clone 后自证
reports/         所有实测输出（ingest / ask / eval / pytest）
tests/           冒烟测试
ingest.py ask.py eval.py
Makefile  README.md  LICENSE  .env.example
```

真实语料和索引**不在仓库里**（版权 + 体积），通过 `BAOYAN_CORPUS_DIR` 或 `--data` 指定。

---

## 二、跑一遍验证（你自己跑，别只信我）

```powershell
cd D:\codex\baoyan-policy-rag
.\.venv\Scripts\Activate.ps1

python tools\verify.py                 # pytest + 合成样例端到端，约 1 分钟
python -m pytest -q                    # 应看到 10 passed

# 用你自己的政策语料全量重建（约 1 分钟）
python ingest.py --data "D:\2027届最新保研政策（claude）"

# 提一个问题
python ask.py "华东师范大学数学科学学院警告、严重警告各扣多少分？"

# 跑评测（dev + test）
python eval.py
```

跑完对照 `reports/` 里的数字。如果对不上，以你跑出来的为准，告诉我，我改作品集。

---

## 三、推到 GitHub（公开仓库）

```powershell
cd D:\codex\baoyan-policy-rag

# 1. 先在网页上建一个空的公开仓库 baoyan-policy-rag（不要勾 README/.gitignore）
# 2. 关联远端（换成你的用户名）
git remote add origin https://github.com/<你的用户名>/baoyan-policy-rag.git
git branch -M main

# 3. 如果推不上去，先走本机代理
git config http.proxy http://127.0.0.1:7890
git push -u origin main
```

推之前确认三件事：
- `git status` 干净，只有 1 个 commit
- `git log --stat` 里没有 `data/*.pdf`、`data/*.docx`、`index/`
- 仓库大小在 200 KB 量级

推完把仓库地址填进作品集封面和 P2 交付物那一行（现在是 `github.com/〔用户名〕/baoyan-policy-rag`）。

---

## 四、作品集 01 还剩哪些要你填

只有**封面和个人信息**：

- 姓名、本科院校 / 专业、申请方向、联系方式
- 项目仓库地址（推完 GitHub 后）
- P2 的「角色说明」一行：你实际负责哪几层，别默认写「独立完成」

数据部分已经全部换成实测值，不用再填。如果你想换口径（比如按你申请的导师方向重写问题定义），告诉我。

---

## 五、指标怎么讲（面试/答辩时）

现在这套数字里，最容易被追问的是这两个：

**Recall@5 = 1.00** —— 别吹。正确说法：test 集只有 20 题，而且 BM25 对「院系名 + 指标名」这类专有词很敏感，所以召回容易满分，这不代表系统很强。

**MRR = 0.56** —— 这才是你的价值点。被问到时答：召回已经不是瓶颈，排序才是；正确来源常排第 3–5 位，下一步要么接 embedding 向量检索，要么做 cross-encoder 重排。

主动说短板，比被抓出来强。

---

## 六、还没做但值得做的

1. 接 DeepSeek 的真实对比（你环境里那个 key 返回 401，换一个有效的，我可以让它补一轮「抽取式 vs 大模型生成」的 faithfulness 对照）
2. OCR：3 份扫描件进不了库
3. test 集扩到 100 题，指标才稳
4. 英文版作品集（投港澳/直博用）
