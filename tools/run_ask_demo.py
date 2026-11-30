from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baoyan_rag.config import Settings
from baoyan_rag.generation import answer_question, format_answer
from baoyan_rag.retrieval import Retriever


QUESTIONS = [
    "南京农业大学食品科技学院的推免综合成绩公式是什么？",
    "浙江大学公共管理学院科研成果评分中P1、P2、P3、P4的计分系数是多少？",
    "上海理工大学优秀本科直博生激励计划的一次性资助金额是多少？",
    "华东师范大学数学科学学院警告、严重警告、记过、留校察看分别扣多少分？",
    "首都师范大学学前教育学院2027年一般项目和卓越教师培养项目各有多少名额？",
]


def main() -> None:
    settings = Settings.from_env()
    retriever = Retriever.load(settings.index_dir)
    sections: list[str] = []
    for index, question in enumerate(QUESTIONS, start=1):
        result = answer_question(
            question,
            retriever,
            settings,
            top_k=6,
            use_llm=bool(settings.llm_api_key),
        )
        block = f"## 问题 {index}\n\n{format_answer(result)}"
        sections.append(block)
        print(block)
        print()
    report = PROJECT_ROOT / "reports" / "ask-demo.txt"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

