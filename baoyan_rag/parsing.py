from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath

from .models import ParsedDocument, Section
from .text import normalize_text


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": W_NS}


_POLICY_SEGMENTS = {"推荐政策", "接收政策", "历年补充"}
_SPECIAL_COLLEGE_SEGMENTS = {"附件", "各院系所"}
_TITLE_KEYWORDS = (
    "推免",
    "推荐",
    "免试",
    "细则",
    "办法",
    "方案",
    "考核",
    "遴选",
    "实施",
    "招生",
    "选拔",
    "计划",
    "目录",
)
_TITLE_ENDINGS = (
    "细则",
    "办法",
    "方案",
    "通知",
    "规定",
    "规则",
    "计划",
    "目录",
    "说明",
    "一览表",
    "名单",
    "公示",
)
_GENERIC_TITLES = {
    "正文",
    "附件",
    "通知",
    "文件",
    "政策文件",
    "附件文件",
    "推荐政策",
    "接收政策",
    "历年补充",
}
_DOC_NUMBER_RE = re.compile(r"〔\s*\d{4}\s*〕\s*\d+\s*号")
_DATE_LINE_RE = re.compile(r"^\s*(?:20\d{2}|19\d{2})[年./-]\d{1,2}")
_PAGE_FOOTER_RE = re.compile(r"^\s*[-—]?\s*\d+\s*[-—]?\s*$")
_HASH_RE = re.compile(r"(?:[_\-]?[0-9a-f]{8,})+$", re.IGNORECASE)
_STRUCTURAL_LINE_RE = re.compile(
    r"^\s*(?:第[一二三四五六七八九十百0-9]+[章节条款]|"
    r"[（(]?[一二三四五六七八九十0-9]+[）)、.．])"
)
_TABLE_HEADER_PREFIXES = (
    "学院名称",
    "学院 专业",
    "专业代码",
    "专业名称",
    "研究方向",
    "序号",
    "姓名",
    "说明",
    "备注",
    "招生 录取",
    "证件号码",
)
_TABLE_FRAGMENT_MARKERS = (
    "学院名称",
    "专业代码",
    "专业名称",
    "专业(或方向)名称",
    "研究方向",
    "招生计划",
    "拟录取学院",
    "录取专业",
    "复试成绩",
    "证件号码",
    "姓名",
    "备注",
)
_PROSE_STARTS = ("经", "根据", "现将", "为贯彻", "为深入", "为进一步", "为规范", "为了")


def infer_source_metadata(source: str) -> tuple[str, str, str]:
    """Infer school, college, and policy type from a corpus-relative path."""
    parts = [part for part in PurePosixPath(source.replace("\\", "/")).parts if part]
    policy_index = next(
        (index for index, part in enumerate(parts) if part in _POLICY_SEGMENTS),
        None,
    )
    if policy_index is None:
        return "", "", ""

    policy_segment = parts[policy_index]
    school_index = next(
        (
            index
            for index in range(policy_index + 1, len(parts) - 1)
            if not re.search(r"(?:19|20)\d{2}届", parts[index])
            and PurePosixPath(parts[index]).suffix.lower()
            not in {".pdf", ".docx", ".md", ".html", ".htm"}
        ),
        None,
    )
    if school_index is None:
        return "", "", ""

    school = parts[school_index]
    college = ""
    for part in parts[school_index + 1 :]:
        if part.endswith((".pdf", ".docx", ".md", ".html", ".htm")):
            break
        if part in {"推荐政策", "接收政策", "历年补充"}:
            continue
        if part in {"校级", "各院系所"}:
            college = part
            break
        if part not in _SPECIAL_COLLEGE_SEGMENTS and college == "":
            college = part
            break
    if not college:
        college = "校级"

    if policy_segment == "历年补充":
        bucket = parts[policy_index + 1] if policy_index + 1 < len(parts) else ""
        policy_type = f"历年补充/{bucket}" if bucket else "历年补充"
    else:
        policy_type = policy_segment
    return school, college, policy_type


def _strip_title_noise(value: str) -> str:
    value = value.strip(" \t#•·-—:：")
    value = re.sub(r"^附件\s*\d*\s*[：:、.\-]?\s*", "", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _dedupe_title(value: str) -> str:
    """Collapse a title that was extracted twice by a PDF text layer."""
    value = _strip_title_noise(value)
    for size in range(len(value) // 2, 3, -1):
        if value[:size] == value[size : size * 2]:
            return value[:size]
    return value


def _looks_like_title(value: str) -> bool:
    value = _strip_title_noise(value)
    if not value or value in _GENERIC_TITLES:
        return False
    if "\n" in value or len(value) > 120 or len(value) < 4:
        return False
    if _DOC_NUMBER_RE.fullmatch(value) or _DATE_LINE_RE.match(value):
        return False
    if _PAGE_FOOTER_RE.fullmatch(value):
        return False
    if _STRUCTURAL_LINE_RE.match(value):
        return False
    if value.endswith(("......... ", "······")) or value.count("....") >= 2:
        return False
    if value.startswith(_TABLE_HEADER_PREFIXES):
        return False
    if re.match(r"^\d{3,}(?:[A-Za-z]\d*)?\s", value):
        return False
    if sum(marker in value for marker in _TABLE_FRAGMENT_MARKERS) >= 2:
        return False
    if value.startswith(_PROSE_STARTS) and not value.endswith(_TITLE_ENDINGS):
        return False
    if value.endswith(("：", ":")):
        return False
    if len(value) > 40 and value.endswith(("。", "！", "？")):
        return False
    if value.startswith(("学院名称", "专业代码", "专业代码、名称", "说明", "备注")):
        return False
    if not value.endswith(_TITLE_ENDINGS):
        return False
    return True


def _title_score(value: str) -> int:
    value = _strip_title_noise(value)
    score = 0
    if "《" in value and "》" in value:
        score += 6
    score += 3 * sum(keyword in value for keyword in _TITLE_KEYWORDS)
    if 8 <= len(value) <= 60:
        score += 2
    if value.endswith(_TITLE_ENDINGS):
        score += 5
    if re.search(r"(?:19|20)\d{2}", value):
        score += 1
    if value.startswith(("关于", "中国", "北京", "上海", "浙江", "江苏", "四川", "山东")):
        score += 1
    if value.endswith(("细则", "办法", "方案", "通知", "规定", "规则")):
        score += 2
    if _DOC_NUMBER_RE.search(value):
        score -= 8
    if _DATE_LINE_RE.match(value):
        score -= 5
    if _STRUCTURAL_LINE_RE.match(value):
        score -= 3
    score -= 3 * sum(marker in value for marker in _TABLE_FRAGMENT_MARKERS)
    return score


def _filename_title(source: str, college: str) -> str:
    stem = PurePosixPath(source.replace("\\", "/")).stem
    stem = re.sub(r"^【[^】]*】", "", stem)
    stem = re.sub(r"^附件\s*", "", stem)
    stem = _HASH_RE.sub("", stem).strip(" _-")
    del college
    if stem and stem.lower() not in {".", "readme", "readme.md"} and not re.fullmatch(
        r"[0-9a-f_-]{12,}", stem, flags=re.IGNORECASE
    ):
        return _strip_title_noise(stem)
    return ""


def _quoted_title(text: str) -> str:
    candidates: list[tuple[int, str]] = []
    head = "\n".join(line for line in text.splitlines()[:8] if line.strip())
    for match in re.finditer(r"《([^》]{4,120})》", head, flags=re.DOTALL):
        value = _strip_title_noise(re.sub(r"\s+", "", match.group(1)))
        if _looks_like_title(value) and value.endswith(_TITLE_ENDINGS):
            candidates.append((_title_score(value), value))
    return max(candidates, key=lambda item: item[0])[1] if candidates else ""


def _joined_line_candidates(lines: list[str]) -> list[tuple[int, int, str]]:
    content_lines = [line for line in lines if line]
    candidates: list[tuple[int, int, str]] = []
    for start in range(min(len(content_lines), 40)):
        for count in range(1, 5):
            if start + count > len(content_lines):
                break
            parts = content_lines[start : start + count]
            if len(parts) > 1 and len(set(parts)) < len(parts):
                continue
            if count > 1 and parts[-2].endswith(("。", "；", ";", "！", "？")):
                break
            value = _strip_title_noise("".join(part.strip() for part in parts))
            if len(value) > 120:
                break
            if _looks_like_title(value):
                score = _title_score(value)
                if count > 1:
                    score += 2
                score += max(0, 14 - start * 2)
                candidates.append((score, start, value))
    return candidates


def _year_from_text(text: str, source: str) -> str:
    for value in (source, text):
        match = re.search(r"(?<!\d)((?:19|20)\d{2})(?:届|年|级)?", value)
        if match:
            return match.group(1)
    return ""


def _content_fallback_title(text: str, source: str, school: str, college: str) -> str:
    year = _year_from_text(text, source)
    prefix = school or college
    year_prefix = f"{year}年" if year else ""
    head = text[:2500]
    compact_head = re.sub(r"\s+", "", head)
    if "跨一级学科申请条件" in head:
        return f"{prefix}{year_prefix}推免跨一级学科申请条件"
    if "招生计划" in compact_head and (
        "推免生招生计划" in compact_head or "专业代码" in compact_head
    ):
        return f"{prefix}{year_prefix}推免生招生计划"
    if "接收推荐免试" in head and "专业目录" in head:
        return f"{prefix}{year_prefix}接收推荐免试研究生专业目录"
    if (
        "录取名单" in source or "拟录取名单" in source or "名单公示" in source
    ) and ("名单" in head or "公示" in head):
        return f"{prefix}{year_prefix}推免生拟录取名单"
    if (
        "推荐优秀应届本科毕业生免试攻读研究生" in compact_head
        and "本办法" in compact_head
    ):
        return f"{prefix}{year_prefix}推荐免试研究生工作办法"
    if "推荐政策" in source:
        return f"{prefix}{year_prefix}推荐免试研究生政策文件"
    if "接收政策" in source:
        return f"{prefix}{year_prefix}接收推荐免试研究生政策文件"
    return f"{prefix}{year_prefix}推免政策文件" if prefix or year_prefix else ""


def extract_document_title(
    sections: list[Section],
    source: str,
    fallback: str | None = None,
    metadata_title: str = "",
    prefer_metadata: bool = False,
) -> str:
    """Pick a policy-like title from body evidence before trusting metadata."""
    metadata_title = _strip_title_noise(metadata_title)
    if prefer_metadata and metadata_title and _looks_like_title(metadata_title):
        return _dedupe_title(metadata_title)[:120]

    first_text = "\n".join(section.text for section in sections[:4])
    compact_body = re.sub(r"\s+", "", first_text[:12000])
    compact_metadata = re.sub(r"\s+", "", metadata_title)
    metadata_corroborated = bool(
        compact_metadata
        and _looks_like_title(metadata_title)
        and (
            compact_metadata in compact_body
            or (
                len(compact_metadata) >= 8
                and compact_metadata[:8] in compact_body
                and compact_metadata[-6:] in compact_body
            )
        )
    )
    if metadata_corroborated:
        return _dedupe_title(metadata_title)[:120]

    quoted_title = _quoted_title(first_text)
    if quoted_title:
        return _dedupe_title(quoted_title)[:120]

    lines: list[str] = []
    for section in sections[:2]:
        if section.heading:
            heading = _strip_title_noise(section.heading)
            if heading and (not lines or lines[-1] != heading):
                lines.append(heading)
        for raw_line in section.text.splitlines()[:40]:
            line = _strip_title_noise(raw_line)
            if line and (not lines or lines[-1] != line):
                lines.append(line)
        if len(lines) >= 60:
            break

    candidates = _joined_line_candidates(lines)
    title = (
        max(candidates, key=lambda item: (item[0], -item[1], -len(item[2])))[2]
        if candidates
        else ""
    )
    title = _dedupe_title(title)
    if title.startswith("《") and title.endswith("》"):
        title = _dedupe_title(title[1:-1].strip())
    if title and _looks_like_title(title):
        return title[:120]

    school, college, _ = infer_source_metadata(source)
    fallback_title = _filename_title(source, college)
    if fallback_title and _looks_like_title(fallback_title):
        return _dedupe_title(fallback_title)[:120]
    content_title = _content_fallback_title(first_text, source, school, college)
    if content_title:
        return content_title[:120]
    if metadata_title and _looks_like_title(metadata_title) and len(first_text) < 500:
        return _dedupe_title(metadata_title)[:120]
    return _dedupe_title(fallback or college or "推免政策文件")[:120]


_PDF_HEADING_RE = re.compile(
    r"^\s*(第[一二三四五六七八九十百0-9]+章\s*[^\n]{0,80})$"
)


def _pdf_page_heading(text: str) -> str:
    for raw_line in text.splitlines()[:12]:
        line = _strip_title_noise(raw_line)
        match = _PDF_HEADING_RE.match(line)
        if match:
            return re.sub(r"\s+", " ", match.group(1)).strip()
    return ""


def select_pdf_parser() -> str:
    try:
        import fitz  # noqa: F401

        return "pymupdf"
    except ImportError:
        pass
    try:
        import pdfplumber  # noqa: F401

        return "pdfplumber"
    except ImportError:
        pass
    try:
        import pypdf  # noqa: F401

        return "pypdf"
    except ImportError:
        return ""


def pdf_metadata_title(path: Path, parser: str) -> str:
    try:
        if parser == "pymupdf":
            import fitz

            with fitz.open(path) as document:
                return str(document.metadata.get("title") or "")
        if parser == "pdfplumber":
            import pdfplumber

            with pdfplumber.open(path) as document:
                return str((document.metadata or {}).get("Title") or "")
        if parser == "pypdf":
            from pypdf import PdfReader

            return str((PdfReader(path).metadata or {}).get("/Title") or "")
    except Exception:
        return ""
    return ""


def docx_metadata_title(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            root = ET.fromstring(archive.read("docProps/core.xml"))
    except (KeyError, ET.ParseError, zipfile.BadZipFile):
        return ""
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] == "title" and node.text:
            return node.text
    return ""


def parse_pdf(path: Path) -> tuple[list[Section], str, int, list[str]]:
    parser = select_pdf_parser()
    if not parser:
        raise RuntimeError("No PDF parser available (tried PyMuPDF, pdfplumber, pypdf)")
    if parser == "pymupdf":
        sections, empty_pages, warnings = _parse_pdf_pymupdf(path)
    elif parser == "pdfplumber":
        sections, empty_pages, warnings = _parse_pdf_pdfplumber(path)
    else:
        sections, empty_pages, warnings = _parse_pdf_pypdf(path)
    return sections, parser, empty_pages, warnings


def _parse_pdf_pymupdf(path: Path) -> tuple[list[Section], int, list[str]]:
    import fitz

    sections: list[Section] = []
    empty_pages = 0
    with fitz.open(path) as document:
        for page_index, page in enumerate(document):
            text = normalize_text(page.get_text("text", sort=True))
            if not text:
                empty_pages += 1
                continue
            sections.append(
                Section(
                    text=text,
                    heading=_pdf_page_heading(text),
                    page_number=page_index + 1,
                    kind="page",
                )
            )
    return sections, empty_pages, []


def _parse_pdf_pdfplumber(path: Path) -> tuple[list[Section], int, list[str]]:
    import pdfplumber

    sections: list[Section] = []
    empty_pages = 0
    with pdfplumber.open(path) as document:
        for page_index, page in enumerate(document.pages):
            text = normalize_text(page.extract_text() or "")
            if not text:
                empty_pages += 1
                continue
            sections.append(
                Section(
                    text=text,
                    heading=_pdf_page_heading(text),
                    page_number=page_index + 1,
                    kind="page",
                )
            )
    return sections, empty_pages, []


def _parse_pdf_pypdf(path: Path) -> tuple[list[Section], int, list[str]]:
    from pypdf import PdfReader

    sections: list[Section] = []
    empty_pages = 0
    reader = PdfReader(path)
    for page_index, page in enumerate(reader.pages):
        text = normalize_text(page.extract_text() or "")
        if not text:
            empty_pages += 1
            continue
        sections.append(
            Section(
                text=text,
                heading=_pdf_page_heading(text),
                page_number=page_index + 1,
                kind="page",
            )
        )
    return sections, empty_pages, []


def _style_heading_levels(archive: zipfile.ZipFile) -> dict[str, int]:
    result: dict[str, int] = {}
    try:
        root = ET.fromstring(archive.read("word/styles.xml"))
    except (KeyError, ET.ParseError):
        return result
    for style in root.findall("w:style", NS):
        style_id = style.get(f"{{{W_NS}}}styleId", "")
        name_node = style.find("w:name", NS)
        name = name_node.get(f"{{{W_NS}}}val", "") if name_node is not None else ""
        level = 0
        outline = style.find("w:pPr/w:outlineLvl", NS)
        if outline is not None:
            try:
                level = int(outline.get(f"{{{W_NS}}}val", "0")) + 1
            except ValueError:
                level = 0
        match = re.search(r"(?:heading|标题)\s*([1-6])", name, flags=re.IGNORECASE)
        if match:
            level = int(match.group(1))
        if level:
            result[style_id] = level
    return result


def _paragraph_style(paragraph: ET.Element) -> str:
    node = paragraph.find("w:pPr/w:pStyle", NS)
    return node.get(f"{{{W_NS}}}val", "") if node is not None else ""


def _paragraph_outline_level(paragraph: ET.Element) -> int:
    node = paragraph.find("w:pPr/w:outlineLvl", NS)
    if node is None:
        return 0
    try:
        return int(node.get(f"{{{W_NS}}}val", "0")) + 1
    except ValueError:
        return 0


def _paragraph_text(paragraph: ET.Element) -> str:
    pieces: list[str] = []
    for node in paragraph.iter():
        tag = node.tag.rsplit("}", 1)[-1]
        if tag == "t" and node.text:
            pieces.append(node.text)
        elif tag == "tab":
            pieces.append("\t")
        elif tag in {"br", "cr"}:
            pieces.append("\n")
    return normalize_text("".join(pieces))


def parse_docx(path: Path) -> tuple[list[Section], str, list[str]]:
    with zipfile.ZipFile(path) as archive:
        try:
            root = ET.fromstring(archive.read("word/document.xml"))
        except KeyError as exc:
            raise ValueError("DOCX package has no word/document.xml") from exc
        styles = _style_heading_levels(archive)

    body = root.find("w:body", NS)
    if body is None:
        raise ValueError("DOCX document.xml has no body")

    sections: list[Section] = []
    current_heading = ""
    current_level = 0
    current_parts: list[str] = []
    warnings: list[str] = []

    def flush() -> None:
        nonlocal current_parts
        text = normalize_text("\n".join(part for part in current_parts if part))
        if text:
            sections.append(
                Section(
                    text=text,
                    heading=current_heading,
                    heading_level=current_level,
                    kind="section",
                )
            )
        current_parts = []

    for child in list(body):
        local_name = child.tag.rsplit("}", 1)[-1]
        if local_name == "p":
            text = _paragraph_text(child)
            if not text:
                continue
            style = _paragraph_style(child)
            level = styles.get(style, 0) or _paragraph_outline_level(child)
            if level:
                flush()
                current_heading = text
                current_level = level
                current_parts.append(text)
            else:
                current_parts.append(text)
        elif local_name == "tbl":
            rows: list[str] = []
            for row in child.findall("w:tr", NS):
                cells: list[str] = []
                for cell in row.findall("w:tc", NS):
                    paragraphs = [_paragraph_text(item) for item in cell.findall("w:p", NS)]
                    cells.append(" ".join(value for value in paragraphs if value))
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                current_parts.append("\n".join(rows))
        elif local_name == "sectPr":
            continue

    flush()
    if not sections:
        warnings.append("DOCX contained no extractable paragraphs or tables")
    return sections, "stdlib-docx", warnings


_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def parse_markdown(path: Path) -> tuple[list[Section], str, list[str]]:
    text = normalize_text(path.read_text(encoding="utf-8-sig", errors="replace"))
    sections: list[Section] = []
    heading = ""
    level = 0
    parts: list[str] = []

    def flush() -> None:
        nonlocal parts
        body = normalize_text("\n".join(parts))
        if body:
            sections.append(
                Section(text=body, heading=heading, heading_level=level, kind="section")
            )
        parts = []

    for line in text.splitlines():
        match = _MD_HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            heading = match.group(2).strip()
            parts.append(line)
        else:
            parts.append(line)
    flush()
    if not sections and text:
        sections.append(Section(text=text, kind="section"))
    return sections, "markdown", []


_HTML_HEADING_RE = re.compile(
    r"^\s*(?:第[一二三四五六七八九十百0-9]+[章节部分篇]|[（(]?[一二三四五六七八九十百]+[）)、.．]|\d+[、.．])"
)
_HTML_SKIP_CLASSES = ("attach", "src", "footer", "header", "navigation", "sidebar")


class _PolicyHTMLParser(HTMLParser):
    """Extract policy prose from archived研招网 HTML pages."""

    def __init__(self, strict: bool = True) -> None:
        super().__init__(convert_charrefs=True)
        self._strict = strict
        self._content_tag: str | None = None
        self._content_depth = 0
        self._in_content = not strict
        self._skip = 0
        self._skip_div = 0
        self._in_title = False
        self._title_parts: list[str] = []
        self._in_doc_title = False
        self._doc_title_parts: list[str] = []
        self._buf: list[str] = []
        self._cell: list[str] | None = None
        self._row: list[str] = []
        self._parts: list[str] = []
        self._heading = ""
        self._level = 0
        self._sections: list[Section] = []

    @staticmethod
    def _classes(attrs: list[tuple[str, str | None]]) -> str:
        for name, value in attrs:
            if name == "class" and value:
                return value
        return ""

    @property
    def metadata_title(self) -> str:
        title = normalize_text("".join(self._title_parts))
        if not title or len(title) > 160:
            title = normalize_text("".join(self._doc_title_parts))
        return title[:160]

    def _flush_section(self) -> None:
        text = normalize_text("\n".join(part for part in self._parts if part))
        if text:
            self._sections.append(
                Section(
                    text=text,
                    heading=self._heading,
                    heading_level=self._level,
                    kind="section",
                )
            )
        self._parts = []
        self._heading = ""
        self._level = 0

    @staticmethod
    def _looks_like_heading(text: str) -> bool:
        return bool(
            len(text) <= 60
            and not text.endswith(("。", "；", ";", "！", "？", "，", ","))
            and _HTML_HEADING_RE.match(text)
        )

    def _emit(self, text: str, level: int = 0) -> None:
        text = normalize_text(text)
        if not text:
            return
        if level or self._looks_like_heading(text):
            self._flush_section()
            self._heading = text
            self._level = level or 1
            self._parts.append(text)
        else:
            self._parts.append(text)

    def _flush_buf(self, level: int = 0) -> None:
        if not self._buf:
            return
        text = "".join(self._buf)
        self._buf = []
        if self._cell is not None:
            self._cell.append(text)
        else:
            self._emit(text, level)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip += 1
            return
        if self._skip:
            return
        if tag == "title":
            self._in_title = True
            return
        classes = self._classes(attrs)
        if not self._in_content:
            if tag == "h1" and "doc-title" in classes:
                self._in_doc_title = True
            is_content = (
                tag == "article" and "content" in classes
            ) or (tag == "div" and "content" in classes.split())
            if is_content:
                self._content_tag = tag
                self._content_depth = 1
                self._in_content = True
            return
        if self._skip_div:
            if tag == "div":
                self._skip_div += 1
            return
        if tag == "div":
            if any(marker in classes for marker in _HTML_SKIP_CLASSES):
                self._skip_div = 1
                return
            if tag == self._content_tag:
                self._content_depth += 1
        if tag in {"h1", "h2", "h3", "h4"}:
            self._flush_buf()
            return
        if tag in {"p", "br", "table", "blockquote", "li", "tr"}:
            self._flush_buf()
            if tag == "tr":
                self._row = []
            return
        if tag in {"td", "th"}:
            self._flush_buf()
            self._cell = []
            return

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip:
            self._skip -= 1
            return
        if self._skip:
            return
        if tag == "title":
            self._in_title = False
            return
        if tag == "h1" and self._in_doc_title:
            self._in_doc_title = False
        if self._skip_div:
            if tag == "div":
                self._skip_div -= 1
            return
        if not self._in_content:
            return
        if tag in {"h1", "h2", "h3", "h4"}:
            self._flush_buf(int(tag[1]))
            return
        if tag == "p":
            self._flush_buf()
            return
        if tag in {"td", "th"}:
            self._flush_buf()
            if self._cell is not None:
                self._row.append(normalize_text("".join(self._cell)))
                self._cell = None
            return
        if tag == "tr":
            self._flush_buf()
            if self._row:
                self._emit(" | ".join(cell.strip() for cell in self._row))
            self._row = []
            return
        if tag == "br":
            self._flush_buf()
            return
        if tag == self._content_tag:
            self._content_depth -= 1
            if self._content_depth <= 0:
                self._flush_buf()
                self._flush_section()
                self._in_content = False

    def handle_data(self, data: str) -> None:
        if self._skip or self._skip_div:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._in_doc_title:
            self._doc_title_parts.append(data)
            return
        if self._in_content:
            self._buf.append(data)

    def sections(self) -> list[Section]:
        self._flush_buf()
        self._flush_section()
        return self._sections


def parse_html(path: Path) -> tuple[list[Section], str, list[str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    parser = _PolicyHTMLParser(strict=True)
    parser.feed(text)
    sections = parser.sections()
    metadata_title = parser.metadata_title
    if not sections:
        parser = _PolicyHTMLParser(strict=False)
        parser.feed(text)
        sections = parser.sections()
        metadata_title = metadata_title or parser.metadata_title
    warnings: list[str] = []
    if not sections:
        warnings.append("HTML page contained no extractable prose")
        raise ValueError("No extractable text")
    return sections, "html", warnings, metadata_title


def parse_file(path: Path, source: str, file_hash: str) -> ParsedDocument:
    extension = path.suffix.lower().lstrip(".")
    warnings: list[str] = []
    empty_pages = 0
    metadata_title = ""
    try:
        if extension == "pdf":
            sections, parser, empty_pages, warnings = parse_pdf(path)
        elif extension == "docx":
            sections, parser, warnings = parse_docx(path)
        elif extension == "md":
            sections, parser, warnings = parse_markdown(path)
        elif extension in {"html", "htm"}:
            sections, parser, warnings, metadata_title = parse_html(path)
        else:
            raise ValueError(f"Unsupported extension: {extension}")
    except Exception as exc:
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc

    if not sections:
        if extension == "pdf":
            warnings.append("No extractable text; likely a scanned PDF")
        raise ValueError("No extractable text")
    school, college, policy_type = infer_source_metadata(source)
    if extension == "pdf":
        metadata_title = pdf_metadata_title(path, parser)
    elif extension == "docx":
        metadata_title = docx_metadata_title(path)
    title = extract_document_title(
        sections,
        source,
        path.stem,
        metadata_title,
        prefer_metadata=extension in {"html", "htm"},
    )
    if extension in {"html", "htm"} and school and school not in title:
        # Archived pages often have a bare title such as "2027年推荐办法".
        # Prefixing the school keeps citations and title-based ranking useful.
        title = f"{school}{title}"[:120]
    if not school:
        # Prefer the university name over a longer "大学+学院" span so that
        # "云岭大学计算机学院..." resolves to 云岭大学, not the college.
        match = re.search(r"[\u3400-\u9fff]{2,20}(?:大学|学校)", title) or re.search(
            r"[\u3400-\u9fff]{2,20}(?:学院|研究院|科学院)", title
        )
        if match:
            school = match.group(0)
    return ParsedDocument(
        source=source,
        title=title,
        extension=extension,
        file_hash=file_hash,
        parser=parser,
        sections=sections,
        empty_pages=empty_pages,
        warnings=warnings,
        school=school,
        college=college,
        policy_type=policy_type,
    )

