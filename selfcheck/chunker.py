"""Загрузка учебного материала и разбиение на фрагменты."""
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Fragment:
    id: str
    topic: str
    text: str


def read_text(path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8")
    if suffix == ".docx":
        from docx import Document  # python-docx
        return "\n".join(p.text for p in Document(str(path)).paragraphs)
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    raise ValueError(f"неподдерживаемый формат файла: {suffix}")


def split_text(text: str, source: str = "doc", max_chars: int = 1800):
    """Делит текст по заголовкам (строки вида '# ...' или '1. ...'), затем по размеру."""
    blocks, topic, buf = [], "Без названия", []
    head = re.compile(r"^(#{1,3}\s+.+|\d+(\.\d+)*\.?\s+[А-ЯA-Z].{2,80})$")
    def flush():
        body = "\n".join(buf).strip()
        if body:
            blocks.append((topic, body))
    for line in text.splitlines():
        if head.match(line.strip()) and len(line.strip()) < 90:
            flush(); buf.clear()
            topic = line.strip().lstrip("#").strip()
        else:
            buf.append(line)
    flush()
    frags = []
    for topic, body in blocks:
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        cur = ""
        for p in paras:
            if cur and len(cur) + len(p) > max_chars:
                frags.append((topic, cur)); cur = p
            else:
                cur = (cur + "\n\n" + p).strip()
        if cur:
            frags.append((topic, cur))
    return [Fragment(f"{source}-{i+1}", t, b) for i, (t, b) in enumerate(frags)]


def load_fragments(path, max_chars: int = 1800):
    path = Path(path)
    return split_text(read_text(path), source=path.stem, max_chars=max_chars)
