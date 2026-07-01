from __future__ import annotations

import contextlib
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from .config import SourceConfig


TEXT_SUFFIXES = {
    ".cfg",
    ".csv",
    ".ini",
    ".json",
    ".log",
    ".md",
    ".py",
    ".text",
    ".toml",
    ".tsv",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}

SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".docx", ".pdf"}


def build_source_context(config: SourceConfig, *, base_dir: Path | None = None) -> str | None:
    if not config.paths:
        return None

    base_dir = base_dir or Path.cwd()
    sections: list[str] = []
    remaining = max(0, config.max_total_chars)

    for raw_path in _expand_source_paths(config.paths, base_dir):
        if remaining <= 0:
            break

        path = raw_path
        title = str(path)

        if not path.exists():
            text = "[arquivo nao encontrado]"
        else:
            text = _read_supported_file(path)

        if len(text) > config.max_chars_per_file:
            text = text[: config.max_chars_per_file] + "\n[conteudo truncado]"
        if len(text) > remaining:
            text = text[:remaining] + "\n[limite total de fontes atingido]"

        remaining -= len(text)
        sections.append(f"### Fonte: {title}\n{text.strip()}")

    if not sections:
        return None

    return (
        "Use as fontes anexadas abaixo como contexto. Quando uma resposta depender "
        "delas, priorize esse conteudo sobre conhecimento geral.\n\n"
        + "\n\n".join(sections)
    )


def source_files(config: SourceConfig, *, base_dir: Path | None = None) -> list[Path]:
    return _expand_source_paths(config.paths, base_dir or Path.cwd())


def read_source_file(path: Path) -> str:
    return _clean_extracted_text(_read_supported_file(path))


def _resolve_path(raw_path: str, base_dir: Path) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _expand_source_paths(raw_paths: list[str], base_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for raw_path in raw_paths:
        path = _resolve_path(raw_path, base_dir)
        if path.is_dir():
            paths.extend(_iter_supported_files(path))
        else:
            paths.append(path)
    return paths


def _iter_supported_files(directory: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in directory.rglob("*")
            if path.is_file()
            and not path.name.startswith(".")
            and path.suffix.lower() in SUPPORTED_SUFFIXES
        ),
        key=lambda path: str(path).lower(),
    )


def _read_supported_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return _read_docx(path)
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix in TEXT_SUFFIXES or suffix == "":
        return _read_text(path)

    with contextlib.suppress(UnicodeDecodeError):
        return _read_text(path)
    return f"[tipo de arquivo nao suportado para extracao de texto: {suffix}]"


def _clean_extracted_text(text: str) -> str:
    text = "".join(
        char
        if char in "\n\t" or ord(char) >= 32 and not 0x7F <= ord(char) <= 0x9F
        else " "
        for char in text
    )
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_text(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        with contextlib.suppress(UnicodeDecodeError):
            return path.read_text(encoding=encoding)
    return path.read_text(errors="replace")


def _read_docx(path: Path) -> str:
    paragraphs: list[str] = []
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

    with zipfile.ZipFile(path) as docx:
        xml_bytes = docx.read("word/document.xml")

    root = ElementTree.fromstring(xml_bytes)
    for paragraph in root.findall(".//w:p", namespace):
        texts = [node.text or "" for node in paragraph.findall(".//w:t", namespace)]
        line = "".join(texts).strip()
        if line:
            paragraphs.append(line)

    return "\n".join(paragraphs)


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return (
            "[PDF detectado, mas pypdf nao esta instalado. "
            "Instale pypdf ou converta este arquivo para .txt/.md para anexar o texto.]"
        )

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n\n".join(page.strip() for page in pages if page.strip())
