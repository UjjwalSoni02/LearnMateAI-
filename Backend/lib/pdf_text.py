"""PDF text extraction + chunking for the AI Tutor (RAG).

Chunks never cross a page boundary, so every chunk carries an exact page reference.
"""

import io
import logging
import re

from pypdf import PdfReader

logger = logging.getLogger(__name__)

CHUNK_TARGET_CHARS = 900  # ~150-220 words: big enough for context, small enough to be precise
CHUNK_MAX_CHARS = 1400
MIN_CHUNK_CHARS = 40

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def extract_pages(data: bytes) -> list[tuple[int, str]]:
    """Return [(page_number starting at 1, cleaned text)] for every page that has text.
    Image-only (scanned) pages yield no text; raises ValueError for unreadable files."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001
                raise ValueError("PDF is password-protected") from exc
        pages: list[tuple[int, str]] = []
        for i, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text() or ""
            except Exception as exc:  # noqa: BLE001 - one bad page must not sink the document
                logger.warning("extract_pages: page %s failed: %s", i, exc)
                continue
            text = _clean(raw)
            if text:
                pages.append((i, text))
        return pages
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not read PDF: {exc}") from exc


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=\w)", "", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def _split_long(sentence: str) -> list[str]:
    """Hard-wrap a run-on 'sentence' (tables, code) at word boundaries."""
    words, parts, cur = sentence.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > CHUNK_MAX_CHARS and cur:
            parts.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_pages(pages: list[tuple[int, str]]) -> list[dict]:
    """Sentence-aware chunking per page with one sentence of overlap between neighbours.
    Returns [{"page", "chunk_index", "text"}] with chunk_index unique per document."""
    chunks: list[dict] = []
    for page_no, text in pages:
        sentences: list[str] = []
        for para in text.split("\n"):
            for s in _SENTENCE_SPLIT.split(para):
                s = s.strip()
                if not s:
                    continue
                sentences.extend(_split_long(s) if len(s) > CHUNK_MAX_CHARS else [s])
        current: list[str] = []
        length = 0
        for s in sentences:
            current.append(s)
            length += len(s) + 1
            if length >= CHUNK_TARGET_CHARS:
                chunks.append({"page": page_no, "text": " ".join(current)})
                current = [current[-1]] if len(current) > 1 else []  # overlap: carry last sentence
                length = sum(len(x) + 1 for x in current)
        tail = " ".join(current).strip()
        if tail and (len(tail) >= MIN_CHUNK_CHARS or not any(c["page"] == page_no for c in chunks)):
            # skip a tiny tail that only repeats the overlap sentence
            if not chunks or chunks[-1]["page"] != page_no or not chunks[-1]["text"].endswith(tail):
                chunks.append({"page": page_no, "text": tail})
    for i, c in enumerate(chunks):
        c["chunk_index"] = i
    return chunks
