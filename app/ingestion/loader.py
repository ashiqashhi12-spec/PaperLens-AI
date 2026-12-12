"""PDF -> normalised pages. First stage of ingestion.

pypdf (pure Python, BSD) is enough for this paper: arXiv:1706.03762 is single-column, so
linear extraction gives clean reading order. Two-column papers would need layout-aware
extraction -- that is the first thing to check when swapping in a new corpus, and the
`page.chars` count printed by the ingester is how you notice it went wrong.

Normalisation happens here, not in the chunker, so the chunker can assume clean prose:
  * ligatures ("ﬁ" -> "fi") -- pypdf keeps them, and "ﬁne-tuning" would otherwise never
    match a query for "fine-tuning"
  * line-break hyphenation ("atten-\\ntion" -> "attention")
  * soft-wrapped lines joined, paragraph breaks preserved
Page numbers are 1-based and carried into every chunk, because a citation must point at a
page a human can open.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2010": "-",
    "\u2011": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u00ad": "",  # soft hyphen
}


@dataclass(frozen=True, slots=True)
class Page:
    doc_id: str
    page: int  # 1-based, as printed in the PDF
    text: str


def normalise(raw: str) -> str:
    text = raw
    for bad, good in _LIGATURES.items():
        text = text.replace(bad, good)
    # "atten-\ntion" -> "attention"; requires a letter on both sides so "state-of-\nthe-art" is safe
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    # join soft-wrapped lines inside a paragraph, keep blank lines as paragraph breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: str | Path, doc_id: str | None = None) -> list[Page]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    document_id = doc_id or path.stem
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError(f"{path.name} is encrypted; decrypt it before ingesting")

    pages: list[Page] = []
    for number, pdf_page in enumerate(reader.pages, start=1):
        text = normalise(pdf_page.extract_text() or "")
        if text:
            pages.append(Page(doc_id=document_id, page=number, text=text))
    if not pages:
        raise ValueError(
            f"{path.name}: no extractable text -- likely a scanned PDF. This pipeline has no "
            "OCR step, so it would index nothing rather than fail loudly later."
        )
    return pages
