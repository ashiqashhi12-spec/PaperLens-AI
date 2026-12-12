"""Fetch the source paper into data/raw/.

Pinned to arXiv v7 so the corpus -- and therefore every chunk and every evaluation number --
is reproducible. A new revision of the paper can change the text, which would quietly change
the chunk boundaries and make two eval runs incomparable.
"""

from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

from pypdf import PdfReader

ARXIV_URL = "https://arxiv.org/pdf/1706.03762v7"
DEST = Path("data/raw/attention_is_all_you_need.pdf")


def main() -> int:
    if DEST.exists() and DEST.stat().st_size > 100_000:
        pages = len(PdfReader(str(DEST)).pages)
        print(f"[skip] {DEST} already present ({DEST.stat().st_size / 1e6:.1f} MB, {pages} pages)")
        return 0

    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"[..]   downloading {ARXIV_URL}")
    request = urllib.request.Request(
        ARXIV_URL, headers={"User-Agent": "attention-rag/0.1 (portfolio project)"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
    except Exception as exc:
        print(f"[FAIL] download failed: {type(exc).__name__}: {exc}")
        return 1

    if not data.startswith(b"%PDF"):
        print(f"[FAIL] response is not a PDF (first bytes: {data[:16]!r})")
        return 1

    DEST.write_bytes(data)
    pages = len(PdfReader(io.BytesIO(data)).pages)
    print(f"[ok]   {DEST}  {len(data) / 1e6:.1f} MB  {pages} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
