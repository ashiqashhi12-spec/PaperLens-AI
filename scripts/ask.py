"""Debug CLI: ask one question and show every retrieval stage.

    python -m scripts.ask "Why divide by sqrt(d_k)?" --config hybrid_rerank
    python -m scripts.ask "..." --config dense --show all

The point is diagnosis: when an answer is wrong you need to see whether the right chunk was
retrieved at all (recall problem) or was retrieved and then ranked away (rerank problem), with
the scores that made that happen.
"""

from __future__ import annotations

import argparse
import sys

from app.config import get_settings
from app.core.errors import RagError
from app.dependencies import build_services
from evaluation import configs as experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask one question")
    parser.add_argument("question")
    parser.add_argument("--config", default="hybrid_rerank", choices=experiment.ORDER)
    parser.add_argument("--show", action="store_true", help="print every retrieved passage")
    args = parser.parse_args(argv)

    settings = get_settings()
    try:
        services = build_services(settings=settings, config=experiment.get(args.config))
    except RagError as exc:
        print(f"[FAIL] {exc}  {exc.hint or ''}")
        return 1

    result = services.pipeline.answer(args.question)

    print(f"\nconfig   {result.config}  (collection {services.collection})")
    print(f"model    {result.model}")
    print(f"timings  {result.timings_ms}   total {sum(result.timings_ms.values()):.0f} ms")
    print(f"usage    {result.prompt_tokens} prompt + {result.completion_tokens} completion tok"
          f"  shadow ${result.cost_usd:.6f}")
    print(f"\nanswerable: {result.answerable}")
    print(f"\n{result.answer}\n")

    for marker, chunk in enumerate(result.contexts, start=1):
        used = "*" if marker in result.markers else " "
        print(f" [{marker}]{used} p{chunk.page:<2} {chunk.source:<6} score={chunk.score:8.4f}  {chunk.chunk_id}")
        if args.show:
            print(f"      {' '.join(chunk.text.split())[:300]}")
    print("\n(* = cited in the answer)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
