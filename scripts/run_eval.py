"""Run the evaluation sweep and regenerate the results table.

    python -m scripts.run_eval                      # all four configs, retrieval + RAGAS
    python -m scripts.run_eval --no-ragas           # retrieval metrics only (no quota, no key)
    python -m scripts.run_eval --configs dense hybrid --limit 10

Every config is answered through the *same* `RagPipeline.answer` the API uses, so the numbers
describe the deployed system. Answers are stored per question in the run JSON, which makes the
table reproducible and lets a failed RAGAS call be retried without regenerating anything.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from app.config import get_settings
from app.core.errors import RagError
from app.dependencies import build_services
from evaluation import configs as experiment
from evaluation import ragas_runner
from evaluation.retrieval_metrics import aggregate

TESTSET = Path("evaluation/testset.jsonl")
RESULTS = Path("evaluation/results")


def load_testset(limit: int | None = None) -> list[dict]:
    rows = [
        json.loads(line)
        for line in TESTSET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows[:limit] if limit else rows


def run_config(name: str, rows: list[dict], with_ragas: bool) -> dict:
    settings = get_settings()
    config = experiment.get(name)
    print(f"\n== {name} ==  {config.describe()}")

    services = build_services(settings=settings, config=config, with_llm=with_ragas)
    records: list[dict] = []

    for index, row in enumerate(rows, start=1):
        started = time.perf_counter()
        if with_ragas:
            result = services.pipeline.answer(row["question"])
            latency_ms = (time.perf_counter() - started) * 1000.0
            record = {
                "id": row["id"],
                "question": row["question"],
                "reference": row["reference"],
                "answer": result.answer,
                "answerable": result.answerable,
                "contexts": [chunk.text for chunk in result.contexts],
                "retrieved_pages": [chunk.page for chunk in result.contexts],
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "cost_usd": result.cost_usd,
                "timings_ms": result.timings_ms,
            }
        else:
            hits, timings = services.pipeline.retrieve(row["question"])
            latency_ms = (time.perf_counter() - started) * 1000.0
            record = {
                "id": row["id"],
                "question": row["question"],
                "reference": row["reference"],
                "answer": "",
                "answerable": None,
                "contexts": [chunk.text for chunk in hits],
                "retrieved_pages": [chunk.page for chunk in hits],
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
                "timings_ms": timings,
            }
        record["source_pages"] = row["source_pages"]
        record["type"] = row["type"]
        record["latency_ms"] = round(latency_ms, 2)
        records.append(record)

        flag = "ok " if record["answerable"] in (True, None) else "ABS"
        print(f"  [{index:2d}/{len(rows)}] {flag} {row['id']} {latency_ms:7.0f} ms  {row['question'][:58]}")

    retrieval = aggregate(records)
    latencies = [record["latency_ms"] for record in records]
    summary = {
        "config": name,
        "mode": config.mode,
        "chunk_size_tokens": config.chunk_size_tokens,
        "chunk_overlap_tokens": config.chunk_overlap_tokens,
        "collection": services.collection,
        "judge_model": None,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "retrieval": retrieval,
        "latency_ms": {
            "p50": round(statistics.median(latencies), 2),
            "p95": round(float(sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)]), 2),
            "mean": round(statistics.mean(latencies), 2),
        },
        "cost_usd_per_query": round(
            statistics.mean(record["cost_usd"] for record in records), 8
        ),
        "ragas": {},
        "records": records,
    }

    if with_ragas:
        samples = [
            ragas_runner.Sample(
                question=record["question"],
                answer=record["answer"],
                contexts=record["contexts"],
                reference=record["reference"],
            )
            for record in records
            if record["type"] != "unanswerable"  # abstention is measured separately
        ]
        try:
            summary["ragas"] = ragas_runner.score(samples, settings)
            summary["judge_model"] = settings.judge_model
        except RagError as exc:
            print(f"  [warn] RAGAS skipped: {exc}")
            summary["ragas_error"] = exc.message

    return summary


def write_table(summaries: list[dict], path: Path) -> None:
    header = (
        "| Config | Faithfulness | Answer relevancy | Context precision | Context recall "
        "| Recall@5 | MRR | p95 latency (ms) | $/query |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )

    def fmt(value) -> str:
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value)

    lines = []
    for summary in summaries:
        ragas = summary.get("ragas") or {}
        lines.append(
            "| {config} | {f} | {ar} | {cp} | {cr} | {r5} | {mrr} | {p95} | {cost} |".format(
                config=summary["config"],
                f=fmt(ragas.get("faithfulness")),
                ar=fmt(ragas.get("answer_relevancy")),
                cp=fmt(ragas.get("context_precision")),
                cr=fmt(ragas.get("context_recall")),
                r5=fmt(summary["retrieval"].get("recall_at_5")),
                mrr=fmt(summary["retrieval"].get("mrr")),
                p95=fmt(summary["latency_ms"].get("p95")),
                cost=f"{summary['cost_usd_per_query']:.6f}",
            )
        )

    footer = (
        "\n_Recall@5 and MRR are page-level and deterministic. RAGAS metrics are LLM-judged "
        "(judge: see each run JSON); abstention traps are excluded from RAGAS and reported "
        "separately. `$/query` is a shadow cost at list price -- the free tier bills $0._\n"
    )
    path.write_text(header + "\n".join(lines) + footer, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers")
    parser.add_argument("--configs", nargs="+", default=list(experiment.ORDER))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-ragas", action="store_true", help="retrieval metrics only")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    if not TESTSET.exists():
        print(f"[FAIL] {TESTSET} not found -- run: python -m scripts.build_testset")
        return 1
    rows = load_testset(args.limit)
    RESULTS.mkdir(parents=True, exist_ok=True)

    summaries = []
    for name in args.configs:
        try:
            summary = run_config(name, rows, with_ragas=not args.no_ragas)
        except RagError as exc:
            print(f"[FAIL] {name}: {exc}  {exc.hint or ''}")
            return 1
        except Exception as exc:
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            return 1

        suffix = f"_{args.tag}" if args.tag else ""
        out = RESULTS / f"run_{name}{suffix}.json"
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summaries.append(summary)
        print(f"  wrote {out}")

    table_path = RESULTS / "results_table.md"
    write_table(summaries, table_path)
    print(f"\nwrote {table_path}")

    print("\n" + table_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
