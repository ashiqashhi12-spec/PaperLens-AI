"""Per-query telemetry: latency and cost.

Latency is measured per stage, not just end to end, because "the API is slow" is not
actionable while "rerank is 400 ms" is. The evaluation aggregates these to p50/p95 -- a mean
hides exactly the tail users feel.

Cost is a *shadow* cost: the system runs on free tiers, so the billed number is always $0 and
reporting that would be useless. Instead we measure real token counts and price them at
published list rates (USD per 1M tokens), and label the result as what the same traffic would
cost on a paid plan. Model prices change; the table lives in one place so it can be corrected.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

# USD per 1M tokens: (input, output). List prices, not what we pay (we pay nothing).
PRICING_USD_PER_MTOK: Mapping[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
}
LOCAL_MODEL_COST = 0.0  # Ollama on this laptop: electricity, not invoices


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    prices = PRICING_USD_PER_MTOK.get(model)
    if prices is None:
        return LOCAL_MODEL_COST
    input_price, output_price = prices
    return (prompt_tokens * input_price + completion_tokens * output_price) / 1_000_000


@dataclass
class StageTimer:
    """Records wall-clock milliseconds per named stage."""

    _timings_ms: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self._timings_ms[name] = (time.perf_counter() - started) * 1000.0

    def add(self, name: str, milliseconds: float) -> None:
        self._timings_ms[name] = self._timings_ms.get(name, 0.0) + milliseconds

    @property
    def timings_ms(self) -> dict[str, float]:
        return {name: round(value, 2) for name, value in self._timings_ms.items()}

    @property
    def total_ms(self) -> float:
        return round(sum(self._timings_ms.values()), 2)
