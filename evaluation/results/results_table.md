| Config | Faithfulness | Answer relevancy | Context precision | Context recall | Recall@5 | MRR | p95 latency (ms) | $/query |
|---|---|---|---|---|---|---|---|---|
| dense | — | — | — | — | 0.933 | 0.828 | 2123.910 | 0.000000 |
| hybrid | — | — | — | — | 1.000 | 0.874 | 2136.880 | 0.000000 |
| hybrid_rerank | — | — | — | — | 1.000 | 0.894 | 6815.280 | 0.000000 |
| hybrid_rerank_250_25 | — | — | — | — | 1.000 | 0.918 | 4574.130 | 0.000000 |
_Recall@5 and MRR are page-level and deterministic. RAGAS metrics are LLM-judged (judge: see each run JSON); abstention traps are excluded from RAGAS and reported separately. `$/query` is a shadow cost at list price -- the free tier bills $0._
