"""Test suite. Implemented alongside each step; no network, no Qdrant, no model downloads.

test_chunker.py   token counts respect the budget, overlap is honoured, no chunk crosses a
                  page, chunk_ids are deterministic across runs
test_retrieval.py RRF fusion respects the k constant, a document ranked by both retrievers
                  outranks one ranked high by only one, tie-breaking is stable
test_api.py       /health shape, /ask happy path with fakes injected, 422 on empty question,
                  documented status codes for IndexNotReady / LLMQuotaError
"""
