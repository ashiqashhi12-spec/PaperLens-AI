"""Thin CLIs. Logic lives in `app/`; these files parse args, call it, and print a result.

Run as modules from the repo root so `app` is importable without sys.path hacks:
    python -m scripts.ingest
    python -m scripts.ask "why sqrt(d_k)?"
    python -m scripts.run_eval
"""
