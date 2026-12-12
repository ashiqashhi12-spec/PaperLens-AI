"""Embeddings with a small open model, on CPU.

BAAI/bge-small-en-v1.5: 33M parameters, 384 dimensions, ~130 MB, milliseconds per short text
on a Ryzen 5. Chosen over a larger model because the corpus is one 15-page paper -- the
bottleneck in this project is retrieval *strategy*, not embedding capacity, and a small model
keeps the 4-configuration evaluation loop fast enough to actually iterate.

Two details that quietly cost recall when wrong:
  * normalise_embeddings=True, so cosine similarity is a plain dot product and Qdrant's
    Cosine distance behaves as documented.
  * bge v1.5 expects an instruction prefix on the *query* only. Putting it on passages too
    (or on neither) is the classic bge mistake: it still returns results, just worse ones.
"""

from __future__ import annotations

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app.config import configure_hf_cache

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Half the logical cores: leaves headroom for uvicorn and the Qdrant container while a
# request is in flight, and stops torch from thrashing an 8-thread laptop.
TORCH_THREADS = 4


class Embedder:
    def __init__(
        self,
        model_name: str,
        hf_home: str = ".cache/hf",
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        cache = configure_hf_cache(hf_home)
        self.hf_home = cache
        torch.set_num_threads(TORCH_THREADS)

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device, cache_folder=str(cache))
        self.model.max_seq_length = 512

    @property
    def dim(self) -> int:
        # sentence-transformers 6.x renamed this; keep working on both
        getter = getattr(self.model, "get_embedding_dimension", None) or (
            self.model.get_sentence_embedding_dimension
        )
        return int(getter())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.asarray(
            self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(
            [QUERY_INSTRUCTION + text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vector, dtype=np.float32).tolist()
