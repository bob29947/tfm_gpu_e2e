# SPDX-License-Identifier: Apache-2.0
"""
Ray Data CPU tokenization for the preprocessing benchmark.

``cpu_tokenize_batch`` is a plain (stateless) function so Ray Data runs the
tokenizer stage as **tasks** rather than an actor pool: it runs the vectorized
pandas ``CPUFinancialTokenizerPipeline`` over a batch of raw transactions and
emits, per transaction, the field token IDs plus the grouping/order keys and the
fraud label.

The pipeline's vocabulary is fixed and data-independent, so the fitted pipeline
is cached per worker process (``_get_pipeline``) and reused across batches/tasks
instead of being rebuilt every call.

The downstream sequence-assembly stage (``build_sequences``) is shared with the
GPU pipeline, so it is imported and reused verbatim from ``ray_tokenize`` (it is
numpy-only and never touches cuDF).
"""

from __future__ import annotations

import numpy as np

from . import ray_common as C
from .ray_tokenize import build_sequences  # numpy-only; shared with the GPU path

__all__ = ["cpu_tokenize_batch", "CPUTokenizer", "build_sequences"]


def _fraud_label(proc, n):
    for col in ("is_fraud?", "is_fraud", "fraud"):
        if col in proc.columns:
            s = proc[col].astype(str)
            return ((s == "Yes") | (s == "1")).astype("int64").to_numpy()
    return np.zeros(n, dtype="int64")


def _tokenize(pipeline, pdf, carry_cols):
    """Run the pandas pipeline over one batch and assemble the row-aligned outputs."""
    proc = pipeline.preprocess(pdf)                    # also sorts by user/card/time
    if not pipeline.is_fitted:
        # vocab is data-independent (fixed bins/hash/ranges) -> consistent IDs.
        pipeline.fit(proc)
    token_df = pipeline.transform(proc)
    vocab = pipeline.vocab
    id_cols = [
        token_df[c].map(vocab).fillna(C.UNK_TOKEN_ID).astype("int64").to_numpy()
        for c in token_df.columns
    ]
    token_ids = np.stack(id_cols, axis=1)              # (batch, n_fields)
    user = proc["user"].astype("int64").to_numpy()
    card = proc["card"].astype("int64").to_numpy()
    ts = proc["time_full"].to_numpy().astype("int64") // 10**9   # epoch seconds
    out = {
        "uc_key": user * 100 + card,                   # unique (user, card) group key
        "ts": ts,
        "token_ids": token_ids,
        "label": _fraud_label(proc, len(token_ids)),
    }
    for col in carry_cols:                             # raw features, row-aligned
        lc = col.strip().replace(" ", "_").lower()
        out[col] = proc[lc].to_numpy()
    return out


# Per-worker cache: the fitted pipeline is reused across batches/tasks. Ray runs
# one task at a time per worker process, so a plain module global is safe.
_PIPELINES: dict = {}


def _get_pipeline(merchant_hash_size: int):
    pipeline = _PIPELINES.get(merchant_hash_size)
    if pipeline is None:
        # Imported lazily (mirrors the GPU actor's lazy cudf import) so this module
        # stays importable even where sklearn isn't present.
        from src.cpu_tokenizer import CPUFinancialTokenizerPipeline

        pipeline = CPUFinancialTokenizerPipeline(merchant_hash_size=merchant_hash_size)
        _PIPELINES[merchant_hash_size] = pipeline
    return pipeline


def cpu_tokenize_batch(batch, merchant_hash_size: int = C.MERCHANT_HASH_SIZE, carry_cols=None):
    """Ray Data ``map_batches`` task fn (``batch_format="pandas"``).

    Tokenizes one pandas batch of raw transactions and returns row-aligned numpy
    arrays (``uc_key``, ``ts``, ``token_ids``, ``label`` [+ any ``carry_cols``]).
    """
    return _tokenize(_get_pipeline(merchant_hash_size), batch, list(carry_cols or []))


class CPUTokenizer:
    """Stateful callable wrapper around the pandas pipeline.

    Retained for callers that want an object (e.g. an actor-pool ``map_batches``);
    the benchmark itself uses the stateless ``cpu_tokenize_batch`` task fn.
    """

    def __init__(self, merchant_hash_size: int = C.MERCHANT_HASH_SIZE, carry_cols=None):
        from src.cpu_tokenizer import CPUFinancialTokenizerPipeline

        self.pipeline = CPUFinancialTokenizerPipeline(merchant_hash_size=merchant_hash_size)
        self.carry_cols = list(carry_cols) if carry_cols else []

    def __call__(self, batch):
        return _tokenize(self.pipeline, batch, self.carry_cols)
