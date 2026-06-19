# SPDX-License-Identifier: Apache-2.0
"""
Ray Data tokenization on CPU — the pandas twin of ``src/ray_tokenize.py``.

``CPUTokenizer`` is a faithful, line-for-line CPU port of ``GPUTokenizer``: it runs
the pandas ``CPUFinancialTokenizerPipeline`` over a batch of raw transactions and
emits, per transaction, the (data-independent) field token IDs plus grouping/order
keys and the fraud label — exactly the same outputs as the GPU actor, just computed
with pandas instead of cuDF.

The downstream sequence-assembly stage (``build_sequences``) is identical CPU work
in both pipelines, so it is imported and reused verbatim from ``ray_tokenize`` (it
is numpy-only and never touches cuDF).
"""

from __future__ import annotations

import numpy as np

from . import ray_common as C
from .ray_tokenize import build_sequences  # reused verbatim (numpy-only, CPU-safe)

__all__ = ["CPUTokenizer", "build_sequences"]


class CPUTokenizer:
    """Stateful Ray Data actor: pandas financial tokenizer over a batch of raw
    transactions. Mirrors ``GPUTokenizer`` but with ``batch_format="pandas"``.
    """

    def __init__(self, merchant_hash_size: int = C.MERCHANT_HASH_SIZE, carry_cols=None):
        # Imported lazily inside the actor (mirrors GPUTokenizer's lazy cudf import),
        # so this module stays importable even where sklearn isn't present.
        from src.cpu_tokenizer import CPUFinancialTokenizerPipeline

        self.pipeline = CPUFinancialTokenizerPipeline(merchant_hash_size=merchant_hash_size)
        self._fitted = False
        self.carry_cols = list(carry_cols) if carry_cols else []

    @staticmethod
    def _fraud_label(proc, n):
        for col in ("is_fraud?", "is_fraud", "fraud"):
            if col in proc.columns:
                s = proc[col].astype(str)
                return ((s == "Yes") | (s == "1")).astype("int64").to_numpy()
        return np.zeros(n, dtype="int64")

    def __call__(self, batch):
        # Ray Data hands us a pandas.DataFrame via `batch_format="pandas"`.
        pdf = batch
        proc = self.pipeline.preprocess(pdf)          # also sorts by user/card/time
        if not self._fitted:
            # vocab is data-independent (fixed bins/hash/ranges) -> consistent IDs.
            self.pipeline.fit(proc)
            self._fitted = True
        token_df = self.pipeline.transform(proc)
        vocab = self.pipeline.vocab
        cols = list(token_df.columns)
        id_cols = [
            token_df[c].map(vocab).fillna(C.UNK_TOKEN_ID).astype("int64").to_numpy()
            for c in cols
        ]
        token_ids = np.stack(id_cols, axis=1)          # (batch, n_fields)
        user = proc["user"].astype("int64").to_numpy()
        card = proc["card"].astype("int64").to_numpy()
        ts = proc["time_full"].to_numpy().astype("int64") // 10**9   # epoch seconds
        out = {
            "uc_key": user * 100 + card,               # unique (user, card) group key
            "ts": ts,
            "token_ids": token_ids,
            "label": self._fraud_label(proc, len(token_ids)),
        }
        for col in self.carry_cols:                    # raw features, row-aligned
            lc = col.strip().replace(" ", "_").lower()
            out[col] = proc[lc].to_numpy()
        return out
