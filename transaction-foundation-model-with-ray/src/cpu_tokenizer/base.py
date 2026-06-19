# SPDX-License-Identifier: Apache-2.0
"""
Abstract base for CPU tokenizer steps. Pure-Python mirror of
``src/tokenizer/base.py`` (the GPU base only used cudf in type hints; the vocab
bookkeeping is backend-agnostic and reproduced here verbatim so local indices —
and therefore global token IDs — are identical to the GPU pipeline).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class CPUBaseTokenizer(ABC):
    """Abstract base for all CPU tokenizer steps."""

    def __init__(self):
        self._vocab: dict | None = None
        self._idx_to_token: dict | None = None

    @property
    def vocab(self) -> dict:
        """token_string -> local_index (built lazily from idx_to_token)."""
        if self._vocab is None and self._idx_to_token is not None:
            if isinstance(next(iter(self._idx_to_token.values())), dict):
                self._vocab = {
                    outer_key: {v: k for k, v in inner_dict.items()}
                    for outer_key, inner_dict in self._idx_to_token.items()
                }
            else:
                self._vocab = dict(
                    zip(self._idx_to_token.values(), self._idx_to_token.keys())
                )
        return self._vocab if self._vocab is not None else {}

    @vocab.setter
    def vocab(self, value: dict) -> None:
        self._vocab = value

    @property
    def vocab_size(self) -> int:
        if self._idx_to_token is None:
            return 0
        if isinstance(next(iter(self._idx_to_token.values()), None), dict):
            return sum(len(v) for v in self._idx_to_token.values())
        return len(self._idx_to_token)

    @abstractmethod
    def build_vocab(self, column_data=None) -> None:
        """Build the idx_to_token mapping (from config; data-independent here)."""

    @abstractmethod
    def tokenize(self, column_data: pd.Series) -> pd.Series:
        """Map column values to token strings."""
