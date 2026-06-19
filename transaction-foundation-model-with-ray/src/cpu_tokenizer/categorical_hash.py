# SPDX-License-Identifier: Apache-2.0
"""
Hash-based categorical tokenizer. pandas mirror of
``src/tokenizer/categorical_hash.py``. Maps pre-hashed integer values to a fixed
number of buckets via modulo. The caller pre-hashes the string column (see
``CPUFinancialTokenizerPipeline.preprocess``), exactly like the cuDF version which
pre-hashes with ``cudf.Series.hash_values()``.
"""

from __future__ import annotations

import pandas as pd

from .base import CPUBaseTokenizer


class CPUCategoricalHashTokenizer(CPUBaseTokenizer):
    def __init__(self, vocab_limit: int = 2048, special_token: str = "MERCH"):
        super().__init__()
        self.vocab_limit = vocab_limit
        self.special_token = special_token
        self._vocab_built = False

    def build_vocab(self, column_data=None) -> None:
        self._idx_to_token = {
            i: f"{self.special_token}_{i}" for i in range(self.vocab_limit)
        }
        self._vocab_built = True

    def tokenize(self, column_data: pd.Series) -> pd.Series:
        """*column_data* must already be integer hash values."""
        token_bucket = column_data % self.vocab_limit
        return token_bucket.map(self._idx_to_token)

    def __repr__(self) -> str:
        status = "built" if self._vocab_built else "not built"
        return (
            f"CPUCategoricalHashTokenizer(token={self.special_token}, "
            f"limit={self.vocab_limit}, {status})"
        )
