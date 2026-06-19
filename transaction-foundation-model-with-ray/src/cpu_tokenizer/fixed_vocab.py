# SPDX-License-Identifier: Apache-2.0
"""
Fixed-vocabulary tokenizer for bounded integer fields. pandas mirror of
``src/tokenizer/fixed_vocab.py``. Token = ``{prefix}_{value:0{pad_width}d}``.

Used for: AMT (0-6), HOUR (0-23), DOW (0-6), MONTH (1-12), CARD (0-9),
ZIP3 (0-999), CUST (0-2999).
"""

from __future__ import annotations

import pandas as pd

from .base import CPUBaseTokenizer


class CPUFixedVocabTokenizer(CPUBaseTokenizer):
    def __init__(self, prefix: str, min_val: int = 0, max_val: int = 23, pad_width: int = 0):
        super().__init__()
        self.prefix = prefix
        self.min_val = min_val
        self.max_val = max_val
        self.pad_width = pad_width
        self._vocab_built = False

    def build_vocab(self, column_data=None) -> None:
        self._idx_to_token = {
            i: f"{self.prefix}_{i:0{self.pad_width}d}"
            for i in range(self.min_val, self.max_val + 1)
        }
        self._vocab_built = True

    def tokenize(self, column_data: pd.Series) -> pd.Series:
        """*column_data* is an integer Series; clip into range then map to tokens."""
        int_vals = column_data.astype("int32").clip(self.min_val, self.max_val)
        return int_vals.map(self._idx_to_token)

    def __repr__(self) -> str:
        status = "built" if self._vocab_built else "not built"
        return (
            f"CPUFixedVocabTokenizer(prefix={self.prefix}, "
            f"range=[{self.min_val},{self.max_val}], {status})"
        )
