# SPDX-License-Identifier: Apache-2.0
"""
Mapping-based categorical tokenizer. pandas mirror of ``src/tokenizer/mapping.py``.

Modes (identical to the GPU version):
  * range       -> integer ranges map to labels   (industry CAT from MCC)
  * direct      -> explicit value->label dict      (CHIP)
  * passthrough -> value is its own label          (MCC code, STATE)

``build_vocab`` is reproduced verbatim so local indices match the GPU pipeline.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .base import CPUBaseTokenizer


class CPUMappingTokenizer(CPUBaseTokenizer):
    def __init__(
        self,
        prefix: str,
        mapping: Optional[Dict] = None,
        values: Optional[List] = None,
        ranges: Optional[List[Tuple[int, int, str]]] = None,
        default: str = "UNK",
    ):
        super().__init__()
        self.prefix = prefix
        self.default = default
        self._vocab_built = False

        if ranges is not None:
            self._mode = "range"
            self._range_lookup = ranges
            self._direct_map = None
        elif mapping is not None:
            self._mode = "direct"
            self._direct_map = mapping
            self._range_lookup = None
        elif values is not None:
            self._mode = "passthrough"
            self._direct_map = {v: str(v) for v in values}
            self._range_lookup = None
        else:
            self._mode = "passthrough"
            self._direct_map = {}
            self._range_lookup = None

    def build_vocab(self, column_data=None) -> None:
        if self._mode == "range":
            labels = sorted({lbl for _, _, lbl in self._range_lookup})
            labels.append(self.default)
            self._idx_to_token = {i: f"{self.prefix}_{lbl}" for i, lbl in enumerate(labels)}
        elif self._direct_map:
            labels = sorted(set(self._direct_map.values()))
            labels.append(self.default)
            labels = list(dict.fromkeys(labels))  # dedupe preserving order
            self._idx_to_token = {i: f"{self.prefix}_{lbl}" for i, lbl in enumerate(labels)}
        elif self._mode == "passthrough" and column_data is not None:
            unique_vals = sorted(column_data.dropna().unique(), key=str)
            labels = [str(v) for v in unique_vals]
            labels.append(self.default)
            labels = list(dict.fromkeys(labels))
            self._direct_map = {v: v for v in labels}
            self._idx_to_token = {i: f"{self.prefix}_{lbl}" for i, lbl in enumerate(labels)}
        else:
            self._idx_to_token = {0: f"{self.prefix}_{self.default}"}

        self._vocab_built = True

    def tokenize(self, column_data: pd.Series) -> pd.Series:
        if self._mode == "range":
            return self._tokenize_range(column_data)
        return self._tokenize_direct(column_data)

    def _tokenize_direct(self, column_data: pd.Series) -> pd.Series:
        host = column_data if column_data.dtype == object else column_data.astype(str)
        if self._direct_map:
            mapped = host.map(self._direct_map).fillna(self.default)
        else:
            mapped = host.fillna(self.default)
        result = self.prefix + "_" + mapped.astype(str)
        return pd.Series(result.values, index=column_data.index)

    def _tokenize_range(self, column_data: pd.Series) -> pd.Series:
        vals = np.asarray(column_data.to_numpy(), dtype=np.int64)
        result = np.full(len(vals), f"{self.prefix}_{self.default}", dtype=object)
        for lo, hi, label in self._range_lookup:
            mask = (vals >= lo) & (vals <= hi)
            result[mask] = f"{self.prefix}_{label}"
        return pd.Series(result, index=column_data.index)

    def __repr__(self) -> str:
        status = "built" if self._vocab_built else "not built"
        return f"CPUMappingTokenizer(prefix={self.prefix}, mode={self._mode}, {status})"
