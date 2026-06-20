# SPDX-License-Identifier: Apache-2.0
"""
Modular tokenizer pipeline (CPU). pandas mirror of ``src/tokenizer/pipeline.py``.

Orchestrates ordered tokenizer steps and manages a global vocabulary with
per-step offsets. The vocab/offset logic is pure Python and copied verbatim from
the GPU pipeline so global token IDs are identical; only ``transform`` differs
(sequential pandas concat instead of cuDF streams + ``cudf.concat``).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

import pandas as pd

from .base import CPUBaseTokenizer


class CPUTokenizerPipeline:
    """Ordered CPUBaseTokenizer steps with global vocab offsets.

    Two-stage by design: each step emits a human-readable token *string* (e.g.
    ``HOUR_03``, ``CAT_RETAIL``) and the pipeline maps those strings to global
    integer IDs via per-step vocab offsets. A faster CPU path could emit integer
    IDs directly, but keeping the intermediate token strings makes the reference
    implementation easy to inspect, diff, and debug -- an intentional trade-off.
    """

    SPECIAL_TOKENS = {
        "PAD": "<pad>",
        "BOS": "<bos>",
        "EOS": "<eos>",
        "SEP": "<sep>",
        "UNK": "<unk>",
    }

    def __init__(self, special_tokens: Optional[Dict[str, str]] = None):
        self.steps: Dict[str, CPUBaseTokenizer] = {}
        self.vocab_sizes: Dict[str, int] = {}
        self.vocab_offset: Dict[str, int] = {}
        self.column_specs: Dict[str, List[str]] = {}
        self.tokenizer_order: List[str] = []

        self.special_tokens = special_tokens or dict(self.SPECIAL_TOKENS)
        self.special_token_ids = {
            tok: idx for idx, tok in enumerate(self.special_tokens.values())
        }
        self.num_special_tokens = len(self.special_tokens)
        self.global_vocab_size = self.num_special_tokens

        self.is_fitted = False
        self._vocab: Optional[Dict[str, int]] = None
        self._id_to_token: Optional[Dict[int, str]] = None

    @staticmethod
    def _normalize_key(col):
        return list(col) if isinstance(col, list) else [col]

    def add_step(
        self, column_name: Union[list, str], tokenizer: CPUBaseTokenizer
    ) -> "CPUTokenizerPipeline":
        col = self._normalize_key(column_name)
        tok_id = "_".join(col)
        self.steps[tok_id] = tokenizer
        self.column_specs[tok_id] = col
        self.tokenizer_order.append(tok_id)
        return self

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame) -> "CPUTokenizerPipeline":
        self._fit_sequential(df)
        self._build_global_vocab()
        self.is_fitted = True
        return self

    def _fit_sequential(self, df: pd.DataFrame) -> None:
        current_offset = self.num_special_tokens
        for tok_id in self.tokenizer_order:
            columns = self.column_specs[tok_id]
            missing = set(columns) - set(df.columns)
            if missing:
                raise ValueError(f"Columns {missing} not found in DataFrame")

            tokenizer = self.steps[tok_id]
            col_data = df[columns] if len(columns) > 1 else df[columns[0]]
            tokenizer.build_vocab(col_data)

            vs = tokenizer.vocab_size
            self.vocab_sizes[tok_id] = vs

            if tokenizer._idx_to_token and isinstance(
                next(iter(tokenizer._idx_to_token.values())), dict
            ):
                for sub in tokenizer._idx_to_token:
                    sub_size = len(tokenizer._idx_to_token[sub])
                    self.vocab_offset[f"{tok_id}.{sub}"] = current_offset
                    current_offset += sub_size
            else:
                self.vocab_offset[tok_id] = current_offset
                current_offset += vs

        self.global_vocab_size = current_offset

    def _build_global_vocab(self) -> None:
        vocab: Dict[str, int] = {}
        id_to_token: Dict[int, str] = {}

        for tok_str, idx in self.special_token_ids.items():
            vocab[tok_str] = idx
            id_to_token[idx] = tok_str

        for tok_id in self.tokenizer_order:
            tokenizer = self.steps[tok_id]
            if tokenizer._idx_to_token is None:
                continue

            if isinstance(next(iter(tokenizer._idx_to_token.values()), None), dict):
                for sub_key, sub_dict in tokenizer._idx_to_token.items():
                    offset = self.vocab_offset.get(f"{tok_id}.{sub_key}", 0)
                    for local_idx, token_str in sub_dict.items():
                        gid = int(local_idx) + offset
                        vocab[token_str] = gid
                        id_to_token[gid] = token_str
            else:
                offset = self.vocab_offset.get(tok_id, 0)
                for local_idx, token_str in tokenizer._idx_to_token.items():
                    gid = int(local_idx) + offset
                    vocab[token_str] = gid
                    id_to_token[gid] = token_str

        self._vocab = vocab
        self._id_to_token = id_to_token

    @property
    def vocab(self) -> Dict[str, int]:
        return self._vocab if self._vocab is not None else {}

    @property
    def id_to_token(self) -> Dict[int, str]:
        return self._id_to_token if self._id_to_token is not None else {}

    # ------------------------------------------------------------- transform
    def transform(self, df: pd.DataFrame, validate_output: bool = False) -> pd.DataFrame:
        if not self.is_fitted:
            raise ValueError("Must call fit() before transform()")

        local_results = {}
        for tok_id in self.tokenizer_order:
            columns = self.column_specs[tok_id]
            # Same missing-column guard as fit(): the preprocessed frame must carry
            # every column each step consumes.
            missing = set(columns) - set(df.columns)
            if missing:
                raise ValueError(f"Columns {missing} not found in DataFrame")
            col_data = df[columns] if len(columns) > 1 else df[columns[0]]
            local_results[tok_id] = self.steps[tok_id].tokenize(col_data)

        parts = []
        for key, val in local_results.items():
            if isinstance(val, pd.Series):
                parts.append(val.to_frame(name=key))
            elif isinstance(val, pd.DataFrame):
                parts.append(val)
            else:
                parts.append(pd.DataFrame({key: val}))

        out = pd.concat(parts, axis=1)

        # Opt-in correctness check (off by default so the benchmarked path is
        # unaffected): every step must emit a non-null token string that exists in
        # the global vocab. Catches a misconfigured step or an out-of-vocab token
        # before it silently becomes UNK downstream.
        if validate_output:
            bad_cols = out.columns[out.isna().any(axis=0)].tolist()
            if bad_cols:
                raise ValueError(f"Tokenization produced nulls in columns: {bad_cols}")
            for col in out.columns:
                if (~out[col].isin(self.vocab)).any():
                    raise ValueError(f"Unknown tokens produced in {col}")

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
