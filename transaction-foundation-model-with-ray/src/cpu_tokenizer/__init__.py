# SPDX-License-Identifier: Apache-2.0
"""
CPU (pandas/numpy) financial tokenizer for the TabFormer transaction schema.

A realistic CPU implementation a normal engineer would write without a GPU:
modular tokenizer steps over a fixed, *data-independent* vocabulary (token IDs are
stable across runs; global vocab size 6251). It is vectorized pandas wherever that
is the obvious choice; the only scalar Python is the (deduplicated) MurmurHash3 of
merchant strings. It is slower than the GPU pipeline only because pandas-on-CPU is
genuinely slower than cuDF-on-GPU -- there is no artificial slowdown.

Components:
    base.py             - abstract tokenizer step + vocab bookkeeping
    fixed_vocab.py      - bounded-integer fields (AMT/HOUR/DOW/MONTH/CARD/ZIP3/CUST)
    mapping.py          - range / direct / passthrough maps (CAT/MCC/CHIP/STATE)
    categorical_hash.py - hash-bucket field (MERCH)
    pipeline.py         - ordered steps + global vocab offsets
    financial_pipeline  - the default 12-field TabFormer configuration
"""

from .financial_pipeline import CPUFinancialTokenizerPipeline
from .pipeline import CPUTokenizerPipeline

__all__ = ["CPUFinancialTokenizerPipeline", "CPUTokenizerPipeline"]
