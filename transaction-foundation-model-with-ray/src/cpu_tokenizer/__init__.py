# SPDX-License-Identifier: Apache-2.0
"""
CPU (pandas/numpy) port of the cuDF financial tokenizer in ``src/tokenizer/``.

This is a faithful, line-for-line translation of the GPU tokenizer that a normal
engineer would write without a GPU: the same modular steps, the same
*data-independent* vocabulary (so token IDs are identical), and the same
``preprocess`` logic, with cuDF/cuPy swapped for pandas/numpy. It is slower than
the GPU version only because pandas-on-CPU is genuinely slower than cuDF-on-GPU,
not because of any artificial slowdown.

Mirrors (component-by-component):
    base.py            <- src/tokenizer/base.py
    fixed_vocab.py     <- src/tokenizer/fixed_vocab.py
    mapping.py         <- src/tokenizer/mapping.py
    categorical_hash.py<- src/tokenizer/categorical_hash.py
    pipeline.py        <- src/tokenizer/pipeline.py
    financial_pipeline <- src/tokenizer/financial_pipeline.py

Only the default 12-field pipeline components are ported (FixedVocab / Mapping /
CategoricalHash). The optional cuML ``numerical`` and cuPy ``timedelta`` steps are
off by default in the blueprint and are intentionally not ported.
"""

from .financial_pipeline import CPUFinancialTokenizerPipeline
from .pipeline import CPUTokenizerPipeline

__all__ = ["CPUFinancialTokenizerPipeline", "CPUTokenizerPipeline"]
