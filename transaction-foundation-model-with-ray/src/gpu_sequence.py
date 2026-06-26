# SPDX-License-Identifier: Apache-2.0
"""On-device sequence assembly (the back-half ``build_sequences`` on GPU).

This is the cuDF/CuPy analogue of the numpy ``build_sequences`` in
``ray_tokenize`` (the ``map_groups`` UDF that packs a user/card's tokenized
transactions into fixed-length causal-LM sequences). Unlike the numpy version,
which is called once per group, ``build_sequences_gpu`` processes a *whole
shuffled partition* (many ``uc_key`` groups) in one vectorized pass so it can run
inside a single full-GPU shuffle rank (the fused path) or as a ``cudf``
``map_batches`` over the shuffle output (the isolated path).

Correctness bar is *downstream-safe*, not bit-exact vs the CPU path: the output is
a valid causal-LM corpus with the same per-(user, card) ts-ordered chunking and
the same ``<bos> txn <sep> txn ... <eos> <pad>...`` structure / ``SEQ_LENGTH`` /
``SEQ_CHUNK_SIZE``, so pretraining (NB03) is unaffected. Ties on ``ts`` may be
ordered differently than the numpy stable sort.

Module-level imports are head-safe (numpy only); cuDF/CuPy are imported lazily
inside ``build_sequences_gpu`` so this module ships to workers via ``py_modules``
and stays importable on a CPU head.
"""

from __future__ import annotations

import numpy as np

from . import ray_common as C

N_FIELDS = 12
#: Per-transaction token columns in the GPU-native tokenized parquet schema.
TOKEN_COLS = [f"tok_{i:02d}" for i in range(N_FIELDS)]

__all__ = [
    "N_FIELDS",
    "TOKEN_COLS",
    "build_sequences_gpu",
    "build_sequences_presorted_gpu",
    "GPUSequenceBuilder",
    "split_token_matrix",
    "build_sequences_from_cols",
]


# --------------------------------------------------------------------------- #
# Input/output plumbing helpers (numpy; shared by gen-input and the CPU engine)
# --------------------------------------------------------------------------- #
def split_token_matrix(batch: dict, token_cols=None) -> dict:
    """``map_batches`` fn: split a ``token_ids`` (n, 12) matrix into 12 int32
    columns (``tok_00``..``tok_11``) so the tokenized parquet is a flat, fully
    GPU-native (and shuffle-native) columnar schema. Keeps ``uc_key``, ``ts`` and
    any ``label``; drops the 2-D ``token_ids`` tensor."""
    token_cols = token_cols or TOKEN_COLS
    tok = np.asarray(batch["token_ids"])
    out = {"uc_key": batch["uc_key"], "ts": batch["ts"]}
    for i, name in enumerate(token_cols):
        out[name] = np.ascontiguousarray(tok[:, i]).astype("int32")
    if "label" in batch:
        out["label"] = batch["label"]
    return out


def build_sequences_from_cols(group: dict, seq_length: int = C.SEQ_LENGTH,
                              chunk_size: int = C.SEQ_CHUNK_SIZE, token_cols=None):
    """CPU ``map_groups`` adapter for the flat columnar schema: stack
    ``tok_00``..``tok_11`` back into a (n, 12) matrix and defer to the *unchanged*
    numpy ``build_sequences`` (so the CPU baseline algorithm is byte-for-byte the
    original)."""
    from .ray_tokenize import build_sequences

    token_cols = token_cols or TOKEN_COLS
    token_ids = np.stack([np.asarray(group[c]) for c in token_cols], axis=1)
    return build_sequences({"ts": np.asarray(group["ts"]), "token_ids": token_ids},
                           seq_length=seq_length, chunk_size=chunk_size)


# --------------------------------------------------------------------------- #
# On-device list<int64> column construction (no host round trip)
# --------------------------------------------------------------------------- #
def _fixed_list_series(values_2d, cudf, cp):
    """Build a cuDF ``list<int64>`` Series (one fixed-width list per row) from a
    (n, width) device array, sharing the device buffer (no D2H copy)."""
    from cudf.core.column import as_column
    from cudf.core.column.lists import ListColumn
    from cudf.core.dtypes import ListDtype

    n, width = values_2d.shape
    flat = cp.ascontiguousarray(values_2d).ravel()
    child = as_column(flat)
    offsets = as_column(cp.arange(0, (n + 1) * width, width, dtype="int32"))
    lc = ListColumn(data=None, size=n, dtype=ListDtype(child.dtype), mask=None,
                    offset=0, null_count=0, children=(offsets, child))
    return cudf.Series._from_column(lc)


# --------------------------------------------------------------------------- #
# The on-device builder
# --------------------------------------------------------------------------- #
def build_sequences_gpu(df, seq_length: int = C.SEQ_LENGTH,
                        chunk_size: int = C.SEQ_CHUNK_SIZE, token_cols=None,
                        key_col: str = "uc_key", ts_col: str = "ts",
                        bos: int = C.BOS_TOKEN_ID, eos: int = C.EOS_TOKEN_ID,
                        sep: int = C.SEP_TOKEN_ID, pad: int = C.PAD_TOKEN_ID,
                        out_col: str = "input_ids", out_dtype: str = "int64",
                        return_matrix: bool = False):
    """Vectorized on-device ``build_sequences`` over a whole shuffled partition.

    ``df`` is a ``cudf.DataFrame`` holding one or more *complete* ``uc_key`` groups
    (guaranteed by the hash shuffle). Returns a ``cudf.DataFrame`` with a single
    ``input_ids`` ``list<int64>[seq_length]`` column (one row per output sequence).

    Layout per sequence (fills ``seq_length`` exactly for a full ``chunk_size``
    chunk): ``col 0 = <bos>``; transaction ``j``'s ``n_fields`` token ids occupy
    ``1 + j*(n_fields+1) .. +n_fields-1``; the slot ``1 + j*(n_fields+1) +
    n_fields`` holds ``<sep>`` (or ``<eos>`` for the chunk's last txn); the rest is
    ``<pad>``.

    ``out_dtype`` controls the emitted ``input_ids`` element type. The default
    ``int64`` preserves the downstream (NB03) contract; ``int32`` halves the scatter
    buffer and the Parquet write (token ids fit in int32 for the ~6251 vocab).
    """
    import cudf
    import cupy as cp

    token_cols = list(token_cols) if token_cols is not None else TOKEN_COLS
    n_fields = len(token_cols)
    stride = n_fields + 1  # n_fields token slots + 1 sep/eos slot per transaction
    need = 1 + chunk_size * stride
    if need > seq_length:
        raise ValueError(
            f"seq_length={seq_length} too small for chunk_size={chunk_size}, "
            f"n_fields={n_fields} (need {need})"
        )

    if len(df) == 0:
        empty = cp.empty((0, seq_length), dtype=out_dtype)
        if return_matrix:
            return empty
        return cudf.DataFrame({out_col: _fixed_list_series(
            empty, cudf, cp)})

    # 1. Co-locate + time-order each group's transactions.
    df = df.sort_values([key_col, ts_col], ignore_index=True)

    # 2. Per-row running index within group (r), group index, and group size.
    r = df.groupby(key_col, sort=False).cumcount().to_cupy().astype("int64")
    group_idx = cp.cumsum((r == 0).astype("int64")) - 1          # 0-based, sorted-key order
    gsize_per_group = df.groupby(key_col, sort=True).size().to_cupy().astype("int64")
    gsize = gsize_per_group[group_idx]                            # per row

    # 3. Chunk assignment + global sequence id.
    j = r % chunk_size                                           # txn position in chunk
    chunk_in_group = r // chunk_size
    nseq_per_group = (gsize_per_group + chunk_size - 1) // chunk_size
    seq_offset_per_group = cp.cumsum(nseq_per_group) - nseq_per_group   # exclusive prefix
    seq_id = seq_offset_per_group[group_idx] + chunk_in_group
    n_total = int(nseq_per_group.sum())

    # 4. Scatter tokens into (n_total, seq_length); PAD fill, BOS at col 0.
    out = cp.full((n_total, seq_length), pad, dtype=out_dtype)
    out[:, 0] = bos
    flat = out.ravel()
    base = 1 + j * stride
    row_off = seq_id * seq_length
    for f, col in enumerate(token_cols):
        flat[row_off + base + f] = df[col].to_cupy().astype(out_dtype)
    # SEP between transactions, EOS on the last transaction of each chunk.
    is_last_in_chunk = (j == (chunk_size - 1)) | (r == (gsize - 1))
    flat[row_off + base + n_fields] = cp.where(is_last_in_chunk, eos, sep)

    if return_matrix:
        return out
    return cudf.DataFrame({out_col: _fixed_list_series(out, cudf, cp)})


def build_sequences_presorted_gpu(df, seq_length: int = C.SEQ_LENGTH,
                                  chunk_size: int = C.SEQ_CHUNK_SIZE,
                                  token_cols=None, key_col: str = "uc_key",
                                  bos: int = C.BOS_TOKEN_ID,
                                  eos: int = C.EOS_TOKEN_ID,
                                  sep: int = C.SEP_TOKEN_ID,
                                  pad: int = C.PAD_TOKEN_ID,
                                  out_col: str = "input_ids",
                                  out_dtype: str = "int64",
                                  return_matrix: bool = False):
    """Build sequences when rows are already sorted by ``key_col`` then time.

    The CSV-derived fast layout writes each user range sorted by
    ``(User, Card, Year, Month, Day, Time)``. Tokenization preserves row order, so
    the expensive partition-wide ``sort_values([uc_key, ts])`` and cuDF groupby
    cumcount/size calls in :func:`build_sequences_gpu` can be replaced with simple
    device prefix arithmetic over the already-contiguous groups.
    """
    import cudf
    import cupy as cp

    token_cols = list(token_cols) if token_cols is not None else TOKEN_COLS
    n_fields = len(token_cols)
    stride = n_fields + 1
    need = 1 + chunk_size * stride
    if need > seq_length:
        raise ValueError(
            f"seq_length={seq_length} too small for chunk_size={chunk_size}, "
            f"n_fields={n_fields} (need {need})"
        )

    n_rows = len(df)
    if n_rows == 0:
        empty = cp.empty((0, seq_length), dtype=out_dtype)
        if return_matrix:
            return empty
        return cudf.DataFrame({out_col: _fixed_list_series(
            empty, cudf, cp)})

    key = df[key_col].to_cupy().astype("int64")
    new_group = cp.empty(n_rows, dtype=cp.bool_)
    new_group[0] = True
    if n_rows > 1:
        new_group[1:] = key[1:] != key[:-1]

    starts = cp.nonzero(new_group)[0].astype("int64")
    group_idx = cp.cumsum(new_group.astype("int64")) - 1
    row_num = cp.arange(n_rows, dtype=cp.int64)
    r = row_num - starts[group_idx]

    ends = cp.concatenate((starts[1:], cp.asarray([n_rows], dtype=cp.int64)))
    gsize_per_group = ends - starts
    gsize = gsize_per_group[group_idx]

    j = r % chunk_size
    chunk_in_group = r // chunk_size
    nseq_per_group = (gsize_per_group + chunk_size - 1) // chunk_size
    seq_offset_per_group = cp.cumsum(nseq_per_group) - nseq_per_group
    seq_id = seq_offset_per_group[group_idx] + chunk_in_group
    n_total = int(nseq_per_group.sum())

    out = cp.full((n_total, seq_length), pad, dtype=out_dtype)
    out[:, 0] = bos
    flat = out.ravel()
    base = 1 + j * stride
    row_off = seq_id * seq_length
    for f, col in enumerate(token_cols):
        flat[row_off + base + f] = df[col].to_cupy().astype(out_dtype)
    is_last_in_chunk = (j == (chunk_size - 1)) | (r == (gsize - 1))
    flat[row_off + base + n_fields] = cp.where(is_last_in_chunk, eos, sep)

    if return_matrix:
        return out
    return cudf.DataFrame({out_col: _fixed_list_series(out, cudf, cp)})


class GPUSequenceBuilder:
    """Stateful ``map_batches`` wrapper around :func:`build_sequences_gpu` for the
    *isolated* GPU engine (a fractional-GPU actor pool over the shuffled partitions).
    ``batch_format="cudf"`` so each batch arrives as a ``cudf.DataFrame``."""

    def __init__(self, seq_length: int = C.SEQ_LENGTH,
                 chunk_size: int = C.SEQ_CHUNK_SIZE, token_cols=None,
                 out_dtype: str = "int64"):
        self._kw = dict(seq_length=seq_length, chunk_size=chunk_size,
                        token_cols=token_cols, out_dtype=out_dtype)

    def __call__(self, batch):
        return build_sequences_gpu(batch, **self._kw)
