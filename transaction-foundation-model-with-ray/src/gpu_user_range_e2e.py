# SPDX-License-Identifier: Apache-2.0
"""Fused user-range GPU e2e path for sorted TabFormer splits.

The v3 TabFormer split parquet is clustered by ``User``. Since NB02 sequence
groups are ``(User, Card)``, a user range contains complete groups across
train/val/test. That lets one full-GPU actor read its user slice, tokenize,
build sequences, and write them without a global hash shuffle or an Arrow
object-store handoff.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ray

from . import ray_common as C

UserRange = Tuple[int, int, int]


@ray.remote(num_gpus=1)
class GPUUserRangeE2EWorker:
    """One full-GPU worker for a list of contiguous user ranges."""

    def __init__(
        self,
        *,
        cufile_policy: Optional[str] = "KVIKIO",
        merchant_hash_size: int = C.MERCHANT_HASH_SIZE,
        seq_length: int = C.SEQ_LENGTH,
        chunk_size: int = C.SEQ_CHUNK_SIZE,
        out_dtype: str = "int64",
        write_kwargs: Optional[Dict[str, Any]] = None,
        prepare_original_in_worker: bool = False,
        tensor_output: bool = False,
    ):
        if not prepare_original_in_worker:
            raise ValueError(
                "GPUUserRangeE2EWorker expects original parquet input and "
                "timed in-worker preparation"
            )
        if cufile_policy:
            os.environ.setdefault("LIBCUDF_CUFILE_POLICY", cufile_policy)

        import cudf  # lazy: GPU worker only
        import cupy as cp  # lazy: GPU worker only

        from src.gpu_sequence import build_sequences_presorted_gpu
        from src.ray_tokenize import GPUTokenizer
        from src.tokenizer.financial_pipeline import ALL_STATES

        self._cudf = cudf
        self._cp = cp
        self._tokenizer = GPUTokenizer(
            merchant_hash_size=merchant_hash_size,
            prepared_codes=True,
        )
        self._build_sequences_presorted_gpu = build_sequences_presorted_gpu
        self._seq_length = seq_length
        self._chunk_size = chunk_size
        self._out_dtype = out_dtype
        self._write_kwargs = dict(write_kwargs or {})
        self._tensor_output = tensor_output
        self._state_labels = list(dict.fromkeys(sorted(set(ALL_STATES)) + ["XX"]))
        self._state_to_code = {
            label: idx for idx, label in enumerate(self._state_labels)
        }
        self._state_default = int(self._state_to_code["XX"])

    def ready(self) -> bool:
        return True

    @staticmethod
    def _is_numeric_dtype(dtype) -> bool:
        import numpy as np

        try:
            return np.issubdtype(dtype, np.number)
        except TypeError:
            return False

    def _prepare_codes(self, gdf):
        """Project original TabFormer columns to the prepared-code schema in VRAM.

        This is the timed replacement for the old prewritten fast parquet layout:
        source parquet stays untouched, while conversion and sorting happen inside
        the GPU worker before tokenization/sequence assembly.
        """
        cudf = self._cudf
        cp = self._cp

        out = cudf.DataFrame()
        out["User"] = gdf["User"].astype("int32")
        out["Card"] = gdf["Card"].astype("int8")
        out["Year"] = gdf["Year"].astype("int16")
        out["Month"] = gdf["Month"].astype("int8")
        out["Day"] = gdf["Day"].astype("int8")

        time_col = gdf["Time"]
        if self._is_numeric_dtype(time_col.dtype):
            minutes = time_col.fillna(0).astype("int16")
        else:
            time_txt = time_col.fillna("00:00").astype("str")
            hh = time_txt.str.slice(0, 2).astype("int16")
            mm = time_txt.str.slice(3, 5).astype("int16")
            minutes = (hh * 60 + mm).astype("int16")
        out["Time"] = minutes

        amount_col = gdf["Amount"]
        if self._is_numeric_dtype(amount_col.dtype):
            out["Amount"] = amount_col.fillna(0).astype("float32")
        else:
            out["Amount"] = (
                amount_col.fillna("$0").astype("str")
                .str.replace("$", "", regex=False)
                .astype("float32")
            )

        chip = gdf["Use Chip"].fillna("").astype("str").str.upper()
        chip_code = cp.full(len(gdf), 3, dtype=cp.int8)
        chip_code = cp.where((chip == "CHIP TRANSACTION").values, 0, chip_code)
        chip_code = cp.where((chip == "ONLINE TRANSACTION").values, 1, chip_code)
        chip_code = cp.where((chip == "SWIPE TRANSACTION").values, 2, chip_code)
        out["Use Chip"] = cudf.Series(chip_code, index=gdf.index).astype("int8")

        out["Merchant Name"] = gdf["Merchant Name"].fillna(0).astype("int64")

        state = (
            gdf["Merchant State"].fillna("XX").astype("str")
            .str.upper().str.strip()
        )
        state = state.where(state != "", "XX")
        out["Merchant State"] = (
            state.map(self._state_to_code)
            .fillna(self._state_default)
            .astype("int16")
        )

        out["Zip"] = gdf["Zip"].fillna(0).astype("int32")
        out["MCC"] = gdf["MCC"].fillna(-1).astype("int16")
        return out.sort_values(
            ["User", "Card", "Year", "Month", "Day", "Time"],
            ignore_index=True,
        )

    def run(
        self,
        *,
        paths: Sequence[str],
        user_ranges: Sequence[UserRange],
        out_dir: str,
        columns: Sequence[str],
    ) -> Dict[str, Any]:
        cudf = self._cudf
        os.makedirs(out_dir, exist_ok=True)

        in_rows = 0
        out_seqs = 0
        read_tokenize_s = 0.0
        prepare_s = 0.0
        build_s = 0.0
        write_s = 0.0
        ranges_done: List[Dict[str, Any]] = []
        t_actor0 = time.perf_counter()
        write_workers = max(1, int(os.environ.get("TFM_USER_RANGE_WRITE_WORKERS", "2")))
        write_pool = ThreadPoolExecutor(max_workers=write_workers)
        write_futures = []

        def _submit_write(cdf, fpath: str) -> None:
            def _write():
                t_write0 = time.perf_counter()
                if self._tensor_output:
                    import pyarrow as pa
                    import pyarrow.parquet as pq
                    from ray.data.extensions import ArrowTensorArray

                    kwargs = dict(self._write_kwargs)
                    row_group_size = kwargs.pop("row_group_size_rows", None)
                    arr = self._cp.asnumpy(cdf)
                    tensor_arr = ArrowTensorArray.from_numpy(
                        arr, column_name="input_ids"
                    )
                    table = pa.Table.from_arrays(
                        [tensor_arr], names=["input_ids"]
                    )
                    pq.write_table(
                        table,
                        fpath,
                        row_group_size=row_group_size,
                        **kwargs,
                    )
                else:
                    cdf.to_parquet(fpath, index=False, **self._write_kwargs)
                return time.perf_counter() - t_write0

            write_futures.append(write_pool.submit(_write))

        def _drain_one_write() -> None:
            nonlocal write_s
            if write_futures:
                write_s += write_futures.pop(0).result()

        actor_user_lo = min(r[0] for r in user_ranges)
        actor_user_hi = max(r[1] for r in user_ranges)

        t0 = time.perf_counter()
        actor_filters = [
            ("User", ">=", int(actor_user_lo)),
            ("User", "<", int(actor_user_hi)),
        ]
        raw_parts = []
        actor_in_rows = 0
        for path in paths:
            gdf = cudf.read_parquet(
                path, columns=list(columns), filters=actor_filters
            )
            n = len(gdf)
            if n == 0:
                continue
            actor_in_rows += n
            raw_parts.append(gdf)
        if raw_parts:
            raw = (
                raw_parts[0]
                if len(raw_parts) == 1
                else cudf.concat(raw_parts, ignore_index=True)
            )
            t_prepare0 = time.perf_counter()
            prepared = self._prepare_codes(raw)
            prepare_s += time.perf_counter() - t_prepare0
            actor_tok = self._tokenizer(prepared)
            del raw, prepared, raw_parts
        else:
            actor_tok = cudf.DataFrame()
        read_tokenize_s += time.perf_counter() - t0

        def _build(tok):
            return self._build_sequences_presorted_gpu(
                tok,
                seq_length=self._seq_length,
                chunk_size=self._chunk_size,
                out_dtype=self._out_dtype,
                return_matrix=self._tensor_output,
            )

        for user_lo, user_hi, part_id in user_ranges:
            key_lo = int(user_lo) * 100
            key_hi = int(user_hi) * 100
            if len(actor_tok) > 0:
                mask = (actor_tok["uc_key"] >= key_lo) & (actor_tok["uc_key"] < key_hi)
                tok = actor_tok[mask]
                range_in_rows = len(tok)
            else:
                tok = cudf.DataFrame()
                range_in_rows = 0

            t1 = time.perf_counter()
            built = _build(tok)
            nseq = len(built)
            build_s += time.perf_counter() - t1

            if nseq > 0:
                fpath = os.path.join(out_dir, f"part_{part_id:05d}.parquet")
                _submit_write(built, fpath)
                if len(write_futures) >= write_workers:
                    _drain_one_write()

            in_rows += range_in_rows
            out_seqs += nseq
            ranges_done.append(
                {
                    "user_lo": int(user_lo),
                    "user_hi": int(user_hi),
                    "partition": int(part_id),
                    "in_rows": int(range_in_rows),
                    "out_seqs": int(nseq),
                }
            )

            del tok, built

        if in_rows != actor_in_rows:
            raise RuntimeError(
                f"partition row accounting mismatch: partitions={in_rows}, "
                f"actor_range={actor_in_rows}"
            )
        while write_futures:
            _drain_one_write()
        write_pool.shutdown(wait=True)
        del actor_tok

        actor_s = time.perf_counter() - t_actor0
        return {
            "in_rows": int(in_rows),
            "out_seqs": int(out_seqs),
            "actor_s": round(actor_s, 3),
            "read_tokenize_s": round(read_tokenize_s, 3),
            "prepare_s": round(prepare_s, 3),
            "build_s": round(build_s, 3),
            "write_s": round(write_s, 3),
            "ranges": ranges_done,
        }
