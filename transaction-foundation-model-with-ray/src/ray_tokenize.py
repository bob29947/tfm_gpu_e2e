# SPDX-License-Identifier: Apache-2.0
"""
Ray Data tokenization building blocks (run on GPU workers).

Module-level imports are head-safe (numpy only); cuDF and the cuDF-based
tokenizer are imported lazily inside the actor so this module can be referenced
from the CPU head and shipped to workers via `py_modules`.
"""

from __future__ import annotations

import numpy as np

from . import ray_common as C


class GPUTokenizer:
    """Stateful Ray Data actor: cuDF financial tokenizer over a batch of raw
    transactions. Emits, per transaction, the (data-independent) field token
    IDs plus grouping/order keys and the fraud label.

    Returned arrays are plain numpy so the CPU head can handle them.
    """

    def __init__(self, merchant_hash_size: int = C.MERCHANT_HASH_SIZE, carry_cols=None,
                 summary_only: bool = False, prepared_codes: bool = False):
        import cudf  # lazy: worker-only
        import cupy as cp  # lazy: worker-only
        from src.tokenizer import FinancialTokenizerPipeline
        from src.tokenizer.financial_pipeline import INDUSTRY_RANGES, KNOWN_MCCS

        self._cudf = cudf
        self._cp = cp
        self.pipeline = (
            None if prepared_codes else FinancialTokenizerPipeline(
                merchant_hash_size=merchant_hash_size, use_streams=False,
            )
        )
        self._fitted = False
        # Profiling aid: when True, do all GPU work but return only a tiny scalar
        # summary instead of the full token matrix (isolates compute from the
        # host-side output-block serialization cost). Not used in production.
        self.summary_only = summary_only
        # Optional raw columns to pass through, aligned with each tokenized row
        # (used by NB04 so the embeddings table also holds raw features for the
        # NB05 "combined" model). Names are the original TabFormer column names.
        self.carry_cols = list(carry_cols) if carry_cols else []
        self.prepared_codes = prepared_codes
        self.merchant_hash_size = int(merchant_hash_size)

        if prepared_codes:
            self._offset = {
                "amt": 5,
                "merch": 12,
                "cat": 2012,
                "mcc": 2026,
                "hour": 2136,
                "dow": 2160,
                "month": 2167,
                "card": 2179,
                "chip": 2189,
                "zip3": 2193,
                "state": 3193,
                "cust": 3251,
            }

            cat_labels = sorted({lbl for _, _, lbl in INDUSTRY_RANGES})
            cat_labels.append("GENERAL")
            cat_to_idx = {lbl: i for i, lbl in enumerate(cat_labels)}
            cat_ranges = sorted(INDUSTRY_RANGES, key=lambda r: int(r[0]))
            self._cat_min = int(cat_ranges[0][0])
            self._cat_max = int(cat_ranges[-1][1])
            self._cat_bounds = cp.asarray(
                [int(hi) for _, hi, _ in cat_ranges], dtype=cp.int64
            )
            self._cat_codes = cp.asarray(
                [cat_to_idx[lbl] for _, _, lbl in cat_ranges], dtype=cp.int32
            )
            self._cat_default = int(cat_to_idx["GENERAL"])

            mcc_labels = list(dict.fromkeys(
                sorted(set(str(m) for m in KNOWN_MCCS)) + ["-1"]
            ))
            mcc_to_idx = {lbl: i for i, lbl in enumerate(mcc_labels)}
            self._mcc_default = int(mcc_to_idx["-1"])
            self._mcc_min = min(int(m) for m in KNOWN_MCCS)
            self._mcc_max = max(int(m) for m in KNOWN_MCCS)
            lut = np.full(
                self._mcc_max - self._mcc_min + 1,
                self._mcc_default,
                dtype=np.int32,
            )
            for m in KNOWN_MCCS:
                lut[int(m) - self._mcc_min] = int(mcc_to_idx[str(m)])
            self._mcc_lut = cp.asarray(lut, dtype=cp.int32)

    def _call_prepared_codes(self, gdf):
        """Tokenize the typed code schema produced inside GPUUserRangeE2EWorker."""
        cudf = self._cudf
        cp = self._cp
        off = self._offset

        user = gdf["User"].astype("int64")
        card = gdf["Card"].astype("int64")
        out = cudf.DataFrame()
        out["uc_key"] = (user * 100 + card).astype("int64")

        amt = gdf["Amount"].astype("float32").values
        out["tok_00"] = (
            (amt >= 10).astype(cp.int32)
            + (amt >= 50).astype(cp.int32)
            + (amt >= 100).astype(cp.int32)
            + (amt >= 500).astype(cp.int32)
            + (amt >= 1000).astype(cp.int32)
            + (amt >= 5000).astype(cp.int32)
            + off["amt"]
        ).astype(cp.int32)

        merch = gdf["Merchant Name"].astype("int64").hash_values().values
        out["tok_01"] = (
            cp.mod(merch, self.merchant_hash_size).astype(cp.int32)
            + off["merch"]
        ).astype(cp.int32)

        mcc = gdf["MCC"].astype("int64").values
        cat_pos = cp.clip(
            cp.searchsorted(self._cat_bounds, mcc, side="left"),
            0,
            self._cat_bounds.shape[0] - 1,
        )
        cat_code = self._cat_codes[cat_pos]
        cat_valid = (mcc >= self._cat_min) & (mcc <= self._cat_max)
        out["tok_02"] = (
            cp.where(cat_valid, cat_code, self._cat_default).astype(cp.int32)
            + off["cat"]
        ).astype(cp.int32)

        mcc_gi = mcc - self._mcc_min
        mcc_valid = (mcc_gi >= 0) & (mcc_gi < self._mcc_lut.shape[0])
        mcc_code = self._mcc_lut[cp.clip(mcc_gi, 0, self._mcc_lut.shape[0] - 1)]
        out["tok_03"] = (
            cp.where(mcc_valid, mcc_code, self._mcc_default).astype(cp.int32)
            + off["mcc"]
        ).astype(cp.int32)

        minutes = gdf["Time"].astype("int64").values
        hour = (minutes // 60).astype(cp.int32)
        out["tok_04"] = (hour + off["hour"]).astype(cp.int32)

        y = gdf["Year"].astype("int64").values
        mo = gdf["Month"].astype("int64").values
        d = gdf["Day"].astype("int64").values
        ms = cp.where(mo < 3, mo + 12, mo)
        ys = cp.where(mo < 3, y - 1, y)
        k = ys % 100
        j_cent = ys // 100
        h = (d + (13 * (ms + 1)) // 5 + k + k // 4 + j_cent // 4 + 5 * j_cent) % 7
        out["tok_05"] = (((h + 5) % 7).astype(cp.int32) + off["dow"]).astype(cp.int32)
        out["tok_06"] = (mo.astype(cp.int32) + off["month"]).astype(cp.int32)
        out["tok_07"] = (
            cp.clip(card.values, 0, 9).astype(cp.int32) + off["card"]
        ).astype(cp.int32)
        out["tok_08"] = (
            gdf["Use Chip"].astype("int32").values + off["chip"]
        ).astype(cp.int32)
        out["tok_09"] = (
            cp.clip(gdf["Zip"].astype("int64").values // 100, 0, 999).astype(cp.int32)
            + off["zip3"]
        ).astype(cp.int32)
        out["tok_10"] = (
            gdf["Merchant State"].astype("int32").values + off["state"]
        ).astype(cp.int32)
        out["tok_11"] = (
            cp.clip(user.values, 0, 2999).astype(cp.int32) + off["cust"]
        ).astype(cp.int32)
        return out

    @staticmethod
    def _fraud_label(proc, n, cp):
        # Device-side: compare on the GPU, single D2H of an int64 column.
        for col in ("is_fraud?", "is_fraud", "fraud"):
            if col in proc.columns:
                s = proc[col].astype("str")
                yes = ((s == "Yes") | (s == "1")).values.astype("int64")
                return cp.asnumpy(yes)
        return np.zeros(n, dtype="int64")

    def __call__(self, batch):
        cudf = self._cudf
        cp = self._cp
        # `batch` is a cudf.DataFrame already resident in VRAM: either decoded
        # straight from Parquet by the fused GPU reader (disk -> VRAM, no host
        # block), or handed to us by Ray via `batch_format="cudf"`. Everything
        # below runs on the GPU; only compact token-id arrays cross back to host.
        gdf = batch if isinstance(batch, cudf.DataFrame) else cudf.DataFrame(batch)
        if self.prepared_codes:
            return self._call_prepared_codes(gdf)
        # Fast path: integer-only date math, no sort, no time-delta groupby (all
        # unused by the 12-field vocab / read+tokenize stage).
        proc = self.pipeline.preprocess(
            gdf, sort=False, compute_time_delta=False, fast_dates=True
        )
        if not self._fitted:
            # vocab is data-independent (fixed bins/hash/ranges) -> consistent IDs.
            self.pipeline.fit(proc)
            self._fitted = True
        if self.summary_only:
            ids_dev = self.pipeline.transform_ids(proc)  # stays on device
            return {"chk": np.array([int(ids_dev.sum())], dtype="int64")}
        # On-device int32 (n, n_fields) token-ID matrix, then ONE D2H copy.
        token_ids = cp.asnumpy(self.pipeline.transform_ids(proc))
        user = proc["user"].astype("int64").values
        card = proc["card"].astype("int64").values
        uc_key = cp.asnumpy(user * 100 + card)            # unique (user, card) key
        ts = cp.asnumpy(proc["ts_epoch"].values)          # epoch s (integer date math)
        out = {
            "uc_key": uc_key,
            "ts": ts,
            "token_ids": token_ids,
            "label": self._fraud_label(proc, len(token_ids), cp),
        }
        for col in self.carry_cols:                    # raw features, row-aligned
            lc = col.strip().replace(" ", "_").lower()
            out[col] = proc[lc].to_pandas().to_numpy()
        return out


def build_sequences(group, seq_length: int = C.SEQ_LENGTH, chunk_size: int = C.SEQ_CHUNK_SIZE):
    """Ray Data `map_groups` fn: turn one (user, card)'s transactions into
    fixed-length causal-LM sequences:  <bos> txn1 <sep> txn2 ... <eos> <pad>...
    """
    ts, tok = group["ts"], group["token_ids"]
    order = np.argsort(ts, kind="stable")
    tok = tok[order]
    seqs = []
    for start in range(0, len(tok), chunk_size):
        chunk = tok[start:start + chunk_size]          # (m, n_fields)
        seq = [C.BOS_TOKEN_ID]
        for i, row in enumerate(chunk):
            seq.extend(int(x) for x in row)
            if i < len(chunk) - 1:
                seq.append(C.SEP_TOKEN_ID)
        seq.append(C.EOS_TOKEN_ID)
        seq = seq[:seq_length]
        arr = np.full(seq_length, C.PAD_TOKEN_ID, dtype="int64")
        arr[: len(seq)] = seq
        seqs.append(arr)
    if not seqs:
        return {"input_ids": np.zeros((0, seq_length), dtype="int64")}
    return {"input_ids": np.stack(seqs, axis=0)}
