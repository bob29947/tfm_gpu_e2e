# SPDX-License-Identifier: Apache-2.0
"""
CPU data preparation for the tokenization benchmark.

NB01 produces the temporal train/val/test splits with cuDF feature engineering on
a GPU worker. For the CPU-only preprocessing benchmark we only need those splits as
*input* to the tokenizer, and producing them is not the stage under measurement, so
we recreate exactly NB01's date-based 80/10/10 temporal split in plain pandas on the
head node.

This is faithful to NB01 (`01_dataset_baseline_ray.ipynb`):
  - date = "YYYY-MM-DD" from Year/Month/Day
  - per-day counts -> cumulative -> first date crossing 80% / 90% of total rows
  - train: date < train_cut ; val: train_cut <= date < test_cut ; test: date >= test_cut
  - splits keep the original TabFormer schema (including "Is Fraud?") so the tokenizer's
    fraud-label lookup works unchanged.

Synthetic data uses the existing pandas generator (`src/data_gen.py`); set
``TFM_REAL_CSV=/path/to/card_transaction.v1.csv`` to use the real dataset instead.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from src import data_gen
from src import ray_common as C

RAW_FILE = C.RAW_DIR / "transactions.parquet"
SPLITS = ("train", "val", "test")


def _split_has_data(split: str) -> bool:
    d = C.SPLIT_DIR / split
    return d.is_dir() and any(d.glob("*.parquet"))


def prepare_raw(n_users: int = 2000, avg_txns_per_user: int = 750, seed: int = 42) -> Path:
    """Materialize the raw TabFormer-schema parquet once (synthetic or real)."""
    if RAW_FILE.exists():
        print(f"[raw] already present: {RAW_FILE}")
        return RAW_FILE

    real_csv = os.environ.get("TFM_REAL_CSV")
    if real_csv:
        n = data_gen.materialize_real(real_csv, RAW_FILE)
        print(f"[raw] materialized REAL dataset: {n:,} rows -> {RAW_FILE}")
    else:
        n = data_gen.materialize_synthetic(
            RAW_FILE, n_users=n_users, avg_txns_per_user=avg_txns_per_user, seed=seed
        )
        print(f"[raw] generated synthetic dataset: {n:,} rows -> {RAW_FILE}")
    return RAW_FILE


def _temporal_cutoffs(df: pd.DataFrame) -> tuple[str, str]:
    """Replicate NB01: first date whose cumulative row count crosses 80% / 90%."""
    daily = (
        df.groupby("date").size().reset_index(name="n").sort_values("date").reset_index(drop=True)
    )
    daily["cum"] = daily["n"].cumsum()
    total = int(daily["cum"].iloc[-1])

    def cutoff(ratio: float) -> str:
        return daily.loc[daily["cum"] >= total * ratio, "date"].iloc[0]

    return cutoff(0.8), cutoff(0.9)


def prepare_splits(force: bool = False) -> dict[str, int]:
    """Create SPLIT_DIR/{train,val,test} from the raw parquet (idempotent)."""
    if not force and all(_split_has_data(s) for s in SPLITS):
        counts = {s: len(pd.read_parquet(C.SPLIT_DIR / s)) for s in SPLITS}
        print(f"[split] already present: {counts}")
        return counts

    prepare_raw()
    df = pd.read_parquet(RAW_FILE)

    # date helper (zero-padded so lexical order == chronological order), as in NB01.
    date = (
        df["Year"].astype(str)
        + "-"
        + df["Month"].astype(str).str.zfill(2)
        + "-"
        + df["Day"].astype(str).str.zfill(2)
    )
    df = df.assign(date=date)

    train_cut, test_cut = _temporal_cutoffs(df)
    print(f"[split] train/val cutoff: {train_cut}   val/test cutoff: {test_cut}")

    masks = {
        "train": df["date"] < train_cut,
        "val": (df["date"] >= train_cut) & (df["date"] < test_cut),
        "test": df["date"] >= test_cut,
    }

    counts: dict[str, int] = {}
    for split, mask in masks.items():
        out_dir = C.SPLIT_DIR / split
        out_dir.mkdir(parents=True, exist_ok=True)
        # Clear any stale parts for an idempotent rewrite.
        for p in out_dir.glob("*.parquet"):
            p.unlink()
        part = df[mask].drop(columns="date").reset_index(drop=True)  # keep TabFormer schema
        part.to_parquet(out_dir / "data.parquet", index=False)
        counts[split] = len(part)

    n_fraud = {
        s: int((pd.read_parquet(C.SPLIT_DIR / s)["Is Fraud?"] == "Yes").sum()) for s in SPLITS
    }
    print(f"[split] rows={counts}  fraud={n_fraud}  -> {C.SPLIT_DIR}")
    return counts


def main() -> None:
    prepare_splits()


if __name__ == "__main__":
    main()
