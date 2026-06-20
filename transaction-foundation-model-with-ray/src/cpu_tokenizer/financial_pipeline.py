# SPDX-License-Identifier: Apache-2.0
"""
CPU financial tokenizer pipeline for the TabFormer credit-card schema (the
default 12-field configuration).

Standard 12-field pipeline:
    AMT  MERCH  CAT  MCC  HOUR  DOW  MONTH  CARD  CHIP  ZIP3  STATE  CUST

The implementation is vectorized pandas throughout -- amount binning, datetime
parts, ZIP/state formatting, and the fixed-vocab / range / hash-bucket mappings.
The one step with no natural vectorized form, hashing merchant-name strings with
MurmurHash3 (``sklearn.utils.murmurhash3_32``, seed 0), is kept as a scalar
Python loop but is deduplicated -- each distinct merchant is hashed once and the
result mapped back (see ``_hash_merchant_names``).

The static tables (KNOWN_MCCS / INDUSTRY_RANGES / CHIP_MAPPING / ALL_STATES) and
the per-field vocab offsets are fixed and data-independent, so the produced token
IDs are stable across runs (global vocab size 6251).
"""

from __future__ import annotations

import pandas as pd
from sklearn.utils import murmurhash3_32

from .pipeline import CPUTokenizerPipeline
from .fixed_vocab import CPUFixedVocabTokenizer
from .mapping import CPUMappingTokenizer
from .categorical_hash import CPUCategoricalHashTokenizer

# ── Static definitions (verbatim from src/tokenizer/financial_pipeline.py) ──

KNOWN_MCCS = [
    -1, 1711, 3000, 3001, 3005, 3006, 3007, 3008, 3009, 3058, 3066,
    3075, 3132, 3144, 3174, 3256, 3260, 3359, 3387, 3389, 3390, 3393,
    3395, 3405, 3504, 3509, 3596, 3640, 3684, 3722, 3730, 3771, 3775,
    3780, 4111, 4112, 4121, 4131, 4214, 4411, 4511, 4722, 4784, 4814,
    4829, 4899, 4900, 5045, 5094, 5192, 5193, 5211, 5251, 5261, 5300,
    5310, 5311, 5411, 5499, 5533, 5541, 5621, 5651, 5655, 5661, 5712,
    5719, 5722, 5732, 5733, 5812, 5813, 5814, 5815, 5816, 5912, 5921,
    5932, 5941, 5942, 5947, 5970, 5977, 6300, 7011, 7210, 7230, 7276,
    7349, 7393, 7531, 7538, 7542, 7549, 7801, 7802, 7832, 7922, 7995,
    7996, 8011, 8021, 8041, 8043, 8049, 8062, 8099, 8111, 8931, 9402,
]

INDUSTRY_RANGES = [
    (0, 1499, "AGRICULTURAL"),
    (1500, 2999, "CONTRACTED"),
    (3000, 3299, "AIRLINES"),
    (3300, 3499, "CAR_RENTAL"),
    (3500, 3999, "LODGING"),
    (4000, 4799, "TRANSPORTATION"),
    (4800, 4999, "UTILITIES"),
    (5000, 5599, "RETAIL"),
    (5600, 5699, "CLOTHING"),
    (5700, 7299, "MISC_STORES"),
    (7300, 7999, "BUSINESS"),
    (8000, 8999, "PROFESSIONAL"),
    (9000, 9999, "GOVERNMENT"),
]

CHIP_MAPPING = {
    "SWIPE TRANSACTION": "SWIPE",
    "CHIP TRANSACTION": "CHIP",
    "ONLINE TRANSACTION": "ONLINE",
}

ALL_STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
    "DC", "PR", "VI", "GU", "AS", "MP", "XX", "ONLINE",
]

AMOUNT_THRESHOLDS = [0, 10, 50, 100, 500, 1000, 5000]


def _hash_merchant_names(merch_clean: pd.Series) -> pd.Series:
    """MurmurHash3 (seed 0) of each cleaned merchant string.

    Scalar string hashing has no natural vectorized form, so this stays a Python
    loop -- but we hash each *distinct* merchant once and map the result back onto
    the full column. Merchant names repeat heavily, so this does a small fraction
    of the per-row Python work while preserving the exact hash semantics. Returns
    non-negative ints (uint32 range).
    """
    uniques = merch_clean.drop_duplicates()
    lut = {name: murmurhash3_32(name, seed=0, positive=True) for name in uniques}
    return merch_clean.map(lut).astype("int64")


class CPUFinancialTokenizerPipeline(CPUTokenizerPipeline):
    """Ready-to-use CPU pipeline for the TabFormer financial-transaction dataset.

    Only the default configuration is supported (fixed 7-bin amount, no optional
    cuML/time-delta steps), which is exactly what the GPU ``GPUTokenizer`` uses.
    """

    def __init__(self, merchant_hash_size: int = 2000, **kwargs):
        # Accept/ignore GPU-only kwargs (e.g. use_streams) for call-site parity.
        kwargs.pop("use_streams", None)
        kwargs.pop("stream_threshold", None)
        super().__init__(**kwargs)
        self.merchant_hash_size = merchant_hash_size
        self._configure_steps()

    def _configure_steps(self) -> None:
        # 1. Amount (fixed 7 dollar-threshold bins -> AMT_0..AMT_6)
        self.add_step("amt_val", CPUFixedVocabTokenizer(prefix="AMT", min_val=0, max_val=6))
        # 2. Merchant (hash buckets)
        self.add_step("merch_hash", CPUCategoricalHashTokenizer(
            vocab_limit=self.merchant_hash_size, special_token="MERCH",
        ))
        # 3. Industry category (derived from MCC via range lookup)
        self.add_step("mcc_int", CPUMappingTokenizer(
            prefix="CAT", ranges=INDUSTRY_RANGES, default="GENERAL",
        ))
        # 4. MCC code (known TabFormer codes + catch-all)
        self.add_step("mcc_str", CPUMappingTokenizer(
            prefix="MCC", values=[str(m) for m in KNOWN_MCCS], default="-1",
        ))
        # 5-7. Temporal: HOUR, DOW, MONTH
        self.add_step("hour", CPUFixedVocabTokenizer(prefix="HOUR", min_val=0, max_val=23, pad_width=2))
        self.add_step("dow", CPUFixedVocabTokenizer(prefix="DOW", min_val=0, max_val=6))
        self.add_step("month", CPUFixedVocabTokenizer(prefix="MONTH", min_val=1, max_val=12, pad_width=2))
        # 8. Card index
        self.add_step("card", CPUFixedVocabTokenizer(prefix="CARD", min_val=0, max_val=9))
        # 9. Chip type
        self.add_step("chip_upper", CPUMappingTokenizer(prefix="CHIP", mapping=CHIP_MAPPING, default="UNK"))
        # 10. ZIP3 region
        self.add_step("zip3", CPUFixedVocabTokenizer(prefix="ZIP3", min_val=0, max_val=999, pad_width=3))
        # 11. State
        self.add_step("state_clean", CPUMappingTokenizer(prefix="STATE", values=ALL_STATES, default="XX"))
        # 12. Customer ID
        self.add_step("cust", CPUFixedVocabTokenizer(prefix="CUST", min_val=0, max_val=2999))

    # ------------------------------------------------------------------
    # Preprocessing — raw DataFrame -> pipeline-ready columns (pandas mirror)
    # ------------------------------------------------------------------

    @staticmethod
    def preprocess(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize columns and derive intermediate fields (see GPU preprocess)."""
        df = df.copy()
        df.columns = [c.strip().replace(" ", "_").lower() for c in df.columns]

        # Fail fast (against normalized names) if the raw schema is missing any
        # field the downstream steps rely on -- clearer than an opaque KeyError.
        required = {
            "amount", "merchant_name", "mcc", "year", "month", "day", "time",
            "card", "use_chip", "zip", "merchant_state", "user",
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        amt = df["amount"].astype(str).str.replace("$", "", regex=False)
        amt_f = amt.astype(float)

        # Table-driven binning from AMOUNT_THRESHOLDS -> AMT_0..AMT_6 (the same 7
        # bins as the GPU path). right=False gives half-open [lo, hi) bins identical
        # to the previous ">=" threshold sum; NaN/negative amounts land in bin 0
        # (fillna(0) mirrors "no thresholds met -> 0").
        amount_bins = [-float("inf"), *AMOUNT_THRESHOLDS[1:], float("inf")]
        df["amt_val"] = (
            pd.cut(amt_f, bins=amount_bins, labels=False, right=False)
            .fillna(0)
            .astype("int32")
        )

        # Null-/dtype-safe normalization: coerce to the nullable string dtype and
        # fill missing names with "" before cleaning, so a NULL merchant hashes as
        # "" rather than the literal "nan".
        merch_clean = (
            df["merchant_name"]
            .astype("string")
            .fillna("")
            .str.upper()
            .str.replace(r"[^A-Z0-9\s\-]", "", regex=True)
        )
        df["merch_hash"] = _hash_merchant_names(merch_clean)

        mcc = df["mcc"].fillna(-1).astype(int)
        df["mcc_int"] = mcc
        df["mcc_str"] = mcc.astype(str)

        date_str = (
            df["year"].astype(str) + "-"
            + df["month"].astype(str).str.zfill(2) + "-"
            + df["day"].astype(str).str.zfill(2) + " "
            + df["time"].fillna("00:00").astype(str)
        )
        # Strict format (fast, unambiguous) but coerce-then-validate so malformed
        # timestamps raise a clear error instead of an opaque parse failure.
        dt = pd.to_datetime(date_str, format="%Y-%m-%d %H:%M", errors="coerce")
        if dt.isna().any():
            raise ValueError("Invalid datetime values encountered")
        df["hour"] = dt.dt.hour
        df["dow"] = dt.dt.dayofweek
        df["month"] = dt.dt.month

        df["card"] = df["card"].astype(int).clip(0, 9)
        df["chip_upper"] = df["use_chip"].astype(str).str.upper()

        # ``Zip`` is an object string ("95113.0") in some sources but a nullable
        # Float64 ("95113.0"/<NA>) in the real v1 splits; normalize to a plain
        # string first so the same slicing works regardless of input dtype.
        zip_col = (
            df["zip"].astype("string").fillna("00000")
            .str.replace(".0", "", regex=False)
        )
        df["zip3"] = zip_col.str[:3].str.zfill(3).astype(int)

        state = (
            df["merchant_state"]
            .astype("string")
            .fillna("XX")
            .str.upper()
            .str.strip()
        )
        df["state_clean"] = state.where(state != "", "XX").astype(str)

        df["cust"] = df["user"].astype(int).clip(0, 2999)

        # Sort chronologically per card so downstream sequence assembly and the
        # emitted ``time_full``/``ts`` are correctly ordered. (No time-delta token
        # step on the CPU path, so the inter-transaction gap is not computed.)
        if "time_full" not in df.columns:
            df["time_full"] = dt
        df = df.sort_values(["user", "card", "time_full"])

        return df.reset_index(drop=True)
