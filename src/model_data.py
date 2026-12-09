"""Read the model table into pandas, split by time, and build model inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import project_path
from src.db import connect, query_df, safe_identifier

META = ["txn_id", "step", "day", "txn_type", "amount", "drains_account", "dest_is_new",
        "legacy_flag", "is_fraud", "split"]
SPLITS = ("train", "valid", "test", "shifted")


def warehouse_path(cfg: dict, sample: bool):
    data = cfg["data"]
    return project_path(data["sample_dir"]) / "warehouse.duckdb" if sample else project_path(data["warehouse"])


def load_frame(cfg: dict, sample: bool = False, with_leaky: bool = True) -> pd.DataFrame:
    """Model features, metadata and (optionally) the post-transaction columns
    for the leakage demonstration. Ordered by time."""
    table = safe_identifier(cfg["features"]["model_table"])
    features = cfg["features"]["model_features"]
    cols = list(dict.fromkeys(META + features))
    select = ", ".join(f"m.{c}" for c in cols)
    join = ""
    if with_leaky:
        leaky = cfg["models"]["leaky_columns"]
        select += ", " + ", ".join(f"a.{c}" for c in leaky)
        join = "JOIN audit_fields AS a USING (txn_id)"
    con = connect(warehouse_path(cfg, sample), read_only=True)
    try:
        frame = query_df(con, f"SELECT {select} FROM {table} AS m {join} ORDER BY m.step, m.txn_id")
    finally:
        con.close()
    return frame


def split_frames(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {s: frame[frame["split"] == s].reset_index(drop=True) for s in SPLITS if (frame["split"] == s).any()}


def to_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Numeric float matrix; missing values stay as NaN (LightGBM handles them)."""
    return df[columns].apply(pd.to_numeric, errors="coerce").astype(float)


def labels(df: pd.DataFrame) -> np.ndarray:
    return df["is_fraud"].to_numpy(dtype=int)
