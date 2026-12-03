"""NSL-KDD loading and preprocessing.

Pipeline (fit on benign training flows only, see build_preprocessor):
  categorical (protocol_type, service, flag) -> one-hot, unknown categories -> all zeros
  heavy-tailed counts (bytes, durations, counters) -> log1p -> min-max to [0, 1]
  rates and binary flags (already 0..1)        -> min-max (no-op-ish, keeps scale consistent)
  num_outbound_cmds                             -> dropped (constant 0 in the data)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "nsl-kdd"

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
COLUMNS = FEATURES + ["label", "difficulty"]

CATEGORICAL = ["protocol_type", "service", "flag"]
DROPPED = ["num_outbound_cmds"]
# Unbounded counts with long tails: log1p first so a 1 GB transfer doesn't flatten everything else.
LOG_SCALED = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "num_compromised", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "count", "srv_count", "dst_host_count",
    "dst_host_srv_count",
]
LINEAR = [c for c in FEATURES if c not in CATEGORICAL + DROPPED + LOG_SCALED]

# Standard grouping of NSL-KDD attack names into the 4 classic categories (for evaluation only).
CATEGORY = {
    "normal": "normal",
    **dict.fromkeys(["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
                     "mailbomb", "processtable", "udpstorm"], "DoS"),
    **dict.fromkeys(["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"], "Probe"),
    **dict.fromkeys(["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
                     "warezclient", "warezmaster", "named", "sendmail", "snmpgetattack",
                     "snmpguess", "worm", "xlock", "xsnoop", "httptunnel"], "R2L"),
    **dict.fromkeys(["buffer_overflow", "loadmodule", "perl", "rootkit", "ps", "sqlattack",
                     "xterm"], "U2R"),
}


def load(name: str) -> pd.DataFrame:
    """Load KDDTrain+.txt / KDDTest+.txt with named columns and helper label columns."""
    df = pd.read_csv(DATA_DIR / name, header=None, names=COLUMNS)
    df["is_attack"] = (df["label"] != "normal").astype(int)
    df["category"] = df["label"].map(CATEGORY)
    if df["category"].isna().any():
        missing = sorted(df.loc[df["category"].isna(), "label"].unique())
        raise ValueError(f"labels without a category mapping: {missing}")
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                              ("scale", MinMaxScaler())]), LOG_SCALED),
            ("lin", MinMaxScaler(), LINEAR),
        ],
        remainder="drop",  # drops num_outbound_cmds and the label columns
        verbose_feature_names_out=True,
    )


def transform(pre: ColumnTransformer, df: pd.DataFrame) -> np.ndarray:
    return pre.transform(df[FEATURES]).astype(np.float32)
