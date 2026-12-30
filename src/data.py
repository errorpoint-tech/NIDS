"""NSL-KDD schema, download, strict attack mapping, and train/val split.

Zero PyTorch imports.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import resolve_path

# 41 NSL-KDD feature columns + label + difficulty = 43 columns
FEATURE_COLUMNS: list[str] = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

RAW_COLUMNS: list[str] = FEATURE_COLUMNS + ["label", "difficulty"]

NOMINAL_COLUMNS: list[str] = ["protocol_type", "service", "flag"]
BINARY_COLUMNS: list[str] = [
    "land",
    "logged_in",
    "root_shell",
    "su_attempted",
    "is_host_login",
    "is_guest_login",
]
NUMERIC_COLUMNS: list[str] = [
    c for c in FEATURE_COLUMNS if c not in NOMINAL_COLUMNS and c not in BINARY_COLUMNS
]

assert len(NOMINAL_COLUMNS) == 3
assert len(BINARY_COLUMNS) == 6
assert len(NUMERIC_COLUMNS) == 32
assert len(FEATURE_COLUMNS) == 41

CLASS_ORDER: list[str] = ["Normal", "DoS", "Probe", "R2L", "U2R"]
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_ORDER)}
BINARY_ORDER: list[str] = ["Normal", "Abnormal"]
BINARY_TO_IDX: dict[str, int] = {"Normal": 0, "Abnormal": 1}

# Complete NSL-KDD fine-grained label -> 5-class mapping (KDDTrain+ and KDDTest+)
ATTACK_MAP: dict[str, str] = {
    "normal": "Normal",
    # DoS
    "apache2": "DoS",
    "back": "DoS",
    "land": "DoS",
    "mailbomb": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "processtable": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "udpstorm": "DoS",
    "worm": "DoS",
    # Probe
    "ipsweep": "Probe",
    "mscan": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "saint": "Probe",
    "satan": "Probe",
    # R2L
    "ftp_write": "R2L",
    "guess_passwd": "R2L",
    "httptunnel": "R2L",
    "imap": "R2L",
    "multihop": "R2L",
    "named": "R2L",
    "phf": "R2L",
    "sendmail": "R2L",
    "snmpgetattack": "R2L",
    "snmpguess": "R2L",
    "spy": "R2L",
    "warezclient": "R2L",
    "warezmaster": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    # U2R
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "perl": "U2R",
    "ps": "U2R",
    "rootkit": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
}


def download_file(urls: list[str], dest: Path, timeout: int = 60) -> Path:
    """Download a file from the first working mirror URL.

    Never fabricates fake data; raises RuntimeError with manual instructions if all fail.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nids-began/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if not data:
                errors.append(f"{url}: empty response")
                continue
            dest.write_bytes(data)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url}: {exc}")

    detail = "\n  - ".join(errors)
    raise RuntimeError(
        f"Failed to download {dest.name} from all configured mirrors:\n  - {detail}\n\n"
        f"Please download {dest.name} manually and place it at:\n  {dest}\n"
        "Fake data will NOT be substituted."
    )


def ensure_nsl_kdd_files(cfg: dict[str, Any]) -> tuple[Path, Path]:
    """Return local paths for KDDTrain+.txt and KDDTest+.txt, downloading if absent."""
    train_path = resolve_path(cfg["paths"]["train_file"])
    test_path = resolve_path(cfg["paths"]["test_file"])

    if not train_path.exists():
        download_file(cfg["data"]["download_urls"]["train"], train_path)
    if not test_path.exists():
        download_file(cfg["data"]["download_urls"]["test"], test_path)

    return train_path, test_path


def map_attack_labels(labels: pd.Series) -> pd.Series:
    """Strictly map raw NSL-KDD attack names to {Normal, DoS, Probe, R2L, U2R}.

    Raises ValueError loudly if any label is unmapped.
    """
    normalized = labels.astype(str).str.strip().str.lower().str.rstrip(".")
    unknown = sorted(set(normalized.unique()) - set(ATTACK_MAP.keys()))
    if unknown:
        raise ValueError(
            f"Unmapped NSL-KDD attack label(s) encountered: {unknown}. "
            "Add them explicitly to ATTACK_MAP in src/data.py."
        )
    return normalized.map(ATTACK_MAP)


def load_nsl_kdd_split(path: str | Path, expected_rows: int | None = None) -> pd.DataFrame:
    """Load one NSL-KDD file, verify schema & row count, drop difficulty, map labels."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"NSL-KDD file not found at {file_path}. "
            "Place KDDTrain+.txt / KDDTest+.txt under data/raw/."
        )

    df = pd.read_csv(file_path, header=None, names=RAW_COLUMNS)
    if df.shape[1] != 43:
        raise ValueError(f"Expected 43 columns in {file_path}, got {df.shape[1]}.")

    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(
            f"Row count mismatch for {file_path.name}: expected {expected_rows:,}, got {len(df):,}."
        )

    # Drop difficulty column explicitly so it can never leak into features
    df = df.drop(columns=["difficulty"])

    # Clean nominal strings
    for col in NOMINAL_COLUMNS:
        df[col] = df[col].astype(str).str.strip()

    # Validate binary & numeric columns can be read numerically
    for col in BINARY_COLUMNS + NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")

    df["raw_label"] = df["label"].astype(str).str.strip().str.lower().str.rstrip(".")
    df["target_multi"] = map_attack_labels(df["label"])
    df["target_binary"] = np.where(df["target_multi"] == "Normal", "Normal", "Abnormal")
    return df


def load_nsl_kdd(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ensure raw files exist and load KDDTrain+ and KDDTest+ with verified counts."""
    train_path, test_path = ensure_nsl_kdd_files(cfg)
    train_df = load_nsl_kdd_split(train_path, expected_rows=cfg["data"]["expected_train_rows"])
    test_df = load_nsl_kdd_split(test_path, expected_rows=cfg["data"]["expected_test_rows"])
    return train_df, test_df


def split_train_val(
    train_df: pd.DataFrame,
    val_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified hold-out split of KDDTrain+ into train and validation sets."""
    tr_df, val_df = train_test_split(
        train_df,
        test_size=val_size,
        random_state=random_state,
        stratify=train_df["target_multi"],
    )
    return tr_df.reset_index(drop=True), val_df.reset_index(drop=True)


def class_counts(series: pd.Series, order: list[str] | None = None) -> dict[str, int]:
    """Return ordered class counts dict."""
    vc = series.value_counts()
    if order is not None:
        return {cls: int(vc.get(cls, 0)) for cls in order}
    return {str(k): int(v) for k, v in vc.items()}
