"""Phase 1 Preprocessing: su_attempted cleanup, MAD outlier filtering, OHE, MinMaxScaler.

Zero PyTorch imports. Every fitting operation runs strictly on the training split.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from src.config import ensure_dirs, load_config, resolve_path, set_seed
from src.data import (
    BINARY_COLUMNS,
    BINARY_TO_IDX,
    CLASS_ORDER,
    CLASS_TO_IDX,
    FEATURE_COLUMNS,
    NOMINAL_COLUMNS,
    NUMERIC_COLUMNS,
    class_counts,
    load_nsl_kdd,
    split_train_val,
)


def map_su_attempted(df: pd.DataFrame, enabled: bool = True) -> tuple[pd.DataFrame, int]:
    """Map su_attempted == 2 -> 0 (NSL-KDD anomaly in documented binary feature).

    Returns (new_df, num_rows_changed).
    """
    out = df.copy()
    if "su_attempted" not in out.columns:
        return out, 0
    vals = pd.to_numeric(out["su_attempted"], errors="raise")
    mask = vals == 2
    count = int(mask.sum())
    if enabled and count > 0:
        out.loc[mask, "su_attempted"] = 0
    return out, count if enabled else 0


def filter_outliers_mad(
    train_df: pd.DataFrame,
    class_col: str = "target_multi",
    numeric_cols: list[str] | None = None,
    mad_multiplier: float = 10.0,
    consistency_constant: float = 1.4826,
    max_removal_fraction: float = 0.05,
    enabled: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply per-class MAD outlier removal on numeric columns (training split only).

    Always reports both how many rows are FLAGGED and how many are ACTUALLY REMOVED
    per class, along with a clear explanation whenever 0 rows are removed.
    """
    cols = numeric_cols if numeric_cols is not None else NUMERIC_COLUMNS
    present_classes = [c for c in CLASS_ORDER if c in set(train_df[class_col].unique())]
    extra_classes = sorted(set(train_df[class_col].unique()) - set(present_classes))
    ordered_classes = present_classes + extra_classes

    keep_indices: list[Any] = []
    report: list[dict[str, Any]] = []

    for cls in ordered_classes:
        sub = train_df[train_df[class_col] == cls]
        n_total = len(sub)
        if n_total == 0:
            continue

        flagged_mask = np.zeros(n_total, dtype=bool)
        zero_mad_cols: list[str] = []
        checked_cols: list[str] = []

        for col in cols:
            x = sub[col].to_numpy(dtype=np.float64)
            med = float(np.median(x))
            abs_dev = np.abs(x - med)
            mad = float(np.median(abs_dev))
            if mad == 0.0:
                zero_mad_cols.append(col)
                continue
            checked_cols.append(col)
            threshold = mad_multiplier * consistency_constant * mad
            flagged_mask |= abs_dev > threshold

        n_flagged = int(flagged_mask.sum())
        flagged_frac = n_flagged / n_total

        if not enabled:
            n_removed = 0
            skipped = True
            reason = (
                f"Disabled by config (preprocess.enable_outlier_removal=false); "
                f"{n_flagged:,} row(s) ({flagged_frac:.2%}) would have been flagged."
            )
            keep_indices.extend(sub.index.tolist())
        elif n_flagged == 0:
            n_removed = 0
            skipped = False
            reason = (
                f"0 rows flagged: all values across {len(checked_cols)} non-zero-MAD column(s) "
                f"were within {mad_multiplier:g} * {consistency_constant} * MAD "
                f"({len(zero_mad_cols)} column(s) skipped due to MAD=0)."
            )
            keep_indices.extend(sub.index.tolist())
        elif flagged_frac > max_removal_fraction:
            n_removed = 0
            skipped = True
            reason = (
                f"Skipped {cls}: {n_flagged:,} row(s) flagged ({flagged_frac:.2%}) exceeds "
                f"the {max_removal_fraction:.2%} cap."
            )
            keep_indices.extend(sub.index.tolist())
        else:
            n_removed = n_flagged
            skipped = False
            reason = (
                f"Removed {n_removed:,} row(s) ({flagged_frac:.2%}) within "
                f"{max_removal_fraction:.2%} cap."
            )
            keep_indices.extend(sub.index[~flagged_mask].tolist())

        report.append(
            {
                "class": cls,
                "total_rows": int(n_total),
                "checked_cols": len(checked_cols),
                "zero_mad_cols_skipped": len(zero_mad_cols),
                "flagged_rows": n_flagged,
                "flagged_pct": round(flagged_frac * 100.0, 4),
                "removed_rows": int(n_removed),
                "removed_pct": round((n_removed / n_total) * 100.0, 4),
                "skipped": skipped,
                "reason": reason,
            }
        )

    filtered = train_df.loc[sorted(keep_indices)].reset_index(drop=True)
    return filtered, report


@dataclass
class NSLKDDPreprocessor:
    """Fit-on-train preprocessor producing [numeric_scaled | binary | onehot]."""

    map_su_attempted_2_to_0: bool = True
    scaler_min: float = 0.0
    scaler_max: float = 1.0
    clip_to_scaler_range: bool = True
    nominal_cols: list[str] = field(default_factory=lambda: list(NOMINAL_COLUMNS))
    binary_cols: list[str] = field(default_factory=lambda: list(BINARY_COLUMNS))
    numeric_cols: list[str] = field(default_factory=lambda: list(NUMERIC_COLUMNS))

    scaler: MinMaxScaler | None = None
    encoder: OneHotEncoder | None = None
    feature_names_: list[str] = field(default_factory=list)
    numeric_slice_: tuple[int, int] = (0, 0)
    binary_slice_: tuple[int, int] = (0, 0)
    onehot_slice_: tuple[int, int] = (0, 0)
    onehot_groups_: dict[str, tuple[int, int]] = field(default_factory=dict)
    n_features_out_: int = 0
    is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "NSLKDDPreprocessor":
        """Fit scaler and one-hot encoder strictly on the training DataFrame."""
        df, _ = map_su_attempted(train_df, enabled=self.map_su_attempted_2_to_0)

        self._validate_binary(df)

        self.scaler = MinMaxScaler(feature_range=(self.scaler_min, self.scaler_max))
        self.scaler.fit(df[self.numeric_cols].to_numpy(dtype=np.float64))

        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.encoder.fit(df[self.nominal_cols].astype(str))

        n_num = len(self.numeric_cols)
        n_bin = len(self.binary_cols)
        ohe_names = list(self.encoder.get_feature_names_out(self.nominal_cols))
        n_ohe = len(ohe_names)

        self.numeric_slice_ = (0, n_num)
        self.binary_slice_ = (n_num, n_num + n_bin)
        self.onehot_slice_ = (n_num + n_bin, n_num + n_bin + n_ohe)

        self.onehot_groups_ = {}
        cursor = n_num + n_bin
        for col, cats in zip(self.nominal_cols, self.encoder.categories_):
            width = len(cats)
            self.onehot_groups_[col] = (cursor, cursor + width)
            cursor += width

        self.feature_names_ = list(self.numeric_cols) + list(self.binary_cols) + ohe_names
        self.n_features_out_ = len(self.feature_names_)
        self.is_fitted_ = True
        return self

    def transform_with_stats(self, df: pd.DataFrame) -> tuple[np.ndarray, dict[str, int]]:
        """Transform DataFrame using already-fitted scaler & encoder, returning clipping stats."""
        if not self.is_fitted_ or self.scaler is None or self.encoder is None:
            raise RuntimeError("NSLKDDPreprocessor must be fitted before calling transform().")

        clean_df, _ = map_su_attempted(df, enabled=self.map_su_attempted_2_to_0)
        x_num = self.scaler.transform(clean_df[self.numeric_cols].to_numpy(dtype=np.float64))
        below_mask = x_num < self.scaler_min
        above_mask = x_num > self.scaler_max
        clipped_below = int(below_mask.sum())
        clipped_above = int(above_mask.sum())
        rows_clipped = int((below_mask | above_mask).any(axis=1).sum())
        if self.clip_to_scaler_range:
            x_num = np.clip(x_num, self.scaler_min, self.scaler_max)
        x_bin = clean_df[self.binary_cols].to_numpy(dtype=np.float64)
        x_ohe = self.encoder.transform(clean_df[self.nominal_cols].astype(str))
        stats = {
            "enabled": int(self.clip_to_scaler_range),
            "clipped_below": clipped_below if self.clip_to_scaler_range else 0,
            "clipped_above": clipped_above if self.clip_to_scaler_range else 0,
            "clipped_values": (clipped_below + clipped_above) if self.clip_to_scaler_range else 0,
            "clipped_rows": rows_clipped if self.clip_to_scaler_range else 0,
            "out_of_range_before_clip": clipped_below + clipped_above,
        }
        return np.hstack([x_num, x_bin, x_ohe]).astype(np.float32), stats

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform DataFrame using already-fitted scaler & one-hot encoder."""
        X, _ = self.transform_with_stats(df)
        return X

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        """Fit on train_df and return its transformed array."""
        return self.fit(train_df).transform(train_df)

    def _validate_binary(self, df: pd.DataFrame) -> None:
        """Ensure binary columns contain only {0, 1} after su_attempted mapping."""
        for col in self.binary_cols:
            unique_vals = set(pd.to_numeric(df[col], errors="raise").unique().tolist())
            invalid = unique_vals - {0, 1, 0.0, 1.0}
            if invalid:
                raise ValueError(
                    f"Binary column {col!r} contains non-binary value(s): {sorted(invalid)}."
                )

    def save(self, path: str | Path) -> Path:
        """Persist fitted preprocessor via joblib."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> "NSLKDDPreprocessor":
        """Load a persisted preprocessor via joblib."""
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected NSLKDDPreprocessor at {path}, got {type(obj).__name__}.")
        return obj

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable schema metadata."""
        return {
            "n_features_out": self.n_features_out_,
            "numeric_cols": self.numeric_cols,
            "binary_cols": self.binary_cols,
            "nominal_cols": self.nominal_cols,
            "numeric_slice": list(self.numeric_slice_),
            "binary_slice": list(self.binary_slice_),
            "onehot_slice": list(self.onehot_slice_),
            "onehot_groups": {k: list(v) for k, v in self.onehot_groups_.items()},
            "map_su_attempted_2_to_0": self.map_su_attempted_2_to_0,
            "scaler_range": [self.scaler_min, self.scaler_max],
            "clip_to_scaler_range": self.clip_to_scaler_range,
        }


def run_phase1(config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute Phase 1 end-to-end: load, verify, split, MAD filter, fit/save preprocessor."""
    cfg = load_config(config_path)
    ensure_dirs(cfg)
    seed = int(cfg["project"]["seeds"][0])
    set_seed(seed, include_torch=False)

    train_raw, test_raw = load_nsl_kdd(cfg)
    tr_split, val_split = split_train_val(
        train_raw,
        val_size=float(cfg["data"]["val_size"]),
        random_state=seed,
    )

    # Map su_attempted == 2 -> 0 (log exact counts per split)
    map_su = bool(cfg["preprocess"]["map_su_attempted_2_to_0"])
    tr_su, tr_su_mapped = map_su_attempted(tr_split, enabled=map_su)
    val_su, val_su_mapped = map_su_attempted(val_split, enabled=map_su)
    test_su, test_su_mapped = map_su_attempted(test_raw, enabled=map_su)

    # MAD outlier filtering on TRAINING split ONLY
    tr_filtered, outlier_report = filter_outliers_mad(
        tr_su,
        class_col="target_multi",
        numeric_cols=NUMERIC_COLUMNS,
        mad_multiplier=float(cfg["preprocess"]["mad_multiplier"]),
        consistency_constant=float(cfg["preprocess"]["mad_consistency_constant"]),
        max_removal_fraction=float(cfg["preprocess"]["max_outlier_removal_fraction"]),
        enabled=bool(cfg["preprocess"]["enable_outlier_removal"]),
    )

    # Fit preprocessor strictly on post-outlier-filter training data
    prep = NSLKDDPreprocessor(
        map_su_attempted_2_to_0=map_su,
        scaler_min=float(cfg["preprocess"]["scaler_min"]),
        scaler_max=float(cfg["preprocess"]["scaler_max"]),
        clip_to_scaler_range=bool(cfg["preprocess"].get("clip_to_scaler_range", True)),
    )
    prep.fit(tr_filtered)
    X_train, clip_train = prep.transform_with_stats(tr_filtered)
    X_val, clip_val = prep.transform_with_stats(val_su)
    X_test, clip_test = prep.transform_with_stats(test_su)

    y_train_multi = tr_filtered["target_multi"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_val_multi = val_su["target_multi"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_test_multi = test_su["target_multi"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    y_train_bin = tr_filtered["target_binary"].map(BINARY_TO_IDX).to_numpy(dtype=np.int64)
    y_val_bin = val_su["target_binary"].map(BINARY_TO_IDX).to_numpy(dtype=np.int64)
    y_test_bin = test_su["target_binary"].map(BINARY_TO_IDX).to_numpy(dtype=np.int64)

    # Save artifacts
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    prep_path = prep.save(models_dir / "preprocessor.joblib")

    npz_path = processed_dir / "nsl_kdd_splits.npz"
    np.savez_compressed(
        npz_path,
        X_train=X_train,
        y_train_multi=y_train_multi,
        y_train_bin=y_train_bin,
        X_val=X_val,
        y_val_multi=y_val_multi,
        y_val_bin=y_val_bin,
        X_test=X_test,
        y_test_multi=y_test_multi,
        y_test_bin=y_test_bin,
    )

    # Keep small raw KDDTest+ sample for Detect page inspection (no leakage)
    test_sample_rows = []
    for cls in CLASS_ORDER:
        sub = test_raw[test_raw["target_multi"] == cls].head(3)
        for _, row in sub.iterrows():
            rec = {c: row[c] for c in FEATURE_COLUMNS}
            rec["true_multi"] = str(row["target_multi"])
            rec["true_binary"] = str(row["target_binary"])
            rec["raw_label"] = str(row["raw_label"])
            test_sample_rows.append(rec)

    summary = {
        "seed": seed,
        "raw_counts": {
            "KDDTrain+": len(train_raw),
            "KDDTest+": len(test_raw),
        },
        "split_counts": {
            "train_before_outliers": len(tr_split),
            "train_after_outliers": len(tr_filtered),
            "val": len(val_split),
            "test": len(test_raw),
        },
        "class_distribution": {
            "KDDTrain+_full": class_counts(train_raw["target_multi"], CLASS_ORDER),
            "train_before_outliers": class_counts(tr_split["target_multi"], CLASS_ORDER),
            "train_after_outliers": class_counts(tr_filtered["target_multi"], CLASS_ORDER),
            "val": class_counts(val_split["target_multi"], CLASS_ORDER),
            "test": class_counts(test_raw["target_multi"], CLASS_ORDER),
        },
        "binary_distribution": {
            "train_after_outliers": class_counts(tr_filtered["target_binary"], ["Normal", "Abnormal"]),
            "val": class_counts(val_su["target_binary"], ["Normal", "Abnormal"]),
            "test": class_counts(test_su["target_binary"], ["Normal", "Abnormal"]),
        },
        "su_attempted_2_mapped_to_0": {
            "enabled": map_su,
            "train": tr_su_mapped,
            "val": val_su_mapped,
            "test": test_su_mapped,
        },
        "outlier_filtering": {
            "enabled": bool(cfg["preprocess"]["enable_outlier_removal"]),
            "mad_multiplier": float(cfg["preprocess"]["mad_multiplier"]),
            "consistency_constant": float(cfg["preprocess"]["mad_consistency_constant"]),
            "max_removal_fraction": float(cfg["preprocess"]["max_outlier_removal_fraction"]),
            "per_class": outlier_report,
        },
        "preprocessor": prep.to_metadata(),
        "shapes": {
            "X_train": list(X_train.shape),
            "X_val": list(X_val.shape),
            "X_test": list(X_test.shape),
        },
        "numeric_ranges": {
            "X_train_min": float(X_train.min()),
            "X_train_max": float(X_train.max()),
            "X_val_min": float(X_val.min()),
            "X_val_max": float(X_val.max()),
            "X_test_min": float(X_test.min()),
            "X_test_max": float(X_test.max()),
        },
        "clipping_stats": {
            "enabled": prep.clip_to_scaler_range,
            "range": [prep.scaler_min, prep.scaler_max],
            "train": clip_train,
            "val": clip_val,
            "test": clip_test,
        },
        "artifacts": {
            "preprocessor": str(prep_path),
            "splits_npz": str(npz_path),
        },
        "detect_test_samples": test_sample_rows,
    }

    summary_path = processed_dir / "phase1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    # Always invoke run_phase1 from canonical module name so joblib never pickles __main__.NSLKDDPreprocessor
    from src.preprocess import run_phase1 as _run_phase1

    summary = _run_phase1()
    print("=== PHASE 1 SUMMARY: NSL-KDD DATA & PREPROCESSING ===")
    print(f"Raw rows: KDDTrain+={summary['raw_counts']['KDDTrain+']:,}, KDDTest+={summary['raw_counts']['KDDTest+']:,}")
    sc = summary["split_counts"]
    print(
        f"Splits: train(before outliers)={sc['train_before_outliers']:,}, "
        f"train(after outliers)={sc['train_after_outliers']:,}, "
        f"val={sc['val']:,}, test={sc['test']:,}"
    )
    print(f"Transformed feature dim: {summary['preprocessor']['n_features_out']}")
    print(
        f"  numeric slice: {summary['preprocessor']['numeric_slice']}, "
        f"binary slice: {summary['preprocessor']['binary_slice']}, "
        f"onehot slice: {summary['preprocessor']['onehot_slice']}"
    )
    print(f"  onehot groups: {summary['preprocessor']['onehot_groups']}")
    print(f"su_attempted 2->0 mapped: {summary['su_attempted_2_mapped_to_0']}")
    print("\nClass distribution (5-class):")
    for split_name, counts in summary["class_distribution"].items():
        print(f"  {split_name:22s}: {counts}")
    print("\nBinary distribution:")
    for split_name, counts in summary["binary_distribution"].items():
        print(f"  {split_name:22s}: {counts}")
    print(
        f"\nMAD outlier report (enabled={summary['outlier_filtering']['enabled']}, "
        f"threshold={summary['outlier_filtering']['mad_multiplier']}*"
        f"{summary['outlier_filtering']['consistency_constant']}*MAD, "
        f"cap={summary['outlier_filtering']['max_removal_fraction']:.0%}):"
    )
    for row in summary["outlier_filtering"]["per_class"]:
        print(
            f"  {row['class']:7s} | total={row['total_rows']:6,d} | "
            f"checked_cols={row['checked_cols']:2d} | zero_mad_skipped={row['zero_mad_cols_skipped']:2d} | "
            f"flagged={row['flagged_rows']:5,d} ({row['flagged_pct']:5.2f}%) | "
            f"removed={row['removed_rows']:5,d} ({row['removed_pct']:5.2f}%) | {row['reason']}"
        )
    print(f"\nValue ranges: {summary['numeric_ranges']}")
    cs = summary["clipping_stats"]
    print(f"Clipping to {cs['range']} (enabled={cs['enabled']}):")
    for split_name in ("train", "val", "test"):
        st = cs[split_name]
        print(
            f"  {split_name:5s}: clipped_values={st['clipped_values']:,} "
            f"(below={st['clipped_below']:,}, above={st['clipped_above']:,}), "
            f"clipped_rows={st['clipped_rows']:,}"
        )
    print(f"Saved preprocessor: {summary['artifacts']['preprocessor']}")
    print(f"Saved splits:       {summary['artifacts']['splits_npz']}")


if __name__ == "__main__":
    main()
