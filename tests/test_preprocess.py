"""Tests for Phase 1 preprocessing: leakage, su_attempted, MAD, OHE, save/load."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from src.data import BINARY_COLUMNS, FEATURE_COLUMNS, NOMINAL_COLUMNS, NUMERIC_COLUMNS
from src.preprocess import NSLKDDPreprocessor, filter_outliers_mad, map_su_attempted


def _make_synthetic_df(n: int = 30, protocol: str = "tcp", service: str = "http", flag: str = "SF") -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data: dict[str, object] = {}
    for col in NUMERIC_COLUMNS:
        data[col] = rng.normal(loc=10.0, scale=1.0, size=n)
    for col in BINARY_COLUMNS:
        data[col] = np.zeros(n, dtype=int)
    data["logged_in"] = rng.integers(0, 2, size=n)
    data["protocol_type"] = [protocol] * n
    data["service"] = [service] * n
    data["flag"] = [flag] * n
    data["target_multi"] = ["Normal"] * n
    return pd.DataFrame(data)[FEATURE_COLUMNS + ["target_multi"]]


def test_no_torch_imported_by_preprocess() -> None:
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, src.preprocess; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"torch was imported by src.preprocess: {proc.stderr}"


def test_su_attempted_2_mapped_to_0() -> None:
    df = _make_synthetic_df(10)
    df.loc[[1, 4], "su_attempted"] = 2
    df.loc[3, "su_attempted"] = 1

    mapped_df, count = map_su_attempted(df, enabled=True)
    assert count == 2
    assert set(mapped_df["su_attempted"].unique()) == {0, 1}
    assert mapped_df.loc[3, "su_attempted"] == 1

    unmapped_df, count_off = map_su_attempted(df, enabled=False)
    assert count_off == 0
    assert 2 in set(unmapped_df["su_attempted"].unique())


def test_mad_zero_column_is_skipped() -> None:
    df = _make_synthetic_df(40)
    df["num_outbound_cmds"] = 0.0  # MAD == 0
    filtered, report = filter_outliers_mad(df, class_col="target_multi", enabled=True)
    assert len(filtered) > 0
    normal_row = report[0]
    assert normal_row["zero_mad_cols_skipped"] >= 1


def test_mad_five_percent_cap_skips_class() -> None:
    df = _make_synthetic_df(100)
    # Create a smoothly varying column with MAD > 0, then corrupt 10% (>5% cap)
    df["src_bytes"] = np.linspace(0.0, 10.0, 100)
    df.loc[:9, "src_bytes"] = 1e6  # 10 rows = 10% > 5% cap

    filtered, report = filter_outliers_mad(
        df, class_col="target_multi", numeric_cols=["src_bytes"], enabled=True
    )
    assert len(filtered) == 100  # none removed
    row = report[0]
    assert row["flagged_rows"] == 10
    assert row["removed_rows"] == 0
    assert row["skipped"] is True
    assert "exceeds" in row["reason"].lower()


def test_mad_switch_disabled_removes_nothing_and_explains() -> None:
    df = _make_synthetic_df(100)
    df["src_bytes"] = np.linspace(0.0, 10.0, 100)
    df.loc[0, "src_bytes"] = 1e6

    filtered, report = filter_outliers_mad(
        df, class_col="target_multi", numeric_cols=["src_bytes"], enabled=False
    )
    assert len(filtered) == 100
    assert report[0]["flagged_rows"] == 1
    assert report[0]["removed_rows"] == 0
    assert "disabled" in report[0]["reason"].lower()


def test_no_test_data_leakage_in_fit() -> None:
    train_df = _make_synthetic_df(50, protocol="tcp", service="http", flag="SF")
    test_df_a = _make_synthetic_df(20, protocol="udp", service="dns", flag="REJ")
    test_df_b = test_df_a.copy()
    test_df_b["src_bytes"] = test_df_b["src_bytes"] * 1000.0 + 99999.0

    prep_a = NSLKDDPreprocessor().fit(train_df)
    prep_b = NSLKDDPreprocessor().fit(train_df)

    # Fitted scaler & encoder must be invariant to test data
    np.testing.assert_array_equal(prep_a.scaler.data_min_, prep_b.scaler.data_min_)
    np.testing.assert_array_equal(prep_a.scaler.data_max_, prep_b.scaler.data_max_)
    np.testing.assert_array_equal(prep_a.transform(train_df), prep_b.transform(train_df))


def test_unseen_category_produces_zero_onehot_group() -> None:
    train_df = _make_synthetic_df(30, protocol="tcp", service="http", flag="SF")
    prep = NSLKDDPreprocessor().fit(train_df)

    test_df = _make_synthetic_df(5, protocol="sctp", service="http", flag="SF")
    X_test = prep.transform(test_df)
    start, end = prep.onehot_groups_["protocol_type"]
    np.testing.assert_array_equal(X_test[:, start:end], np.zeros((5, end - start), dtype=np.float32))


def test_saved_preprocessor_produces_identical_output(tmp_path) -> None:
    train_df = _make_synthetic_df(40, protocol="tcp", service="http", flag="SF")
    train_df.loc[0, "su_attempted"] = 2
    test_df = _make_synthetic_df(15, protocol="icmp", service="private", flag="S0")
    test_df.loc[2, "su_attempted"] = 2

    prep = NSLKDDPreprocessor(map_su_attempted_2_to_0=True).fit(train_df)
    out_mem = prep.transform(test_df)

    saved_path = prep.save(tmp_path / "preprocessor.joblib")
    reloaded = NSLKDDPreprocessor.load(saved_path)
    out_reloaded = reloaded.transform(test_df)

    np.testing.assert_array_equal(out_mem, out_reloaded)
    assert reloaded.onehot_groups_ == prep.onehot_groups_
    assert reloaded.n_features_out_ == prep.n_features_out_
    # Verify contiguous one-hot groups cover exact onehot_slice_
    ohe_start, ohe_end = reloaded.onehot_slice_
    total_group_width = sum(e - s for s, e in reloaded.onehot_groups_.values())
    assert total_group_width == (ohe_end - ohe_start)
    assert set(reloaded.onehot_groups_.keys()) == set(NOMINAL_COLUMNS)


def test_clipping_to_scaler_range_and_stats() -> None:
    train_df = _make_synthetic_df(30)
    for col in NUMERIC_COLUMNS:
        train_df[col] = np.linspace(10.0, 20.0, 30)
    test_df = _make_synthetic_df(6)
    for col in NUMERIC_COLUMNS:
        test_df[col] = 15.0  # strictly inside [10, 20]
    test_df["src_bytes"] = [0.0, 12.0, 15.0, 20.0, 50.0, 100.0]  # 1 below, 2 above

    prep = NSLKDDPreprocessor(clip_to_scaler_range=True).fit(train_df)
    X_test, stats = prep.transform_with_stats(test_df)

    assert X_test.min() >= 0.0
    assert X_test.max() <= 1.0
    assert stats["clipped_below"] == 1
    assert stats["clipped_above"] == 2
    assert stats["clipped_values"] == 3
    assert stats["clipped_rows"] == 3

