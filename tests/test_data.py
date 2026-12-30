"""Tests for NSL-KDD schema, label mapping, and zero-torch Phase 1 guarantee."""

from __future__ import annotations

import sys

import pandas as pd
import pytest

from src.data import (
    ATTACK_MAP,
    BINARY_COLUMNS,
    CLASS_ORDER,
    FEATURE_COLUMNS,
    NOMINAL_COLUMNS,
    NUMERIC_COLUMNS,
    map_attack_labels,
)


def test_phase1_does_not_import_torch() -> None:
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, src.config, src.data; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"torch was imported by src.config/src.data: {proc.stderr}"


def test_nsl_kdd_feature_counts() -> None:
    assert len(NOMINAL_COLUMNS) == 3
    assert len(BINARY_COLUMNS) == 6
    assert len(NUMERIC_COLUMNS) == 32
    assert len(FEATURE_COLUMNS) == 41
    assert "difficulty" not in FEATURE_COLUMNS
    assert "label" not in FEATURE_COLUMNS


def test_attack_map_targets_valid_classes() -> None:
    assert set(ATTACK_MAP.values()) == set(CLASS_ORDER)


def test_unmapped_attack_fails_loudly() -> None:
    labels = pd.Series(["normal", "neptune", "brand_new_zero_day"])
    with pytest.raises(ValueError, match="brand_new_zero_day"):
        map_attack_labels(labels)


def test_attack_map_normalizes_whitespace_case_and_dot() -> None:
    labels = pd.Series([" Normal. ", "NEPTUNE.", "portsweep", "guess_passwd", "rootkit", "worm"])
    mapped = list(map_attack_labels(labels))
    assert mapped == ["Normal", "DoS", "Probe", "R2L", "U2R", "DoS"]
