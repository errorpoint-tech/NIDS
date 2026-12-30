"""Configuration, deterministic seeding, and device utilities.

NOTE: PyTorch is imported lazily inside get_device() and set_seed() so that
data/preprocessing code and Phase 1 tests never import torch.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration relative to the project root."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root if not already absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """Create workspace directories declared under paths.*."""
    for key in ("raw_dir", "processed_dir", "models_dir", "runs_dir"):
        resolve_path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)


def get_device(preference: str = "auto"):
    """Select CUDA if requested/available, otherwise CPU (lazy-imports torch)."""
    import torch

    pref = preference.lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested in config.yaml, but no GPU is available.")
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device preference: {preference!r}")


def set_seed(seed: int, include_torch: bool = True) -> None:
    """Set Python, NumPy, and (optionally) PyTorch seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if include_torch:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
