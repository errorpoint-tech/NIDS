"""CLI entrypoint for reproducible, resumable NIDS training & evaluation.

Example:
  python -m src.cli --dataset nsl-kdd --task all --mode full --seeds 42,123,2023,7,99
  python -m src.cli --dataset nsl-kdd --task multiclass --mode quick --seeds 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.autoencoder import run_phase3
from src.began import run_phase2_for_task
from src.config import load_config
from src.preprocess import run_phase1
from src.train_eval import run_evaluation


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BEGAN-Enhanced NIDS (Park et al., 2023) CLI")
    parser.add_argument("--dataset", default="nsl-kdd", choices=["nsl-kdd"], help="Dataset name (default: nsl-kdd)")
    parser.add_argument("--task", default="all", choices=["binary", "multiclass", "all"], help="Classification task")
    parser.add_argument("--mode", default="full", choices=["quick", "full"], help="Run mode: quick (smoke) or full")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds, e.g. 42,123,2023,7,99")
    parser.add_argument("--force", action="store_true", help="Ignore resumable checkpoints and retrain")
    parser.add_argument("--run-id", default=None, help="Optional output run directory name under artifacts/runs/")
    parser.add_argument("--config", default=None, help="Optional path to config.yaml")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    tasks = ("multiclass", "binary") if args.task == "all" else (args.task,)

    seeds = None
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # Ensure Phase 1 splits and preprocessor exist
    processed_dir = Path(cfg["paths"]["processed_dir"])
    if not (processed_dir / "nsl_kdd_splits.npz").exists() or args.force:
        run_phase1(args.config)

    # Ensure Phase 2 BEGAN/SMOTE and Phase 3 AE artifacts exist (resumable)
    base_seed = int(cfg["project"]["seeds"][0])
    for t in tasks:
        if not (processed_dir / f"began_default_{t}_seed{base_seed}.npz").exists():
            run_phase2_for_task(task=t, cfg=cfg, mode=args.mode, seed=base_seed, force=args.force)
    ae_dir = Path(cfg["paths"]["models_dir"]) / "autoencoders" / "full"
    if not (ae_dir / "AE_shared_seed42.pt").exists():
        run_phase3(cfg=cfg, mode="full", seed=42, tasks=tasks, force=False)

    run_evaluation(
        cfg=cfg,
        tasks=tasks,
        mode=args.mode,
        seeds=seeds,
        force=args.force,
        run_id=args.run_id,
    )


if __name__ == "__main__":
    main()
