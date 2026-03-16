#!/usr/bin/env python3
"""
Calibrate per-epoch training time for AtomModel on current hardware.

Runs a short training pass and measures wall-clock time per epoch, then
recommends ds_max_size and n_epochs to hit a given time budget.

Usage:
    python calibrate_timing.py --data_dir ./data_dir --ds_max_size 100 --n_epochs 3
    python calibrate_timing.py --data_dir ./data_dir --ds_max_size 100 --n_epochs 3 --budget 600
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time


def run_calibration(
    data_dir: str,
    ds_max_size: int,
    n_epochs: int,
    spec_type_am: int = 3,
    seed: int = 0,
) -> tuple[float, int]:
    """
    Run a short training pass and return (total_wall_seconds, n_epochs_completed).

    Parameters
    ----------
    data_dir : str
        Path to dataset root directory.
    ds_max_size : int
        Number of dataset samples to load.
    n_epochs : int
        Number of epochs to run.
    spec_type_am : int
        Dataset spec type (default 3 for MBIS multipoles).
    seed : int
        Random seed.

    Returns
    -------
    tuple[float, int]
        (wall_time_seconds, epochs_completed)
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "calibrate.pt")
        cmd = [
            sys.executable, "train_models.py",
            "--train_am", "AtomModel",
            "--am_model_path", model_path,
            "--data_dir", data_dir,
            "--spec_type_am", str(spec_type_am),
            "--random_seed", str(seed),
            "--n_epochs_atom", str(n_epochs),
            "--ds_max_size", str(ds_max_size),
        ]

        epoch_pattern = re.compile(
            r"EPOCH:\s*(\d+).*MAE:"
        )

        start = time.time()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,  # 30 min hard cap
        )
        elapsed = time.time() - start

        # Count completed epochs from output
        output = proc.stdout + proc.stderr
        epochs_found = set()
        for line in output.splitlines():
            m = epoch_pattern.search(line)
            if m:
                epochs_found.add(int(m.group(1)))

        epochs_completed = len(epochs_found)
        if epochs_completed == 0:
            print("WARNING: No epoch output detected. Training may have failed.", file=sys.stderr)
            print("--- stdout ---", file=sys.stderr)
            print(proc.stdout[-2000:] if len(proc.stdout) > 2000 else proc.stdout, file=sys.stderr)
            print("--- stderr ---", file=sys.stderr)
            print(proc.stderr[-2000:] if len(proc.stderr) > 2000 else proc.stderr, file=sys.stderr)

        return elapsed, epochs_completed


def recommend(
    wall_seconds: float,
    epochs_completed: int,
    ds_max_size_used: int,
    budget_seconds: float = 300.0,
) -> dict:
    """
    Given calibration results, recommend ds_max_size and n_epochs for the budget.

    Parameters
    ----------
    wall_seconds : float
        Total wall time of calibration run.
    epochs_completed : int
        Number of epochs completed in calibration.
    ds_max_size_used : int
        Dataset size used for calibration.
    budget_seconds : float
        Target wall time budget per experiment (default 300s = 5 min).

    Returns
    -------
    dict
        Keys: per_epoch_seconds, recommended_ds_max_size, recommended_n_epochs,
              estimated_total_seconds
    """
    if epochs_completed == 0:
        return {
            "per_epoch_seconds": float("nan"),
            "recommended_ds_max_size": ds_max_size_used,
            "recommended_n_epochs": 5,
            "estimated_total_seconds": float("nan"),
            "error": "No epochs completed — cannot estimate timing",
        }

    per_epoch = wall_seconds / epochs_completed

    # Scaling assumptions:
    # - Time scales roughly linearly with ds_max_size (batch processing)
    # - We want ~20 epochs minimum for meaningful training signal
    # - We want at least 50 samples for meaningful validation

    # Try keeping ds_max_size fixed and adjusting n_epochs
    target_epochs = int(budget_seconds / per_epoch)
    target_epochs = max(5, min(target_epochs, 100))  # clamp [5, 100]

    # If even 5 epochs exceed budget, reduce ds_max_size
    if per_epoch * 5 > budget_seconds:
        # Scale down proportionally
        scale_factor = budget_seconds / (per_epoch * 10)  # target 10 epochs
        new_ds_max_size = max(50, int(ds_max_size_used * scale_factor))
        return {
            "per_epoch_seconds": per_epoch,
            "recommended_ds_max_size": new_ds_max_size,
            "recommended_n_epochs": 10,
            "estimated_total_seconds": per_epoch * scale_factor * 10,
            "note": f"ds_max_size reduced from {ds_max_size_used} to {new_ds_max_size} to fit budget",
        }

    return {
        "per_epoch_seconds": per_epoch,
        "recommended_ds_max_size": ds_max_size_used,
        "recommended_n_epochs": target_epochs,
        "estimated_total_seconds": per_epoch * target_epochs,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate per-epoch training time for AtomModel"
    )
    parser.add_argument(
        "--data_dir", type=str, default="./data_dir",
        help="Path to dataset root (default: ./data_dir)",
    )
    parser.add_argument(
        "--ds_max_size", type=int, default=100,
        help="Dataset size for calibration run (default: 100)",
    )
    parser.add_argument(
        "--n_epochs", type=int, default=3,
        help="Number of epochs for calibration (default: 3)",
    )
    parser.add_argument(
        "--spec_type_am", type=int, default=3,
        help="Dataset spec type (default: 3)",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed (default: 0)",
    )
    parser.add_argument(
        "--budget", type=float, default=300.0,
        help="Target experiment time budget in seconds (default: 300 = 5 min)",
    )
    args = parser.parse_args()

    print(f"Calibrating: ds_max_size={args.ds_max_size}, n_epochs={args.n_epochs}")
    print(f"Data dir: {args.data_dir}")
    print(f"Budget: {args.budget}s ({args.budget / 60:.1f} min)")
    print()

    wall, epochs = run_calibration(
        data_dir=args.data_dir,
        ds_max_size=args.ds_max_size,
        n_epochs=args.n_epochs,
        spec_type_am=args.spec_type_am,
        seed=args.seed,
    )

    print(f"Calibration complete:")
    print(f"  Wall time: {wall:.1f}s ({wall / 60:.1f} min)")
    print(f"  Epochs completed: {epochs}")
    if epochs > 0:
        print(f"  Per-epoch: {wall / epochs:.1f}s")
    print()

    rec = recommend(
        wall_seconds=wall,
        epochs_completed=epochs,
        ds_max_size_used=args.ds_max_size,
        budget_seconds=args.budget,
    )

    print("Recommendation:")
    for k, v in rec.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.2f}")
        else:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
