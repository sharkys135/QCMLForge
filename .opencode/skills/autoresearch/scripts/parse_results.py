#!/usr/bin/env python3
"""
Parse AtomModel training log and extract best validation MAE.

Reads a run.log file, finds the epoch with the lowest sum of validation MAEs
(charge + dipole + quadrupole), and reports whether it beats the baseline.

Usage:
    python parse_results.py --log run.log
    python parse_results.py --log run.log --format tsv
    python parse_results.py --log run.log --baseline_charge 0.0031 --baseline_dipole 0.0019 --baseline_qpole 0.0026
"""

import argparse
import json
import re
import sys
from pathlib import Path


# Default baselines from 500-epoch full-dataset training (spec_type=3)
BASELINE_CHARGE = 0.0031
BASELINE_DIPOLE = 0.0019
BASELINE_QPOLE = 0.0026

# Regex matching AtomModel epoch output lines
EPOCH_PATTERN = re.compile(
    r"EPOCH:\s*(\d+).*MAE:\s*([0-9.]+)/([0-9.]+)\s+([0-9.]+)/([0-9.]+)\s+([0-9.]+)/([0-9.]+)"
)


def parse_log(log_path: Path) -> list[dict]:
    """
    Parse all epoch results from a training log.

    Parameters
    ----------
    log_path : Path
        Path to the training log file.

    Returns
    -------
    list[dict]
        List of dicts with keys: epoch, charge_train, charge_val,
        dipole_train, dipole_val, qpole_train, qpole_val, sum_val_mae
    """
    results = []
    text = log_path.read_text()
    for line in text.splitlines():
        m = EPOCH_PATTERN.search(line)
        if not m:
            continue
        epoch = int(m.group(1))
        charge_train = float(m.group(2))
        charge_val = float(m.group(3))
        dipole_train = float(m.group(4))
        dipole_val = float(m.group(5))
        qpole_train = float(m.group(6))
        qpole_val = float(m.group(7))
        results.append({
            "epoch": epoch,
            "charge_train": charge_train,
            "charge_val": charge_val,
            "dipole_train": dipole_train,
            "dipole_val": dipole_val,
            "qpole_train": qpole_train,
            "qpole_val": qpole_val,
            "sum_val_mae": charge_val + dipole_val + qpole_val,
        })
    return results


def find_best(results: list[dict]) -> dict | None:
    """
    Find the epoch with the lowest sum of validation MAEs.

    Parameters
    ----------
    results : list[dict]
        Parsed epoch results from parse_log().

    Returns
    -------
    dict or None
        Best epoch result, or None if no results found.
    """
    if not results:
        return None
    return min(results, key=lambda r: r["sum_val_mae"])


def beats_baseline(
    charge_val: float,
    dipole_val: float,
    qpole_val: float,
    baseline_charge: float = BASELINE_CHARGE,
    baseline_dipole: float = BASELINE_DIPOLE,
    baseline_qpole: float = BASELINE_QPOLE,
) -> bool:
    """
    Check if all three components beat their respective baselines.

    Parameters
    ----------
    charge_val : float
        Validation charge MAE.
    dipole_val : float
        Validation dipole MAE.
    qpole_val : float
        Validation quadrupole MAE.
    baseline_charge : float
        Baseline charge MAE threshold.
    baseline_dipole : float
        Baseline dipole MAE threshold.
    baseline_qpole : float
        Baseline quadrupole MAE threshold.

    Returns
    -------
    bool
        True if all three are strictly below baseline.
    """
    return (
        charge_val < baseline_charge
        and dipole_val < baseline_dipole
        and qpole_val < baseline_qpole
    )


def main():
    parser = argparse.ArgumentParser(
        description="Parse AtomModel training log and report best validation MAE"
    )
    parser.add_argument(
        "--log", type=str, required=True,
        help="Path to training log file (run.log)",
    )
    parser.add_argument(
        "--baseline_charge", type=float, default=BASELINE_CHARGE,
        help=f"Baseline charge MAE (default: {BASELINE_CHARGE})",
    )
    parser.add_argument(
        "--baseline_dipole", type=float, default=BASELINE_DIPOLE,
        help=f"Baseline dipole MAE (default: {BASELINE_DIPOLE})",
    )
    parser.add_argument(
        "--baseline_qpole", type=float, default=BASELINE_QPOLE,
        help=f"Baseline quadrupole MAE (default: {BASELINE_QPOLE})",
    )
    parser.add_argument(
        "--format", type=str, default="text", choices=["text", "tsv", "json"],
        help="Output format (default: text)",
    )
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        print(f"ERROR: Log file not found: {args.log}", file=sys.stderr)
        sys.exit(1)

    results = parse_log(log_path)
    if not results:
        print("ERROR: No epoch results found in log file", file=sys.stderr)
        sys.exit(1)

    best = find_best(results)
    if best is None:
        print("ERROR: Could not determine best epoch", file=sys.stderr)
        sys.exit(1)

    is_better = beats_baseline(
        best["charge_val"], best["dipole_val"], best["qpole_val"],
        args.baseline_charge, args.baseline_dipole, args.baseline_qpole,
    )
    baseline_sum = args.baseline_charge + args.baseline_dipole + args.baseline_qpole

    if args.format == "json":
        output = {
            "best_epoch": best["epoch"],
            "charge_val": best["charge_val"],
            "dipole_val": best["dipole_val"],
            "qpole_val": best["qpole_val"],
            "sum_val_mae": best["sum_val_mae"],
            "beats_baseline": is_better,
            "baseline_sum": baseline_sum,
            "total_epochs": len(results),
        }
        print(json.dumps(output, indent=2))

    elif args.format == "tsv":
        # Single-line TSV for easy appending to results.tsv
        print(
            f"{best['epoch']}\t"
            f"{best['charge_val']:.6f}\t"
            f"{best['dipole_val']:.6f}\t"
            f"{best['qpole_val']:.6f}\t"
            f"{best['sum_val_mae']:.6f}\t"
            f"{str(is_better).lower()}"
        )

    else:
        # Human-readable text
        print(f"Total epochs parsed: {len(results)}")
        print(f"Best epoch: {best['epoch']}")
        print()
        print(f"  Charge MAE (val):     {best['charge_val']:.6f}  (baseline: {args.baseline_charge})")
        print(f"  Dipole MAE (val):     {best['dipole_val']:.6f}  (baseline: {args.baseline_dipole})")
        print(f"  Quadrupole MAE (val): {best['qpole_val']:.6f}  (baseline: {args.baseline_qpole})")
        print(f"  Sum MAE (val):        {best['sum_val_mae']:.6f}  (baseline: {baseline_sum:.4f})")
        print()
        if is_better:
            print("  ✓ BEATS BASELINE (all three components improved)")
        else:
            # Show which components are worse
            worse = []
            if best["charge_val"] >= args.baseline_charge:
                worse.append("charge")
            if best["dipole_val"] >= args.baseline_dipole:
                worse.append("dipole")
            if best["qpole_val"] >= args.baseline_qpole:
                worse.append("quadrupole")
            if worse:
                print(f"  ✗ Does NOT beat baseline (worse on: {', '.join(worse)})")
            else:
                print(f"  ✗ Does NOT beat baseline (sum: {best['sum_val_mae']:.6f} vs {baseline_sum:.4f})")


if __name__ == "__main__":
    main()
