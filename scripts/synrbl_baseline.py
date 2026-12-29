"""Run SynRBL as an optional, independent reaction-repair baseline.

Use a separate Python environment with synrbl==1.0.5. Run from the repo root:
    python scripts/synrbl_baseline.py --input blind.csv --out predictions.csv

Only the raw reaction is passed to the balancer. Its 'solved' flag describes
balancing, not recovery of a particular reaction. Keep any nonempty reaction
even if unchanged or unsolved. A failed or empty prediction is ABSTAIN.
"""

import argparse
import csv
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import sys


def load_balancer():
    """Load optional dependencies only when actually running this baseline."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        if version("synrbl") != "1.0.5":
            raise RuntimeError("This baseline requires synrbl==1.0.5.")
        from synrbl import Balancer
    except (PackageNotFoundError, ImportError) as exc:
        raise RuntimeError(
            "Install synrbl==1.0.5 and its dependencies in a separate environment."
        ) from exc
    return Balancer


def read_cases(path):
    """Reject duplicate IDs and extra columns, including reference answers."""
    cases = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["case_id", "input"]:
            raise ValueError("Expected exactly two CSV columns: case_id,input")
        for row in reader:
            if len(row) != 2 or not row[0].strip():
                raise ValueError(f"Invalid record on line {reader.line_num}.")
            case_id, raw = row
            if case_id in cases:
                raise ValueError(f"Duplicate case_id on line {reader.line_num}.")
            cases[case_id] = raw
    if not cases:
        raise ValueError("The input CSV contains no cases.")
    return cases


def predict(cases, balancer_class):
    """Run one reaction per call without access to any GS candidates or scores."""
    balancer = None
    for case_id, raw in cases.items():
        if balancer is None:
            # Missing dependencies or model initialization errors are fatal.
            balancer = balancer_class(n_jobs=1)
        try:
            result, = balancer.rebalance(raw, output_dict=True)
            reaction = str(result.get("reaction") or "")
        except Exception as exc:
            print(f"{case_id}: {type(exc).__name__}; abstaining.", file=sys.stderr)
            balancer = None
            reaction = ""
        yield case_id, reaction if reaction.strip() else "ABSTAIN"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Blind CSV: case_id,input")
    parser.add_argument("--out", type=Path, required=True, help="New CSV: case_id,prediction")
    args = parser.parse_args()
    try:
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {args.out}")
        cases = read_cases(args.input)
        results = list(predict(cases, load_balancer()))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive create also protects against a concurrent writer.
        with args.out.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case_id", "prediction"])
            writer.writerows(results)
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
