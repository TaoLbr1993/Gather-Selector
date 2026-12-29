"""Predict without reference access and score in a separate process."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

from .chem import reaction_key
from .core import METHODS, select


def read_rows(path, *, blind=False):
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if blind and reader.fieldnames != ["case_id", "input"]:
            raise ValueError("Prediction requires exactly case_id,input. Do not pass answers.")
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path}: missing or duplicate columns")
        for row in reader:
            case = row.get("case_id")
            if not case or case in data or None in row or None in row.values():
                raise ValueError(f"{path}: duplicate ID or malformed row {reader.line_num}")
            if blind:
                reaction_key(row["input"])
            data[case] = row
    if not data:
        raise ValueError(f"Empty CSV: {path}")
    return data


def predictions(pool, methods):
    result = {}
    for method in methods:
        winner = select(pool, method)
        result[method] = winner.rxn if winner else "ABSTAIN"
    return result


def write_predictions(path, pools, methods):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", *methods, "candidates"])
        writer.writeheader()
        for case, pool in pools.items():
            writer.writerow(dict(case_id=case, **predictions(pool, methods),
                                 candidates=json.dumps([c.rxn for c in pool])))


def score(answers, predicted):
    if answers.keys() != predicted.keys():
        raise ValueError("Answer and prediction IDs must match exactly")
    header = next(iter(predicted.values()))
    methods = [m for m in (*METHODS, "prediction") if m in header]
    if not methods:
        raise ValueError("No supported prediction columns")
    stats = {m: {"hits": 0, "abstentions": 0, "invalid": 0} for m in methods}
    covered = 0
    for case, row in predicted.items():
        ref = reaction_key(answers[case]["reference"])
        if "candidates" in row:
            covered += any(reaction_key(r) == ref for r in json.loads(row["candidates"]))
        for m, result in stats.items():
            guess = row[m]
            if guess == "ABSTAIN":
                result["abstentions"] += 1
                continue
            try:
                result["hits"] += int(reaction_key(guess) == ref)
            except (ValueError, RuntimeError):
                result["invalid"] += 1
    n = len(answers)
    for result in stats.values():
        result["recovery_pct"] = round(100 * result["hits"] / n, 2)
    summary = dict(n=n, methods=stats)
    if "candidates" in header:
        summary["pool_covered"] = covered
        summary["pool_coverage_pct"] = round(100 * covered / n, 2)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ["repair", "predict"]:
        cmd = sub.add_parser(command)
        if command == "repair":
            cmd.add_argument("rxn", help="Quoted reactants>>products SMILES")
        else:
            cmd.add_argument("--input", type=Path, required=True)
            cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--method", choices=(*METHODS, "all"), default="v2")
        cmd.add_argument("--model-dir", type=Path, help="Local forward/ and retro/ subdirectories")
        cmd.add_argument("--threads", type=int, default=4)
    cmd = sub.add_parser("score")
    cmd.add_argument("--answers", type=Path, required=True)
    cmd.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        result = score(read_rows(args.answers), read_rows(args.predictions))
        print(json.dumps(result, indent=2))
        return
    if args.threads <= 0:
        parser.error("--threads must be positive")
    if args.command == "repair":
        reaction_key(args.rxn)
        inputs = {"single": args.rxn}
    else:
        if args.out.exists():
            parser.error(f"Output already exists: {args.out}")
        inputs = {k: v["input"] for k, v in read_rows(args.input, blind=True).items()}
    from .inference import infer
    methods = METHODS if args.method == "all" else (args.method,)
    pools = infer(inputs, methods, args.model_dir, args.threads)
    if args.command == "repair":
        pool = pools["single"]
        print(json.dumps(dict(predictions=predictions(pool, methods),
                              candidates=[asdict(c) for c in pool]), indent=2))
    else:
        write_predictions(args.out, pools, methods)


if __name__ == "__main__":
    main()
