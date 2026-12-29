"""Rebuild GS evaluation CSVs locally from indexed rows in FREA-corpus test.csv.

Python standard library only. The three *.inputs.csv files are the only
model inputs. Keep the *.answers.csv files and *.index.csv files out of inference.
"""
import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    "https://huggingface.co/datasets/FREA-benchmark/FREA-corpus/resolve/"
    "e20326e8804ab6d5c7d42184e2da84051cd6a89e/test.csv"
)
TEST_SHA256 = "0f9b6a74ba5ed5fcdc35212227ead8291d02f975383aba9f8065d9ebcd15fcb4"
# Frozen counts and SHA-256 values for the public (non-SMILES) indexes.
PANELS = {
    "anomachem249": (249, 246, "b7646ff4963e887c905f24520ea94b8b217e8d9c3f74e93c34f177ae3d88674f"),
    "frea1000": (1000, 1000, "bd8e211e52936f69e05d2c479e5278cfe076078eed93baad9278885d8f3ea5c0"),
    "frea_paired1000": (1000, 200, "122d8c3ddbc278f310c2c2995706de47a52f670e0805ef8a1b4a79c60f345c49"),
}
SIDE = {"RA": 0, "RR": 0, "NC": 0, "FT": 1, "ET": 1, "FT;ET": 1}


def read_indexes():
    panels = {}
    seen_cases, seen_inputs, seen_parents = set(), set(), set()
    for name, (size, n_parents, expected) in PANELS.items():
        path = ROOT / "data" / (name + ".index.csv")
        # Text checkout may convert LF to CRLF on Windows.
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"{path}: index checksum mismatch")
        with path.open(encoding="utf-8", newline="") as stream:
            rows = [(r["case_id"], int(r["input_line"]), int(r["parent_line"]))
                    for r in csv.DictReader(stream)]
        parents = {p for _, _, p in rows}
        if len(rows) != size or len(parents) != n_parents or parents & seen_parents:
            raise ValueError(f"{name}: unexpected sample count or overlapping parents")
        seen_parents.update(parents)
        for case, line, _ in rows:
            if case in seen_cases or line in seen_inputs:
                raise ValueError(f"{name}: duplicate case or input at {case}")
            seen_cases.add(case)
            seen_inputs.add(line)
        panels[name] = rows
    return panels, seen_inputs | seen_parents


def read_source(path, selected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(chunk)
    if digest.hexdigest() != TEST_SHA256:
        raise ValueError(f"Unexpected test.csv. Download the original bytes from {SOURCE}")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows) != ["reactants", "product", "method", "feasible"]:
            raise ValueError("Unexpected FREA-corpus CSV header")
        # One-based CSV records, with the header counted as record 1.
        chosen = {n: row for n, row in enumerate(rows, 2) if n in selected}
    if set(chosen) != selected:
        raise ValueError("Missing selected rows from test.csv")
    return chosen


def rebuild(name, index, corpus):
    inputs, answers = [], []
    by_parent = defaultdict(list)
    for case, line, parent in index:
        noisy, reference = corpus[line], corpus[parent]
        method = noisy[2]
        if noisy[3] != "0" or method not in SIDE or reference[2:] != ["no_method", "1"]:
            raise ValueError(f"{case}: invalid generated/positive pair")
        side = SIDE[method]
        for j in (0, 1):
            same = sorted(noisy[j].split(".")) == sorted(reference[j].split("."))
            if same == (j == side):
                raise ValueError(f"{case}: inconsistent changed side")
        by_parent[parent].append(method)
        inputs.append((case, ">>".join(noisy[:2])))
        answers.append((case, ">>".join(reference[:2]), method, ("reactants", "products")[side], parent))
    if name == "frea_paired1000" and any(
        sorted(types) != ["ET", "FT", "NC", "RA", "RR"] for types in by_parent.values()
    ):
        raise ValueError("Incomplete five-way group in the paired panel")
    return inputs, answers


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"Source: {SOURCE}")
    parser.add_argument("--test-csv", type=Path, required=True, help="Pinned FREA-corpus test.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    panels, selected = read_indexes()
    corpus = read_source(args.test_csv, selected)
    exports = {}
    for name, index in panels.items():
        inputs, answers = rebuild(name, index, corpus)
        exports[args.out / (name + ".inputs.csv")] = (("case_id", "input"), inputs)
        exports[args.out / (name + ".answers.csv")] = (
            ("case_id", "reference", "noise", "side", "parent_line"), answers
        )
    for path in exports:
        if path.exists():
            parser.error(f"{path} already exists. Use a new --out directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    for path, (header, rows) in exports.items():
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
        print(f"{path}: {len(rows)} records")


if __name__ == "__main__":
    main()
