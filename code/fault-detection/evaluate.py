from __future__ import annotations

import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def _norm(value: str) -> str:
    return " ".join(value.replace("_", " ").strip().lower().split())


def _load_truth(path: Path) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            grouped.setdefault(row["instance"].strip(), set()).add(_norm(row["operator"]))
    return grouped


def _load_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def measure(truth: dict[str, set[str]], summary: list[dict]) -> dict[str, int | float | None]:
    predicted: dict[str, set[str]] = {}
    instances = []
    for row in summary:
        if row["program"].strip() != "buggy":
            continue
        instance = row["instance"].strip()
        instances.append(instance)
        names = {_norm(part) for part in row["faulty"].split(",") if part.strip()}
        predicted[instance] = names
    matched = 0
    for instance in instances:
        if predicted.get(instance, set()) & truth.get(instance, set()):
            matched += 1
    total = len(instances)
    return {
        "accuracy": (matched / total) if total else None,
        "matched": matched,
        "instances": total,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Accuracy is the share of buggy programs that name at least one correct operator."
    )
    parser.add_argument("--truth", type=Path, default=HERE / "correct_operators.csv")
    parser.add_argument("--summary", type=Path, default=RUNS / "summary.csv")
    parser.add_argument("--out", type=Path, default=HERE / "performance.csv")
    args = parser.parse_args(argv)
    row = measure(_load_truth(args.truth), _load_rows(args.summary))
    accuracy = "" if row["accuracy"] is None else f"{row['accuracy']:.6f}"
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["accuracy", "matched", "instances"])
        writer.writeheader()
        writer.writerow({"accuracy": accuracy, "matched": row["matched"], "instances": row["instances"]})
    print(f"accuracy={accuracy} matched={row['matched']} instances={row['instances']}", flush=True)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
