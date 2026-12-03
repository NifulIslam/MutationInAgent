from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from localize import localize
from pipeline import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rank all statically accepted mutants using repair-based Tarantula and Ochiai scores."
        )
    )
    parser.add_argument(
        "source",
        help="Instance file or folder, for example dataset/75396481/run_buggy.py",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Directory for mutants, logs, and the CSV. Defaults to fault-detection/runs/<instance>.",
    )
    parser.add_argument(
        "--timeout", type=int, default=1800, help="Seconds allowed for one test run."
    )
    args = parser.parse_args(argv)
    source = Path(args.source)
    if not source.is_absolute():
        source = (Path.cwd() / source).resolve()
    if args.out:
        out = Path(args.out)
    else:
        instance = source.parent.name if source.is_file() else source.name
        out = Path(__file__).resolve().parent / "runs" / instance
    run(source, out=out, timeout=args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
