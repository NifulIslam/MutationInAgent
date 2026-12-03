from __future__ import annotations

import argparse
from pathlib import Path

from mutation_apply.ollama_client import DEFAULT_MODEL

from check_killability.runs import evaluate_mutation_apply

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "mutation-apply"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_killability",
        description=(
            "Score mutants under mutation-apply. "
            "Pass --id to select one run; otherwise the id is taken from the "
            "folder name between the timestamp and -run-fixed-py."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="mutation-apply directory",
    )
    parser.add_argument(
        "--id",
        default=None,
        help="Instance id (for example 76941870 or agent-4). "
        "If omitted, every *-run-fixed-py folder is processed.",
    )
    parser.add_argument(
        "--agent-type",
        default=None,
        help="Agent type label stored with the run. The kill decision uses semantic scores only.",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Ollama model used only when mutants still need to be generated",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    written = evaluate_mutation_apply(
        args.root,
        instance_id=args.id,
        agent_type=args.agent_type,
        alpha=args.alpha,
        beta=args.beta,
        model=args.model,
    )
    for path in written:
        print(path)
    print(f"wrote {len(written)} csv file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
