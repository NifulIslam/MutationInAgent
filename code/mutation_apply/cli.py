from __future__ import annotations

import argparse
from pathlib import Path

from mutation_apply.ollama_client import DEFAULT_MODEL
from mutation_apply.pipeline import run
from mutation_apply.schema import OPERATORS, parse_operator_list, parse_ranges


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Apply mutation operators to a Python program and write the mutants "
            "into the agent mutants folder. The source path is only read."
        )
    )
    parser.add_argument(
        "--source",
        required=False,
        help="File or directory to read. A directory uses agent.py, tools.py, database.py, and run_*.py.",
    )
    parser.add_argument(
        "--operator",
        action="append",
        default=[],
        help="Operator to apply. Repeat for several. Omit to use every operator present in the code.",
    )
    parser.add_argument(
        "--range",
        action="append",
        dest="ranges",
        default=[],
        help='Replacement to force, as operator=value. Example: --range "temperature=1.5".',
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Directory for the mutants. Default: the agent folder's mutants directory.",
    )
    parser.add_argument(
        "--no-rewrite",
        action="store_true",
        help="Keep mutants that are already in the output directory.",
    )
    parser.add_argument(
        "--list-operators",
        action="store_true",
        help="Print the operator schema and exit.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Use predefined mutation rules and fallbacks only",
    )
    args = parser.parse_args(argv)
    if args.list_operators:
        for spec in OPERATORS:
            domain = (
                ", ".join(spec.domain) if spec.domain else spec.range_text or "(open)"
            )
            print(f"{spec.name}\t{spec.kind}\t{domain}")
        return 0
    if not args.source:
        parser.error("--source is required unless --list-operators is used")
    ranges = parse_ranges(args.ranges)
    specs = parse_operator_list(args.operator)
    if args.operator:
        unknown = set(ranges) - {spec.name for spec in specs}
        if unknown:
            names = ", ".join(sorted(unknown))
            raise SystemExit(
                f"--range names an operator that was not selected: {names}"
            )
    run(
        Path(args.source),
        specs,
        ranges,
        out=Path(args.out) if args.out else None,
        model="" if args.no_llm else args.model,
        explicit=bool(args.operator),
        rewrite=not args.no_rewrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
