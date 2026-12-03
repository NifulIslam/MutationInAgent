from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "test-generation"))
from generate_inputs import generate_for_program
from mutation_apply.ollama_client import DEFAULT_MODEL
from mutation_apply.pipeline import run
from mutation_apply.schema import OPERATORS
from suite.evaluate import evaluate_agent, execute_original
from suite.kill import killability_from_results


def main():
    parser = argparse.ArgumentParser(
        description="AgentInject: reference-based mutation testing"
    )
    parser.add_argument(
        "stage", choices=["inputs", "original", "mutate", "evaluate", "kill"]
    )
    parser.add_argument("agent", type=Path)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Use predefined mutation rules and fallbacks only",
    )
    args = parser.parse_args()
    folder = args.agent.resolve()
    if args.runs < 1:
        parser.error("--runs must be positive")
    source = folder / "run_fixed.py"
    if not source.is_file():
        parser.error(f"Missing {source}")
    if args.stage == "inputs":
        output = folder / "tests/inputs.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = generate_for_program(source, output)
        if payload.get("failures"):
            raise SystemExit("; ".join(payload["failures"]))
        print(output)
    elif args.stage == "original":
        print(execute_original(folder, runs_per_input=args.runs))
    elif args.stage == "mutate":
        print(
            run(
                source,
                list(OPERATORS),
                {},
                out=folder / "mutants",
                model="" if args.no_llm else args.model,
                explicit=False,
                rewrite=False,
            )
        )
    elif args.stage == "evaluate":
        print(evaluate_agent(folder, runs_per_input=args.runs))
    else:
        print(killability_from_results(folder / "tests/evaluation.json")["output"])


if __name__ == "__main__":
    main()
