import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "test-generation"))

from mutation_apply.ollama_client import DEFAULT_MODEL
from mutation_apply.pipeline import run
from mutation_apply.schema import OPERATORS
from suite import evaluate_agent, killability_from_results

# get the input path from the user and return the final killability score file path
def main() -> None:
    folder = Path(input("folder path: ").strip()).resolve()
    run(
        folder / "run_fixed.py",
        list(OPERATORS),
        {},
        out=folder / "mutants",
        model=DEFAULT_MODEL,
        explicit=False,
    )
    evaluation = evaluate_agent(folder)
    result = killability_from_results(evaluation)
    print(result["output"])


if __name__ == "__main__":
    main()
