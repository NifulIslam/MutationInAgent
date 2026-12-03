from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "test-generation"))
from generate_inputs import generate_for_program
from mutation_apply.ollama_client import DEFAULT_MODEL, chat_json
from mutation_apply.pipeline import run as generate_mutants
from mutation_apply.schema import OPERATORS
from suite.execute import run_program
from suite.tests import final_answer, observation_of

spec = importlib.util.spec_from_file_location(
    "muagent_scores", HERE / "fault-detection/scores.py"
)
scores = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scores)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_cases(path):
    payload = json.loads(path.read_text())
    inputs = payload["inputs"]
    follows = payload.get("follow_ups", [[] for _ in inputs])
    if not inputs or any(not isinstance(t, str) or not t.strip() for t in inputs):
        raise ValueError("inputs must contain nonempty strings")
    if (
        not isinstance(follows, list)
        or len(follows) != len(inputs)
        or any(
            not isinstance(row, list)
            or any(not isinstance(t, str) or not t.strip() for t in row)
            for row in follows
        )
    ):
        raise ValueError("follow_ups must align with inputs")
    return inputs, follows


def load_patterns(path, follows):
    raw = json.loads(path.read_text())
    patterns = []
    for index, questions in enumerate(follows):
        item = raw[str(index)]
        row = (
            [item]
            if isinstance(item, str)
            else [item["initial"]] + item.get("follow_ups", [])
        )
        if len(row) != len(questions) + 1:
            raise ValueError(f"Input {index}: one regex is required for each turn")
        for pattern in row:
            re.compile(pattern, re.DOTALL)
        patterns.append(row)
    return patterns


def outcome(payload, patterns):
    turns = payload.get("turns", [payload])
    results = []
    for index, pattern in enumerate(patterns):
        turn = turns[index] if index < len(turns) else {"status": "blocked"}
        answer = (
            final_answer(observation_of(turn)) if turn.get("status") == "ok" else ""
        )
        results.append(
            {
                "turn": index,
                "status": turn.get("status"),
                "answer": answer,
                "passed": turn.get("status") == "ok"
                and re.search(pattern, answer, re.DOTALL) is not None,
            }
        )
    return all(t["passed"] for t in results), results


def transitions(original, mutant):
    if set(original) != set(mutant):
        raise ValueError("Original and mutant must have identical test identifiers")
    repaired = sum(not original[k] and mutant[k] for k in original)
    broken = sum(original[k] and not mutant[k] for k in original)
    return (
        repaired,
        broken,
        sum(not v for v in original.values()),
        sum(original.values()),
    )


def propose(args):
    if len(args.oracle_model) != 3 or len(set(args.oracle_model)) != 3:
        raise ValueError(
            "Supply three distinct --oracle-model tags from installed Ollama models"
        )
    if not args.task:
        raise ValueError(
            "--task must supply an independent task specification for expected outputs"
        )
    inputs, follows = load_cases(args.inputs)
    task = args.task.read_text()
    proposals = []
    for model in args.oracle_model:
        cases = []
        for index, text in enumerate(inputs):
            prompt = json.dumps(
                {
                    "task": task,
                    "input": text,
                    "follow_ups": follows[index],
                    "response_schema": {
                        "initial": "Python regex",
                        "follow_ups": ["one regex for each follow-up"],
                    },
                }
            )
            try:
                response = chat_json(
                    model,
                    "Propose expected-output Python regexes from the task specification. Do not infer correctness from buggy output. Return JSON only.",
                    prompt,
                )
                # Validate every candidate without treating it as a reviewed oracle.
                row = [response["initial"]] + response.get("follow_ups", [])
                if len(row) != len(follows[index]) + 1:
                    raise ValueError("Incorrect number of turn regexes")
                for pattern in row:
                    re.compile(pattern, re.DOTALL)
                cases.append(
                    {"input_index": index, "candidate": response, "status": "proposed"}
                )
            except Exception as exc:
                cases.append(
                    {
                        "input_index": index,
                        "status": "invalid",
                        "error": type(exc).__name__,
                    }
                )
        proposals.append({"model": model, "cases": cases})
    write_json(
        args.out / "regex_proposals.json",
        {"review_required": True, "proposals": proposals},
    )
    print(args.out / "regex_proposals.json")


def evaluate(args):
    if not args.reviewed or args.patterns is None:
        raise ValueError(
            "Supply --patterns and --reviewed after human review of every regex"
        )
    inputs, follows = load_cases(args.inputs)
    patterns = load_patterns(args.patterns, follows)
    original = args.agent.resolve() / "run_buggy.py"
    if not original.is_file():
        raise ValueError(f"Missing {original}")
    mutation_root = args.out / "mutants"
    if not (mutation_root / "report.json").is_file():
        generate_mutants(
            original,
            list(OPERATORS),
            {},
            out=mutation_root,
            model=args.model,
            explicit=False,
        )
    report = json.loads((mutation_root / "report.json").read_text())
    if report.get("source_sha256") != hashlib.sha256(original.read_bytes()).hexdigest():
        raise ValueError(
            "Buggy source changed or mutation report lacks a source hash; choose a fresh output folder"
        )
    if Path(report["source"]).resolve() != original:
        raise ValueError(
            "Mutation report belongs to another source; choose a fresh output folder"
        )
    programs = [("original", original, None)]
    for item in report["mutants"]:
        if item["status"] == "accepted":
            program = Path(item["directory"]) / original.name
            programs.append(
                (
                    str(program.parent.relative_to(mutation_root)),
                    program,
                    item["operator"],
                )
            )
    matrix = {}
    details = []
    provenance = {}
    for name, program, operator in programs:
        vector = {}
        digest = hashlib.sha256(program.read_bytes()).hexdigest()
        provenance[name] = {
            "source": str(program),
            "sha256": digest,
            "operator": operator,
        }
        for index, text in enumerate(inputs):
            for repeat in range(args.runs):
                test_id = f"{index}:{repeat}"
                signature = hashlib.sha256(
                    json.dumps([digest, text, follows[index], "muagent-v1"]).encode()
                ).hexdigest()
                target = (
                    args.out / "executions" / name / signature / f"{repeat:02d}.json"
                )
                if target.is_file():
                    payload = json.loads(target.read_text())
                else:
                    payload = run_program(
                        args.agent.resolve(), program, text, follows[index]
                    )
                    write_json(target, payload)
                passed, turns = outcome(payload, patterns[index])
                vector[test_id] = passed
                details.append(
                    {
                        "program": name,
                        "test_id": test_id,
                        "passed": passed,
                        "turns": turns,
                        "execution": str(target),
                    }
                )
        matrix[name] = vector
    mutants = []
    for name, program, operator in programs[1:]:
        repaired, broken, failed, passed = transitions(matrix["original"], matrix[name])
        mutants.append(
            {
                "operator": operator,
                "mutant": name,
                "repaired": repaired,
                "broken": broken,
                "original_failed": failed,
                "original_passed": passed,
                **scores.score_steps(repaired, broken, failed, passed),
            }
        )
    ranking = scores.rank_operators(mutants)
    write_json(
        args.out / "mutation_matrix.json",
        {
            "sample_unit": "input-repeat conversation",
            "runs": args.runs,
            "inputs": inputs,
            "follow_ups": follows,
            "patterns": patterns,
            "human_review_confirmed": True,
            "programs": provenance,
            "matrix": matrix,
            "details": details,
        },
    )
    write_json(args.out / "ranking.json", {"operators": ranking, "mutants": mutants})
    if ranking:
        with (args.out / "faulty_operators.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ranking[0]))
            writer.writeheader()
            writer.writerows(ranking)
    print(args.out / "ranking.json")


def main():
    parser = argparse.ArgumentParser(
        description="MuAgent: expected-output testing and operator localization; no killability filtering"
    )
    parser.add_argument("stage", choices=["inputs", "propose", "evaluate"])
    parser.add_argument("agent", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--patterns", type=Path)
    parser.add_argument("--reviewed", action="store_true")
    parser.add_argument("--task", type=Path)
    parser.add_argument("--oracle-model", action="append", default=[])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if (
        args.agent.resolve() == args.out
        or args.agent.resolve() in args.out.parents
        or args.out in args.agent.resolve().parents
    ):
        parser.error("--out must be separate from the agent directory")
    if args.inputs is None:
        args.inputs = args.out / "inputs.json"
    if args.stage == "inputs":
        args.out.mkdir(parents=True, exist_ok=True)
        payload = generate_for_program(
            args.agent.resolve() / "run_buggy.py", args.inputs
        )
        if payload.get("failures"):
            raise SystemExit("; ".join(payload["failures"]))
        print(args.inputs)
    elif args.stage == "propose":
        propose(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
