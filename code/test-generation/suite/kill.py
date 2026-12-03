
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from check_killability.killability import AgentRunBundle, check_killability  

logger = logging.getLogger(__name__)


def _finite(value):
    if isinstance(value, float) and value == float("inf"):
        return "inf"
    if isinstance(value, float) and value == float("-inf"):
        return "-inf"
    return value

def _run_scores(per_input: list[dict], name: str) -> list[float]:
    scores = []
    for item in per_input:
        for run in item["programs"][name]["runs"]:
            scores.append(1.0 if run["passed"] else 0.0)
    return scores


# Compare original and mutant using one pass or fail score per run.
def killability_from_results(results_path: str | Path) -> dict:
    path = Path(results_path)
    results = json.loads(path.read_text())
    per_input = results["per_input"]
    original_scores = _run_scores(per_input, "original")
    original = AgentRunBundle(original_scores)
    decisions = []
    for program in results["programs"]:
        name = program["name"]
        if name == "original":
            continue
        scores = _run_scores(per_input, name)
        decision = check_killability(original, AgentRunBundle(scores))
        passed = sum(1 for score in scores if score == 1.0)
        row = {
            "mutant": name,
            "directories": program["directories"],
            "path": program["path"],
            "decision": decision.decision,
            "killed": decision.killed,
            "runs_passed": passed,
            "runs_failed": len(scores) - passed,
            "runs_total": len(scores),
            "effect_size_semantic": _finite(decision.effect_size_semantic),
            "p_value_semantic": decision.p_value_semantic,
            "alpha": decision.alpha,
            "beta": decision.beta,
            "reason": decision.reason,
            "original_scores": original_scores,
            "mutant_scores": scores,
        }
        decisions.append(row)
        logger.info(
            "%s %s passed %s failed %s d=%s p=%s",
            name,
            decision.decision,
            passed,
            len(scores) - passed,
            row["effect_size_semantic"],
            decision.p_value_semantic,
        )
    payload = {
        "source": str(path),
        "n_inputs": len(per_input),
        "tests_per_input": results.get("tests_per_input"),
        "results": decisions,
    }
    out = path.with_name("killability.json")
    out.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("wrote %s", out)
    payload["output"] = str(out)
    return payload
