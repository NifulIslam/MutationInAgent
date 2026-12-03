from __future__ import annotations

import json
from pathlib import Path

from mutation_apply.ollama_client import DEFAULT_MODEL
from mutation_apply.pipeline import run
from mutation_apply.schema import OPERATORS

# use the injection tool to create mutants
def generate_mutants(source: Path, out: Path) -> list[dict]:
    source = source.resolve()
    run_dir = run(
        source,
        list(OPERATORS),
        {},
        out=out,
        model=DEFAULT_MODEL,
        explicit=False,
    )
    report = json.loads((run_dir / "report.json").read_text())
    written = []
    for item in report["mutants"]:
        if item["status"] != "accepted":
            continue
        directory = Path(item["directory"])
        written.append(
            {
                "operator": item["operator"],
                "directory": str(directory),
                "file": str(directory / source.name),
                "replacement": item.get("variant") or "",
                "line": "",
                "current": "",
            }
        )
    print(f"accepted {len(written)} mutant(s) from {run_dir}", flush=True)
    return written
