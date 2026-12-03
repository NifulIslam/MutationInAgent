from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)
# Run a program inside the agent folder's virtual environment.

TIMEOUT = 120
SECRET = re.compile(r"sk-[A-Za-z0-9_\-]+")
WORKER = r"""
import importlib.util, io, json, sys
from contextlib import redirect_stdout
payload = json.load(sys.stdin)
spec = importlib.util.spec_from_file_location("agentmod", payload["path"])
mod = importlib.util.module_from_spec(spec)

def convert(obj):
    for method in ("model_dump", "dict"):
        fn = getattr(obj, method, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    return str(obj)

try:
    with redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    turns = []
    for index, text in enumerate([payload["text"]] + payload.get("follow_ups", [])):
        if turns and turns[-1]["status"] != "ok":
            turns.append({"input": text, "status": "blocked", "error": "Previous turn failed"})
            continue
        try:
            with redirect_stdout(io.StringIO()):
                steps = mod.run(text)
            # Snapshot before the next call can mutate shared message lists.
            turn = json.loads(json.dumps({"input": text, "status": "ok", "steps": steps}, default=convert))
        except Exception as exc:
            turn = {"input": text, "status": "crashed", "error": f"{type(exc).__name__}: {exc}"}
        turns.append(turn)
    result = dict(turns[0])
    if payload.get("follow_ups"):
        result["turns"] = turns
        result["conversation_status"] = "ok" if all(t["status"] == "ok" for t in turns) else "crashed"
    sys.stdout.write(json.dumps(result))
except Exception as exc:
    sys.stdout.write(json.dumps({"status": "crashed", "error": f"{type(exc).__name__}: {exc}"}))

"""


def redact(text: str) -> str:
    return SECRET.sub("sk-redacted", text or "")


def venv_python(folder: Path) -> Path:
    python = folder / ".venv" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"agent environment not found: {python}")
    return python


def _environment(folder: Path) -> dict[str, str]:
    venv = folder / ".venv"
    env = os.environ.copy()
    env["VIRTUAL_ENV"] = str(venv)
    env["PATH"] = str(venv / "bin") + os.pathsep + env.get("PATH", "")
    env.pop("PYTHONHOME", None)
    return env


# Activate the agent environment and call run(text).
def run_program(
    folder: Path, program: Path, text: str, follow_ups: list[str] | None = None
) -> dict:
    python = venv_python(folder)
    logger.info("running %s", program)
    try:
        completed = subprocess.run(
            [str(python), "-c", WORKER],
            input=json.dumps(
                {"path": str(program), "text": text, "follow_ups": follow_ups or []}
            ),
            text=True,
            capture_output=True,
            cwd=str(folder),
            env=_environment(folder),
            timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        logger.warning("timeout %s", program)
        return {"status": "timeout", "error": f"timeout after {TIMEOUT}s"}
    raw = completed.stdout.strip()
    if not raw:
        error = redact(completed.stderr[-500:] or f"exit {completed.returncode}")
        logger.warning("crash %s: %s", program, error)
        return {"status": "crashed", "error": error}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        error = redact(raw[-500:])
        logger.warning("unreadable output from %s", program)
        return {"status": "crashed", "error": error}
    for row in [payload] + payload.get("turns", []):
        if row.get("error"):
            row["error"] = redact(str(row["error"]))[:500]
    logger.info("finished %s status=%s", program.name, payload.get("status"))
    return payload
