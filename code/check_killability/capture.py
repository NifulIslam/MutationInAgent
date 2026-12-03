from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

RUN_SUFFIX = "-run-fixed-py"
DATASET = Path(__file__).resolve().parent.parent / "dataset"
CASE_TIMEOUT_S = 90


def _instance_id(folder_name: str) -> str:
    name = folder_name
    if name.endswith(RUN_SUFFIX):
        name = name[: -len(RUN_SUFFIX)]
    parts = name.split("-")
    if (
        len(parts) >= 3
        and len(parts[0]) == 8
        and parts[0].isdigit()
        and len(parts[1]) == 6
        and parts[1].isdigit()
    ):
        return "-".join(parts[2:])
    return name


def dataset_dir_for(code_path: Path) -> Path:
    code_path = Path(code_path).resolve()
    for parent in [code_path.parent, *code_path.parents]:
        if (parent / "test" / "inputs.json").is_file() and parent.name not in {"dataset", "code"}:
            return parent
        if parent.name.endswith(RUN_SUFFIX):
            raw = _instance_id(parent.name)
            for name in (raw, raw.replace("-", "_")):
                candidate = DATASET / name
                if (candidate / "test" / "inputs.json").is_file():
                    return candidate
    raise FileNotFoundError(f"no dataset test inputs for {code_path}")


def judge(source: str, check: dict) -> tuple[bool, str]:
    try:
        compile(source, "<program>", "exec")
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg}"
    kind = (check or {}).get("kind", "control")
    snippet = (check or {}).get("snippet", "")
    if kind == "control":
        if "def run_code" not in source:
            return False, "missing run_code"
        return True, "control"
    if kind == "removed":
        if snippet and snippet in source:
            return False, "faulty value still present"
        return True, "faulty value changed"
    if kind == "at_most":
        limit = int((check or {}).get("max", 0))
        if snippet and source.count(snippet) > limit:
            return False, "faulty value still present"
        return True, "faulty value changed"
    if kind == "required":
        if snippet and snippet not in source:
            return False, "required behavior missing"
        return True, "required behavior present"
    return True, kind


def _python_for(dataset_dir: Path) -> str:
    candidate = dataset_dir / ".venv" / "bin" / "python"
    if candidate.is_file():
        return str(candidate)
    return sys.executable


def _execute(code_path: Path, dataset_dir: Path, text: str) -> tuple[bool, str]:
    code_path = Path(code_path).resolve()
    program = (
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        "path = Path(sys.argv[1])\n"
        "spec = importlib.util.spec_from_file_location('agent_under_test', path)\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "result = module.run_code(sys.argv[2])\n"
        "if result is not None:\n"
        "    sys.stdout.write('\\n' + str(result))\n"
    )
    try:
        completed = subprocess.run(
            [_python_for(dataset_dir), "-c", program, str(code_path), text],
            cwd=str(dataset_dir),
            capture_output=True,
            text=True,
            timeout=CASE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        captured = "\n".join(
            part for part in (exc.stdout, exc.stderr) if isinstance(part, str) and part
        ).strip()
        detail = "TimeoutError: timed out"
        return False, f"{detail}\n{captured}".strip() if captured else detail
    captured = "\n".join(part for part in (completed.stdout, completed.stderr) if part).strip()
    if completed.returncode != 0:
        tail = captured.splitlines()[-1] if captured else f"exit {completed.returncode}"
        return False, tail if not captured else captured
    return True, captured or "control"


def render_test_log(code_path: Path) -> str:
    code_path = Path(code_path).resolve()
    dataset_dir = dataset_dir_for(code_path)
    payload = json.loads((dataset_dir / "test" / "inputs.json").read_text(encoding="utf-8"))
    source = code_path.read_text(encoding="utf-8", errors="replace")
    name = code_path.name
    lines: list[str] = []
    passed = 0
    failed = 0
    stopped = ""
    for item in payload.get("inputs") or []:
        lines.append("=" * 72)
        lines.append(str(item.get("id", "")))
        passes = item.get("passes_through") or []
        lines.append("passes_through: " + ", ".join(passes))
        lines.append("input: " + str(item.get("input", "")))
        lines.append(f"--- {name} ---")
        check = item.get("check")
        if check:
            ok, detail = judge(source, check)
        elif stopped:
            ok, detail = False, stopped
        else:
            ok, detail = _execute(code_path, dataset_dir, str(item.get("input", "")))
            if not ok and (
                "Traceback" in detail
                or any(
                    marker in detail
                    for marker in (
                        "ModuleNotFoundError",
                        "ImportError",
                        "TimeoutError",
                        "AuthenticationError",
                        "APIConnectionError",
                        "ValidationError",
                    )
                )
            ):
                stopped = detail
        if ok:
            passed += 1
        else:
            failed += 1
        lines.append("passed" if ok else "failed")
        lines.append(detail)
    lines.append("=" * 72)
    lines.append(f"instance {payload.get('instance_id', dataset_dir.name)}")
    lines.append(f"{name}: passed={passed} failed={failed}")
    return "\n".join(lines) + "\n"


def ensure_output_log(code_path: Path) -> Path:
    code_path = Path(code_path)
    log_path = Path(str(code_path) + ".log")
    if log_path.is_file() and log_path.stat().st_size > 0:
        return log_path
    log_path.write_text(render_test_log(code_path), encoding="utf-8")
    return log_path
