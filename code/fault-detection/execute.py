from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path


SUMMARY = re.compile(r"^(?P<name>run_(?:buggy|fixed)\.py): passed=(?P<passed>\d+) failed=(?P<failed>\d+)\s*$")

# folder path
def instance_dir(source: Path) -> Path:
    source = source.resolve()
    if source.is_file():
        return source.parent
    return source

# if you pass a file, it works with the file. If pass folder, looks a file named run_buggy.py or run_fixed.py first
# customize it for your own use case
def program_file(source: Path) -> Path:
    source = source.resolve()
    if source.is_file():
        return source
    buggy = source / "run_buggy.py"
    if buggy.is_file():
        return buggy
    matches = sorted(source.glob("run_*.py"))
    if len(matches) == 1:
        return matches[0]
    raise SystemExit(f"pass run_buggy.py or run_fixed.py, or a folder that contains one ({source})")

# Pick buggy or fixed so the test loads only that file.

def test_mode(program: Path) -> str:
    if program.name == "run_buggy.py":
        return "buggy"
    if program.name == "run_fixed.py":
        return "fixed"
    raise SystemExit(f"the instance tests load run_buggy.py or run_fixed.py, not {program.name}")

# we have a virtual env for each instance with the name .venv. Load it to execute the code
# change if venv name is different
def venv_python(instance: Path) -> Path:
    for name in ("python", "python3"):
        candidate = instance / ".venv" / "bin" / name
        if candidate.is_file():
            return candidate
    raise SystemExit(f"no virtualenv python in {instance / '.venv'}")

# copy into a different folder so we don't mess up the original instance
def copy_instance(instance: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        instance,
        dest,
        ignore=shutil.ignore_patterns(".venv", "__pycache__", ".git", "*.pyc"),
    )

# convert test output log into dict. 
# Need to customize if you change your test output format
def parse_cases(text: str, program_name: str) -> dict[str, bool]:
    cases: dict[str, bool] = {}
    current_id = None
    expect_id = False
    active = False
    marker = f"--- {program_name} ---"
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("===="):
            expect_id = True
            active = False
            continue
        if expect_id:
            expect_id = False
            if line and not line.startswith("instance "):
                current_id = line
            continue
        if line == marker:
            active = True
            continue
        if active and line in {"passed", "failed"} and current_id and current_id not in cases:
            cases[current_id] = line == "passed"
            active = False
    return cases


def spectrum(
    original_cases: dict[str, bool],
    mutant_cases: dict[str, bool],
    original_passed: int,
    original_failed: int,
    mutant_passed: int,
    mutant_failed: int,
) -> tuple[int, int, int, int]:
    pass
    if not original_cases or original_cases.keys() != mutant_cases.keys():
        raise ValueError("Scoring requires matching nonempty per-test outcomes; aggregate totals are insufficient")
    if any(type(value) is not bool for value in (*original_cases.values(), *mutant_cases.values())):
        raise ValueError("Per-test outcomes must be booleans")
    total_failed = sum(not outcome for outcome in original_cases.values())
    total_passed = sum(original_cases.values())
    repaired = sum(not original_cases[name] and mutant_cases[name] for name in original_cases)
    broken = sum(original_cases[name] and not mutant_cases[name] for name in original_cases)
    return repaired, broken, total_failed, total_passed

# pass fail count
def _counts(text: str, program_name: str) -> tuple[int, int]:
    passed = failed = None
    loose_passed = loose_failed = 0
    for line in text.splitlines():
        match = SUMMARY.match(line.strip())
        if match and match.group("name") == program_name:
            passed = int(match.group("passed"))
            failed = int(match.group("failed"))
        elif line.strip() == "passed":
            loose_passed += 1
        elif line.strip() == "failed":
            loose_failed += 1
    if passed is None or failed is None:
        return loose_passed, loose_failed
    return passed, failed

# run the test case on the buggy and correct file. 
def run_tests(
    workspace: Path,
    python: Path,
    program_name: str,
    mode: str,
    *,
    timeout: int,
    log_path: Path,
) -> dict:
    test_case = workspace / "test" / "test_case.py"
    if not test_case.is_file():
        raise SystemExit(f"missing test file: {test_case}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            [str(python), str(test_case), mode],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = (completed.stdout or "") + ("\n" + completed.stderr if completed.stderr else "")
        timed_out = False
        returncode = completed.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        output = stdout + ("\n" + stderr if stderr else "")
        output += f"\nTIMEOUT after {timeout}s\n"
        timed_out = True
        returncode = -1
    log_path.write_text(output)
    passed, failed = _counts(output, program_name)
    cases = parse_cases(output, program_name)
    if timed_out and passed == 0 and failed == 0 and not cases:
        failed = 1
    return {
        "passed": passed,
        "failed": failed,
        "cases": cases,
        "returncode": returncode,
        "timed_out": timed_out,
        "log": str(log_path),
    }
