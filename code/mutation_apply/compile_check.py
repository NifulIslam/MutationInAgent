from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path


_CACHE: dict[str, str | None] = {}


def _module_status(name: str) -> str | None:
    if name in _CACHE:
        return _CACHE[name]
    try:
        importlib.import_module(name)
    except ModuleNotFoundError:
        status = "import"
    except ImportError:
        status = "import"
    except Exception:
        status = "import"
    else:
        status = None
    _CACHE[name] = status
    return status


def classify(
    source: str, *, python: Path | None = None, cwd: Path | None = None
) -> dict:
    if python is not None:
        worker = "import importlib.util,json,sys; spec=importlib.util.spec_from_file_location('validation',sys.argv[1]); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); print(json.dumps(mod.classify(sys.stdin.read())))"
        try:
            result = subprocess.run(
                [str(python), "-c", worker, str(Path(__file__).resolve())],
                input=source,
                text=True,
                capture_output=True,
                cwd=cwd,
                timeout=60,
            )
            return json.loads(result.stdout.strip().splitlines()[-1])
        except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
            return {
                "class": "import",
                "detail": "Import validation failed in the selected environment",
            }
    try:
        tree = ast.parse(source)
        compile(tree, "<mutant>", "exec")
    except SyntaxError as exc:
        return {"class": "syntax", "detail": f"{exc.msg} (line {exc.lineno})"}
    missing: list[str] = []
    directory = (cwd or Path.cwd()).resolve()
    package_parts = []
    while (directory / "__init__.py").is_file():
        package_parts.insert(0, directory.name)
        directory = directory.parent
    package = ".".join(package_parts)
    if package and str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _module_status(alias.name) == "import":
                    missing.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            name = "." * node.level + (node.module or "")
            try:
                if node.level:
                    if not package:
                        raise ImportError("relative import has no package context")
                    name = importlib.util.resolve_name(name, package)
                module = importlib.import_module(name)
                for alias in node.names:
                    if alias.name == "*":
                        for exported in getattr(module, "__all__", []):
                            getattr(module, exported)
                    elif not hasattr(module, alias.name):
                        # Python also permits importing a package's submodule.
                        importlib.import_module(name + "." + alias.name)
            except Exception:
                missing.append(
                    name + " [" + ", ".join(a.name for a in node.names) + "]"
                )
    if missing:
        return {
            "class": "import",
            "detail": "unresolved import: " + ", ".join(sorted(set(missing))),
        }
    return {"class": "ok", "detail": "syntax and imports resolve"}


def judge(original: dict, mutant: dict) -> dict:
    return {
        "passed": mutant["class"] == "ok",
        "compile_required": True,
        "rule": "Every accepted mutant must compile and its imports, including named symbols, must resolve.",
        "original": original,
        "mutant": mutant,
    }
