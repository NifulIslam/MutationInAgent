from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# the file name convention used for this project is run_fixed.py. if use other name, change the code
# only keep the last two directory names above the file, (e.g. model-parameter/engine) (because these are the only information needed)
# it means which operator and which value
def find_programs(folder: Path) -> tuple[Path, list[dict]]:

    folder = Path(folder)
    original = folder / "run_fixed.py"
    if not original.is_file():
        raise FileNotFoundError(f"original program not found: {original}")
    # traverse the mutants directory and find all the run_fixed.py files (mutants are also named run_fixed.py)
    mutants_root = folder / "mutants"
    found: list[dict] = []
    if not mutants_root.is_dir():
        logger.info("no mutants directory in %s", folder)
        return original, found
    used: dict[str, int] = {}
    for path in sorted(mutants_root.rglob("run_fixed.py")):
        meta = path.parent / "meta.json"
        if meta.is_file() and not json.loads(meta.read_text()).get("compile", {}).get(
            "passed", False
        ):
            continue
        if (path.parent / "note.txt").is_file() and not meta.is_file():
            continue
        parts = list(path.parent.relative_to(mutants_root).parts)
        if "_run" in parts:
            continue
        directories = parts[-2:] if len(parts) >= 2 else parts or [path.parent.name]
        name = "/".join(directories)
        used[name] = used.get(name, 0) + 1
        if used[name] > 1:
            name = f"{name}-{used[name]}"
            logger.warning("repeated mutant name, stored as %s (%s)", name, path)
        found.append({"name": name, "directories": directories, "path": path})
        logger.info("mutant %s from %s", name, path)
    logger.info("found %s mutants under %s", len(found), mutants_root)
    return original, found
