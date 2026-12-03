from __future__ import annotations

import ast
import difflib
import shutil
from pathlib import Path

import libcst as cst
from libcst.metadata import MetadataWrapper, PositionProvider

from mutation_apply.schema import OperatorSpec


def snapshot(source: Path, files: list[Path], destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    root = source if source.is_dir() else source.parent
    copied = []
    if source.is_file():
        targets = [source]
    else:
        targets = []
        for path in source.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            if any(part in {".git", "__pycache__", ".venv", "data", "mutants", "_run"} for part in relative.parts):
                continue
            if path.name == ".env" or path.suffix == ".env" or path.name == "run_buggy.py":
                continue
            if path.suffix.lower() not in {".py", ".txt", ".json", ".csv", ".md", ".toml", ".in"} and path not in files:
                continue
            if path.stat().st_size > 1_000_000:
                continue
            targets.append(path)
        targets = sorted(set(targets) | set(files))
    for path in targets:
        relative = path.relative_to(root)
        dest = destination / relative
        if path.resolve() == dest.resolve():
            raise SystemExit(f"refusing to overwrite source file {path}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        copied.append(dest)
    return copied


def _parse_expr(text: str) -> cst.BaseExpression:
    try:
        return cst.parse_expression(text)
    except cst.ParserSyntaxError:
        return cst.parse_expression(repr(text))


def _hunks(before: str, after: str) -> int:
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), n=1)
    return sum(1 for line in diff if line.startswith("@@"))


def _diff(before: str, after: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile="original",
            tofile="mutant",
            lineterm="",
        )
    )


def _find_import(source: str, name: str) -> str | None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == name:
                    return node.module
    return None


def _name_count(source: str, name: str) -> int:
    tree = ast.parse(source)
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == name)


def import_edit_for(source: str, spec: OperatorSpec, old: str, new: str) -> dict | None:
    if not old.isidentifier() or not new.isidentifier() or old == new:
        return None
    old_module = _find_import(source, old)
    if old_module is None:
        return None
    modules = dict(spec.import_modules)
    new_module = modules.get(new, old_module)
    remove = old if _name_count(source, old) <= 1 else None
    add = None if _find_import(source, new) else new
    if add is None and remove is None:
        return None
    return {"module": new_module, "old_module": old_module, "add": add, "remove": remove}


class _Apply(cst.CSTTransformer):
    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, module: cst.Module, site: dict, expression: cst.BaseExpression | None, name: str | None):
        self.module = module
        self.site = site
        self.expression = expression
        self.name = name
        self.hits = 0

    def _is(self, node: cst.CSTNode) -> bool:
        if self.hits:
            return False
        position = self.get_metadata(PositionProvider, node, None)
        if position is None:
            return False
        if position.start.line != self.site["line"] or position.start.column != self.site["column"]:
            return False
        return self.module.code_for_node(node) == self.site["current"]

    def _is_call(self, node: cst.Call) -> bool:
        if self.hits:
            return False
        position = self.get_metadata(PositionProvider, node, None)
        if position is None:
            return False
        if position.start.line != self.site["line"] or position.start.column != self.site["column"]:
            return False
        return self.module.code_for_node(node) == self.site.get("call", self.site["current"])

    def _mark(self) -> None:
        self.hits += 1

    def leave_SimpleString(self, original: cst.SimpleString, updated: cst.SimpleString):
        if self.site["role"] in {"value", "placeholder", "substring", "match"} and self._is(original):
            self._mark()
            return self.expression
        return updated

    def leave_Arg(self, original: cst.Arg, updated: cst.Arg):
        if self.site["role"] == "keyword" and original.keyword is not None and self._is(original.keyword):
            self._mark()
            return updated.with_changes(keyword=cst.Name(self.name or ""))
        if self.site["role"] in {"value", "placeholder", "substring"} and self._is(original.value):
            self._mark()
            return updated.with_changes(value=self.expression)
        return updated

    def leave_Assign(self, original: cst.Assign, updated: cst.Assign):
        if self.site["role"] in {"value", "placeholder", "substring"} and self._is(original.value):
            self._mark()
            return updated.with_changes(value=self.expression)
        return updated

    def leave_AnnAssign(self, original: cst.AnnAssign, updated: cst.AnnAssign):
        if original.value is not None and self.site["role"] == "value" and self._is(original.value):
            self._mark()
            return updated.with_changes(value=self.expression)
        return updated

    def leave_DictElement(self, original: cst.DictElement, updated: cst.DictElement):
        if self.site["role"] == "value" and self._is(original.value):
            self._mark()
            return updated.with_changes(value=self.expression)
        return updated

    def leave_Call(self, original: cst.Call, updated: cst.Call):
        if self.site["role"] == "omitted" and self._is_call(original):
            self._mark()
            keyword = cst.Name(self.site.get("keyword") or "")
            return updated.with_changes(args=[*updated.args, cst.Arg(keyword=keyword, value=self.expression)])
        if self.site["role"] == "call" and self._is(original):
            self._mark()
            return self.expression
        if self.site["role"] == "callee" and self._is(original.func):
            self._mark()
            func = updated.func
            if isinstance(func, cst.Name):
                return updated.with_changes(func=cst.Name(self.name or ""))
            if isinstance(func, cst.Attribute):
                return updated.with_changes(func=func.with_changes(attr=cst.Name(self.name or "")))
        if self.site["role"] == "match" and self._is(original):
            self._mark()
            return self.expression
        return updated


class _MatchFinder(cst.CSTVisitor):
    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, module: cst.Module, match: str):
        self.module = module
        self.match = match.strip()
        self.found: list[tuple[int, int, int, str]] = []

    def _check(self, node: cst.CSTNode) -> None:
        code = self.module.code_for_node(node)
        if code.strip() != self.match:
            return
        position = self.get_metadata(PositionProvider, node)
        self.found.append((len(code), position.start.line, position.start.column, code))

    def visit_Call(self, node: cst.Call) -> None:
        self._check(node)

    def visit_Arg(self, node: cst.Arg) -> None:
        self._check(node)
        if node.keyword is not None:
            self._check(node.keyword)
        self._check(node.value)

    def visit_Assign(self, node: cst.Assign) -> None:
        self._check(node.value)

    def visit_SimpleString(self, node: cst.SimpleString) -> None:
        self._check(node)

    def visit_Name(self, node: cst.Name) -> None:
        self._check(node)


def _bind_match(path: Path, match: str) -> dict | None:
    source = path.read_text()
    if match not in source:
        return None
    module = cst.parse_module(source)
    finder = _MatchFinder(module, match)
    MetadataWrapper(module).visit(finder)
    if not finder.found:
        return None
    _, line, column, code = sorted(finder.found)[0]
    return {"line": line, "column": column, "current": code}


class _Imports(cst.CSTTransformer):
    def __init__(self, edit: dict):
        self.edit = edit
        self.added = False

    def leave_ImportFrom(self, original: cst.ImportFrom, updated: cst.ImportFrom):
        if original.module is None or isinstance(original.names, cst.ImportStar):
            return updated
        module_code = cst.Module([]).code_for_node(original.module)
        names = list(updated.names)
        changed = False
        if self.edit.get("remove") and module_code == self.edit.get("old_module"):
            kept = [alias for alias in names if alias.name.value != self.edit["remove"]]
            if len(kept) != len(names):
                names = kept
                changed = True
        if (
            self.edit.get("add")
            and module_code == self.edit["module"]
            and not any(alias.name.value == self.edit["add"] for alias in names)
        ):
            names.append(cst.ImportAlias(name=cst.Name(self.edit["add"])))
            self.added = True
            changed = True
        if not names:
            return cst.RemoveFromParent()
        if changed:
            return updated.with_changes(names=names)
        return updated

    def leave_Module(self, original: cst.Module, updated: cst.Module):
        if not self.edit.get("add") or self.added:
            return updated
        line = cst.parse_statement(f"from {self.edit['module']} import {self.edit['add']}")
        body = list(updated.body)
        index = 0
        for statement in body:
            if not isinstance(statement, cst.SimpleStatementLine) or len(statement.body) != 1:
                break
            item = statement.body[0]
            if index == 0 and isinstance(item, cst.Expr) and isinstance(item.value, cst.SimpleString):
                index += 1
            elif isinstance(item, cst.ImportFrom) and isinstance(item.module, cst.Name) and item.module.value == "__future__":
                index += 1
            else:
                break
        return updated.with_changes(body=[*body[:index], line, *body[index:]])


def apply_decision(
    spec: OperatorSpec,
    decision: dict,
    source_root: Path,
    mutant_root: Path,
) -> dict:
    site = decision["site"]
    original = Path(site["path"])
    relative = original.relative_to(source_root if source_root.is_dir() else source_root.parent)
    target = mutant_root / relative
    before = target.read_text()
    if site["role"] == "match" or site["line"] == 0:
        bound = _bind_match(target, site["current"])
        if bound is None:
            return {"status": "dropped", "reason": "match is not a syntax-tree node", "diff": ""}
        site = {**site, **bound, "role": "match"}
    module = cst.parse_module(before)
    new_code = decision["new_code"]
    expression = None
    name = None
    if site["role"] in {"callee", "keyword"}:
        name = new_code.strip()
        if not name.isidentifier():
            return {"status": "dropped", "reason": f"{new_code!r} is not a Python name", "diff": ""}
    else:
        expression = _parse_expr(new_code)
    wrapper = MetadataWrapper(module)
    edited = wrapper.visit(_Apply(module, site, expression, name))
    import_edit = decision.get("import_edit")
    if site["role"] == "callee" and import_edit is None:
        import_edit = import_edit_for(before, spec, site.get("callee") or "", name or "")
    if import_edit:
        edited = edited.visit(_Imports(import_edit))
    after = edited.code
    try:
        cst.parse_module(after)
    except cst.ParserSyntaxError as exc:
        return {"status": "dropped", "reason": f"mutant does not parse: {exc}", "diff": ""}
    changes = _hunks(before, after)
    allowed = 3 if import_edit else 1
    if changes == 0:
        return {"status": "dropped", "reason": "edit did not change the file", "diff": ""}
    if changes > allowed:
        return {
            "status": "dropped",
            "reason": f"edit touched {changes} regions; expected at most {allowed}",
            "diff": _diff(before, after),
        }
    target.write_text(after)
    return {
        "status": "written",
        "reason": None,
        "diff": _diff(before, after),
        "file": str(target),
        "import_edit": import_edit,
    }
