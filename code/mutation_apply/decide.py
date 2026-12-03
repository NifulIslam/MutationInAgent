from __future__ import annotations

import ast
import re
from pathlib import Path
from string import Formatter

from mutation_apply.ollama_client import OllamaError, chat_json, llm_calls
from mutation_apply.schema import OperatorSpec
from mutation_apply.rule_fallbacks import structural_alternatives

LLM_OPERATORS = frozenset(
    {
        "prompt variable",
        "prompt template",
        "stop sequence",
        "service context",
        "embedding argument",
        "retriever tool",
    }
)

SYSTEM = (
    "You prepare one Python mutation. "
    "Reply with one JSON object and nothing else. "
    "Do not change code outside the requested operator."
)


# puts value in comparable format
def _normalize(text: str) -> str:
    token = text.strip()
    if token.startswith("AgentType."):
        token = token.split(".", 1)[1]
    if len(token) >= 2 and token[0] == token[-1] and token[0] in {"'", '"'}:
        try:
            token = ast.literal_eval(token)
        except (SyntaxError, ValueError):
            token = token[1:-1]
    return str(token).lower().replace("_", "-").replace(" ", "")


# quotes the string if it is not a literal
def _quote_like(current: str, text: str) -> str:
    if current.startswith('"""') or current.startswith("'''") or "\n" in text:
        quote = '"""' if not current.startswith("'''") else "'''"
        return quote + text.replace(quote, "\\" + quote) + quote
    if current.startswith("'"):
        return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"
    if current.startswith('"'):
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return repr(text)


# checks if the value is in the domain of the operator
def _in_domain(spec: OperatorSpec, value: str) -> bool:
    if not spec.domain:
        return True
    target = _normalize(value)
    return any(_normalize(item) == target for item in spec.domain)


# check the bounds of the operator
def _in_bounds(spec: OperatorSpec, value: str) -> bool:
    bounds = spec.bounds
    if bounds is None:
        return True
    token = value.strip()
    if token in {"None", "none"}:
        return bounds.allow_none
    try:
        number = float(token)
    except ValueError:
        return False
    if bounds.kind == "int" and not number.is_integer():
        return False
    if bounds.low is not None:
        if bounds.low_exclusive and number <= bounds.low:
            return False
        if not bounds.low_exclusive and number < bounds.low:
            return False
    if bounds.high is not None:
        if bounds.high_exclusive and number >= bounds.high:
            return False
        if not bounds.high_exclusive and number > bounds.high:
            return False
    return True


def value_allowed(spec: OperatorSpec, value: str) -> bool:
    if spec.open_ended and spec.kind in {"structural", "string"}:
        return True
    if spec.kind == "number" or spec.bounds is not None:
        return _in_bounds(spec, value)
    if spec.kind == "bool":
        return value.strip() in {"True", "False"}
    if spec.domain:
        return _in_domain(spec, value)
    return True


def _different(current: str, new_code: str) -> bool:
    return _normalize(current) != _normalize(new_code)


def _render_token(spec: OperatorSpec, site: dict, token: str) -> str:
    current = site["current"].strip()
    if site["role"] == "keyword":
        return token
    if site["role"] == "callee":
        return token
    if "AgentType." in current:
        member = token.upper().replace("-", "_").replace(" ", "_")
        return f"AgentType.{member}"
    if (
        spec.kind == "number"
        or spec.kind == "bool"
        or token in {"None", "True", "False"}
    ):
        return token
    if (
        current[:1] in {"'", '"'}
        or current.startswith('"""')
        or current.startswith("'''")
    ):
        return _quote_like(current, _bare_text(token))
    try:
        tree = ast.parse(token, mode="eval")
    except SyntaxError:
        return _quote_like(
            current if current[:1] in {"'", '"'} else '"', _bare_text(token)
        )
    if isinstance(tree.body, (ast.List, ast.Tuple)):
        return token
    if (
        isinstance(tree.body, ast.Constant)
        and isinstance(tree.body.value, str)
        and token[:1] in {"'", '"'}
    ):
        return token
    if isinstance(tree.body, (ast.Constant, ast.Name, ast.Attribute)):
        if isinstance(tree.body, ast.Constant) and not isinstance(tree.body.value, str):
            return token
        if isinstance(tree.body, (ast.Name, ast.Attribute)):
            return token
    return _quote_like(current if current[:1] in {"'", '"'} else '"', _bare_text(token))


def _replacement_items(raw, fallback):
    if raw is None and fallback is not None:
        raw = fallback
    if isinstance(raw, str):
        return [raw]
    if not isinstance(raw, list):
        return None
    if raw and all(isinstance(item, (str, list)) for item in raw):
        return raw
    return [raw]


def _as_stop_list(code: str) -> str | None:
    if _is_string_list(code):
        return code.strip()
    try:
        value = ast.literal_eval(code)
    except (SyntaxError, ValueError):
        value = code
    if isinstance(value, str) and value:
        return repr([value])
    return None


def _python_expr(item) -> str | None:
    if isinstance(item, str):
        return item if item else None
    if isinstance(item, list):
        try:
            rendered = repr(item)
            ast.literal_eval(rendered)
        except (SyntaxError, ValueError):
            return None
        return rendered
    return None


def _is_string_list(code: str) -> bool:
    try:
        value = ast.literal_eval(code.strip())
    except (SyntaxError, ValueError):
        return False
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, str) and item for item in value)
    )


def _bare_text(token: str) -> str:
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in {"'", '"'}:
        try:
            value = ast.literal_eval(token)
        except (SyntaxError, ValueError):
            return token
        if isinstance(value, str):
            return value
    return token


def _alternate_tokens(spec: OperatorSpec, site: dict) -> list[str]:
    current = site["current"]
    if site["role"] == "keyword" or (
        spec.role == "callee" and site["role"] == "callee"
    ):
        baseline = site["callee"] if site["role"] == "callee" else current
        return [
            item for item in spec.domain if _normalize(item) != _normalize(baseline)
        ]
    if spec.kind == "bool":
        return ["False" if _normalize(current) == "true" else "True"]
    if spec.kind == "number" and spec.bounds is not None:
        return _number_variants(spec, current, count=3)
    if spec.name == "prompt variable":
        updated = _alternate_placeholder(current)
        return [updated] if updated else []
    if spec.name == "completions endpoint":
        updated = _alternate_endpoint(current)
        return [updated] if updated else []
    if spec.name == "stop sequence":
        chosen = []
        for part in (spec.range_text or "").split("|"):
            token = part.strip()
            if (
                token
                and _is_string_list(token)
                and _different(current, token)
                and token not in chosen
            ):
                chosen.append(token)
        return chosen
    if spec.domain:
        chosen = []
        for item in site.get("model_variants", spec.domain):
            rendered = _render_token(spec, site, item)
            if (
                _different(current, rendered)
                and _different(current, item)
                and item not in chosen
            ):
                chosen.append(item)
        return chosen
    return []


def _format_number(spec: OperatorSpec, value: float) -> str:
    bounds = spec.bounds
    if bounds is not None and bounds.kind == "int":
        return str(int(round(value)))
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.6g}"


def _step_size(spec: OperatorSpec, step: float) -> float:
    bounds = spec.bounds
    if bounds is not None and bounds.kind == "int":
        return float(max(1, int(round(step))))
    return step


def _take_variant(
    found: list[str], spec: OperatorSpec, number: float, step: float
) -> None:
    for sign in (1, -1):
        rendered = _format_number(spec, number + sign * step)
        if (
            rendered in found
            or not _in_bounds(spec, rendered)
            or float(rendered) == number
        ):
            continue
        found.append(rendered)
        return


def _number_variants(spec: OperatorSpec, current: str, count: int = 3) -> list[str]:
    bounds = spec.bounds
    assert bounds is not None
    token = current.strip()
    if token in {"None"}:
        return [item for item in ("2", "4", "8") if _in_bounds(spec, item)][:count]
    try:
        number = float(token)
    except ValueError:
        return []
    found: list[str] = []
    if bounds.low is not None and bounds.high is not None:
        span = (bounds.low + bounds.high) / 2
        for divisor in (1, 2, 4):
            _take_variant(found, spec, number, _step_size(spec, span / divisor))
            if len(found) == count:
                break
        return found
    step = abs(number) if number != 0 else 1.0
    for divisor in (1, 2, 4):
        _take_variant(found, spec, number, _step_size(spec, step / divisor))
        if len(found) == count:
            break
    return found


def _alternate_number(spec: OperatorSpec, current: str) -> str | None:
    variants = _number_variants(spec, current, count=1)
    return variants[0] if variants else None


def _alternate_placeholder(current: str) -> str | None:
    try:
        text = ast.literal_eval(current.strip())
    except (SyntaxError, ValueError):
        return None
    if not isinstance(text, str):
        return None

    def replacer(match: re.Match[str]) -> str:
        inner = match.group(1)
        if inner != inner.strip():
            return "{" + inner.strip() + "}"
        name = inner.strip()
        if name == "question":
            return "{context}"
        if name == "context":
            return "{question}"
        return "{context}" if name != "context" else "{question}"

    updated, count = re.subn(r"\{([^{}]+)\}", replacer, text, count=1)
    if count == 0 or updated == text:
        return None
    return _quote_like(current.strip(), updated)


def _alternate_endpoint(current: str) -> str | None:
    try:
        text = ast.literal_eval(current.strip())
    except (SyntaxError, ValueError):
        return None
    if not isinstance(text, str):
        return None
    if "/v1/chat/completions" in text:
        updated = text.replace("/v1/chat/completions", "/v1/completions", 1)
    elif "/v1/completions" in text:
        updated = text.replace("/v1/completions", "/v1/chat/completions", 1)
    elif "/v1/completion" in text:
        updated = text.replace("/v1/completion", "/v1/chat/completions", 1)
    else:
        return None
    return _quote_like(current.strip(), updated)


def _needs_model(spec: OperatorSpec, sites: list[dict], user_value: str | None) -> bool:
    if spec.name not in LLM_OPERATORS:
        return False
    if spec.name == "prompt variable":
        return True
    if any(site.get("force_model") for site in sites):
        return True
    if any(site["role"] == "call" for site in sites):
        return True
    if any(site["role"] == "value" and not site.get("simple", False) for site in sites):
        return True
    if (
        spec.kind != "number"
        and spec.open_ended
        and user_value is None
        and any(site["role"] not in {"placeholder", "substring"} for site in sites)
    ):
        return True
    return False


def _llm_choose(
    model: str,
    spec: OperatorSpec,
    sites: list[dict],
    user_value: str | None,
    *,
    feedback: str = "",
) -> list[dict]:
    listed = []
    for index, site in enumerate(sites, start=1):
        omitted = ""
        if site["role"] == "omitted":
            omitted = (
                f"   omitted keyword {site['keyword']} uses the library default {site['current']}. "
                "Return a value for that keyword, not a rewritten call.\n"
            )
        listed.append(
            f"{index}. file {site['relative']} line {site['line']} role {site['role']}\n"
            f"{omitted}"
            f"   current: {site['current']}\n"
            f"   context: {site.get('llm_context', site['context'])}\n"
            f"   guidance: {site.get('guidance', '')}\n"
            f"   available_retrievers: {site.get('available_retrievers', [])}"
        )
    count = 1 if user_value is not None else 3
    if any(site.get("expression_mutation") for site in sites):
        shape = "a Python expression (not a quoted copy of the code) following the selected site's guidance"
    elif spec.name == "stop sequence":
        shape = 'a Python list of strings that stop generation, such as ["\\n"] or ["Observation:"]'
    elif spec.name == "prompt template":
        shape = "a rewritten prompt string, keeping existing {placeholders}"
    elif spec.name == "prompt variable":
        shape = "a quoted Python prompt string changing only placeholder variables; keep all non-placeholder text unchanged"
    elif spec.name == "model name":
        shape = "a quoted model-name string"
    else:
        shape = "a name for a class swap, a new keyword for a keyword rename, or a quoted string"
    value_rule = (
        f"The user required this replacement value: {user_value}"
        if user_value is not None
        else (
            "No value was given. Choose 3 different values inside the documented range. "
            "When the range is empty or open, invent 3 concrete values that still fit the operator. "
            "Keep existing {placeholders} unless the operator is prompt variable. "
            "Do not copy the model name or another argument from the call."
        )
    )
    prompt = f"""Operator: {spec.name}
Kind: {spec.kind}
Documented range: {spec.range_text or "(open)"}
{value_rule}

Candidate sites:
{chr(10).join(listed)}

Pick one site. replacements is a list of {count} different Python expressions for that site's current node
({shape}).
Each replacement must be a JSON string containing Python source, not a decoded value.
Reply:
{{"index": 1, "replacements": ["python expression"], "import_edit": null}}
{('Correct the previous response: ' + feedback) if feedback else ''}
"""
    parsed = chat_json(model, SYSTEM, prompt)
    try:
        index = int(parsed.get("index", 1))
    except (TypeError, ValueError) as exc:
        raise OllamaError("model index was not an integer") from exc
    if index < 1 or index > len(sites):
        raise OllamaError(
            f"model picked site {index}, but there are {len(sites)} sites"
        )
    fallback = parsed.get("replacement", parsed.get("new_code", parsed.get("code")))
    raw = _replacement_items(parsed.get("replacements"), fallback)
    if raw is None:
        raise OllamaError("model did not return replacement strings")
    import_edit = _clean_import(parsed.get("import_edit"))
    site = sites[index - 1]
    chosen = []
    seen = set()
    for item in raw:
        if isinstance(item, dict):
            item = item.get("replacement", item.get("new_code", item.get("code")))
        replacement = _python_expr(item)
        if spec.name == "stop sequence" and replacement is not None:
            replacement = _as_stop_list(replacement)
        if replacement is None:
            continue
        key = _normalize(replacement)
        if key in seen or not _different(site["current"], replacement):
            continue
        seen.add(key)
        chosen.append(
            {"site": site, "replacement": replacement, "import_edit": import_edit}
        )
        if len(chosen) == count:
            break
    if not chosen:
        raise OllamaError("model did not return a replacement string")
    return chosen


def _clean_import(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    module = value.get("module")
    add = value.get("add")
    remove = value.get("remove")
    if not isinstance(module, str) or not module.replace(".", "").isidentifier():
        return None
    if add is not None and (not isinstance(add, str) or not add.isidentifier()):
        return None
    if remove is not None and (
        not isinstance(remove, str) or not remove.isidentifier()
    ):
        return None
    if add is None and remove is None:
        return None
    return {"module": module, "add": add, "remove": remove}


def _ready(
    spec: OperatorSpec, site: dict, new_code: str, source: str, import_edit=None
) -> dict:
    return {
        "operator": spec.name,
        "status": "ready",
        "reason": None,
        "source": source,
        "site": site,
        "new_code": new_code,
        "variant": new_code,
        "import_edit": import_edit,
        "llm_calls": 0,
    }


def _skip(spec: OperatorSpec, reason: str) -> dict:
    return {
        "operator": spec.name,
        "status": "skipped",
        "reason": reason,
        "source": None,
        "site": None,
        "new_code": None,
        "variant": None,
        "import_edit": None,
        "llm_calls": 0,
    }


def _with_calls(rows: list[dict], used: int) -> list[dict]:
    if rows:
        rows[0]["llm_calls"] = used
    return rows


# if the user’s value is outside the range, skip
# if can handle though rule, uses rule
# if not, use LLM
def decide(
    spec: OperatorSpec,
    sites: list[dict],
    user_value: str | None,
    *,
    model: str,
    explicit: bool,
    files: list[Path],
    root: Path,
) -> list[dict]:
    before = llm_calls()
    # Backend-aware extensions are a union with the original decision path.
    extensions = [site for site in sites if site.get("extension_replacements")]
    if extensions:
        legacy = [site for site in sites if not site.get("extension_replacements")]
        rows = (
            decide(
                spec,
                legacy,
                user_value,
                model=model,
                explicit=explicit,
                files=files,
                root=root,
            )
            if legacy
            else []
        )
        for site in extensions:
            if user_value is not None:
                rows.append(
                    _skip(
                        spec,
                        "Full-call extension requires backend-aware replacements; explicit override was not applied",
                    )
                )
                continue
            for replacement in site["extension_replacements"]:
                code = replacement["new_code"]
                ast.parse(code, mode="eval")
                if _different(site["current"], code):
                    rows.append(
                        _ready(
                            spec,
                            site,
                            code,
                            "backend-aware-rule",
                            replacement.get("import_edit"),
                        )
                    )
        return _with_calls(rows, llm_calls() - before)
    # Keep existing rule-based sites on their original path when new structural
    # sites for the same operator are present in a file.
    regular = [site for site in sites if not site.get("force_model")]
    structural = [site for site in sites if site.get("force_model")]
    groups = [regular, structural] if regular and structural else [sites]
    rows = []
    for group in groups:
        rows.extend(
            _decide_rows(
                spec,
                group,
                user_value,
                model=model,
                explicit=explicit,
                files=files,
                root=root,
            )
        )
    return _with_calls(rows, llm_calls() - before)


def _rule_rows(
    spec: OperatorSpec, sites: list[dict], user_value: str | None
) -> list[dict]:
    rows = []
    targets = sites if user_value is None else sites[:1]
    for site in targets:
        if user_value is None:
            tokens = _alternate_tokens(spec, site)
        else:
            tokens = [user_value]
        if not tokens:
            continue
        for token in tokens:
            if (
                site["role"] in {"placeholder", "substring"}
                and user_value is None
                and spec.name in {"prompt variable", "completions endpoint"}
            ):
                new_code = token
            else:
                new_code = _render_token(spec, site, token)
            if not _different(site["current"], new_code):
                continue
            rows.append(_ready(spec, site, new_code, "rule"))
    return rows


def _llm_rows(
    spec: OperatorSpec, chosen: list[dict], user_value: str | None
) -> list[dict]:
    rows = []
    for item in chosen:
        site = item["site"]
        new_code = item["replacement"]
        if user_value is not None:
            new_code = _render_token(spec, site, user_value)
        elif not site.get("expression_mutation") and site["role"] not in {
            "callee",
            "keyword",
            "placeholder",
            "substring",
        }:
            new_code = _render_token(spec, site, _bare_text(new_code))
        if site.get("expression_mutation") and not _valid_structural(site, new_code):
            continue
        if (
            spec.name == "prompt variable"
            and not site.get("expression_mutation")
            and not _valid_placeholder_edit(site, new_code)
        ):
            continue
        if spec.name == "prompt template" and not _preserves_placeholders(
            site, new_code
        ):
            continue
        if (
            spec.kind == "number"
            and user_value is None
            and not _in_bounds(spec, new_code.strip().strip("'\""))
        ):
            continue
        if spec.name == "stop sequence" and not _is_string_list(new_code):
            continue
        if (
            not site.get("expression_mutation")
            and spec.domain
            and not spec.open_ended
            and site_role_is_closed(spec, site)
            and not _in_domain(spec, new_code)
        ):
            continue
        if not _different(site["current"], new_code):
            continue
        import_edit = (
            site.get("required_import")
            if site.get("expression_mutation")
            else item["import_edit"]
        )
        rows.append(_ready(spec, site, new_code, "llm", import_edit))
    return rows


def _valid_placeholder_edit(site: dict, code: str) -> bool:
    try:
        old = ast.literal_eval(site["current"])
        new = ast.literal_eval(code)
    except (ValueError, SyntaxError):
        return False
    if not isinstance(old, str) or not isinstance(new, str):
        return False
    slots = r"(?<!\{)\{[^{}]+\}(?!\})"
    return (
        bool(re.search(slots, old))
        and re.split(slots, old) == re.split(slots, new)
        and re.findall(slots, old) != re.findall(slots, new)
    )


def _valid_structural(site: dict, code: str) -> bool:
    try:
        expression = ast.parse(code, mode="eval").body
    except (SyntaxError, ValueError):
        return False
    kind = site.get("structural_mutation")
    if kind == "message_placeholder":
        if isinstance(expression, ast.Tuple) and len(expression.elts) == 2:
            try:
                role, text = ast.literal_eval(expression)
            except (ValueError, TypeError):
                return False
            return (
                isinstance(role, str)
                and role in {"human", "system", "ai"}
                and text == "{" + site["variable_name"] + "}"
            )
        if (
            isinstance(expression, ast.Call)
            and ast.unparse(expression.func) == site["placeholder_callee"]
        ):
            values = {kw.arg: kw.value for kw in expression.keywords}
            if len(values) != len(expression.keywords):
                return False
            if any(
                kw.arg not in {"variable_name", "optional", "n_messages"}
                for kw in expression.keywords
            ):
                return False
            if len(expression.args) > 1 or (
                expression.args and "variable_name" in values
            ):
                return False
            name = (
                expression.args[0] if expression.args else values.get("variable_name")
            )
            try:
                value = ast.literal_eval(name)
                for key, node in values.items():
                    if key != "variable_name":
                        extra = ast.literal_eval(node)
                        if key == "optional" and not isinstance(extra, bool):
                            return False
                        if key == "n_messages" and (
                            type(extra) is not int or extra <= 0
                        ):
                            return False
            except (ValueError, TypeError):
                return False
            return isinstance(value, str) and value.isidentifier()
        return False
    if kind == "missing_retriever_tool":
        if not isinstance(expression, ast.List) or not expression.elts:
            return False
        for call in expression.elts:
            if (
                not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Name)
                or call.func.id != "create_retriever_tool"
            ):
                return False
            if len(call.args) > 3:
                return False
            fields = dict(zip(("retriever", "name", "description"), call.args))
            for kw in call.keywords:
                if (
                    kw.arg not in {"retriever", "name", "description"}
                    or kw.arg in fields
                ):
                    return False
                fields[kw.arg] = kw.value
            retriever = fields.get("retriever")
            if (
                not isinstance(retriever, ast.Name)
                or retriever.id not in site["available_retrievers"]
            ):
                return False
            for name in ("name", "description"):
                node = fields.get(name)
                if (
                    not isinstance(node, ast.Constant)
                    or not isinstance(node.value, str)
                    or not node.value.strip()
                ):
                    return False
        return True
    return False


def _placeholders(text: str) -> set[str]:
    try:
        return {
            field
            for _literal, field, _format, _conversion in Formatter().parse(text)
            if field and re.fullmatch(r"[A-Za-z_]\w*(?:\.\w+|\[[^\[\]]+\])*", field)
        }
    except ValueError:
        return set(
            re.findall(r"(?<!\{)\{([A-Za-z_]\w*)(?:![rsa])?(?::[^{}]*)?\}(?!\})", text)
        )


def _preserves_placeholders(site: dict, code: str) -> bool:
    try:
        old = ast.literal_eval(site["current"])
    except (ValueError, SyntaxError):
        return True  # Existing structural call-based operators retain their path.
    if not isinstance(old, str):
        return True
    try:
        new = ast.literal_eval(code)
    except (ValueError, SyntaxError):
        return False
    return isinstance(new, str) and _placeholders(old) == _placeholders(new)


def _fallback_one(spec: OperatorSpec, sites: list[dict]) -> list[dict]:
    for site in sites:
        kind = site.get("structural_mutation")
        if kind == "message_placeholder":
            code = repr(("human", "{" + site["variable_name"] + "}"))
        elif kind == "missing_retriever_tool":
            name = site["available_retrievers"][0]
            code = f"[create_retriever_tool({name}, 'retrieve_documents', 'Search the available documents for relevant information.')]"
        elif spec.name == "prompt template":
            try:
                text = ast.literal_eval(site["current"])
            except (ValueError, SyntaxError):
                continue
            if not isinstance(text, str):
                continue
            rows = []
            for prefix in (
                "Answer concisely and directly.",
                "Give a clear and detailed response.",
                "Follow the requested output format exactly.",
            ):
                code = repr(prefix + "\n\n" + text)
                rows.append(_ready(spec, site, code, "fallback"))
            return rows
        else:
            continue
        if _valid_structural(site, code) and _different(site["current"], code):
            return [_ready(spec, site, code, "fallback", site.get("required_import"))]
    return []


def _fallback_rows(spec: OperatorSpec, sites: list[dict]) -> list[dict]:
    rows = []
    for site in sites:
        alternatives = structural_alternatives(spec, site)
        if alternatives:
            rows.extend(
                _ready(spec, site, code, "fallback")
                for code in alternatives
                if _different(site["current"], code)
            )
        else:
            rows.extend(_fallback_one(spec, [site]))
    return rows


def _decide_rows(
    spec: OperatorSpec,
    sites: list[dict],
    user_value: str | None,
    *,
    model: str,
    explicit: bool,
    files: list[Path],
    root: Path,
) -> list[dict]:
    if user_value is not None:
        eligible = [
            site
            for site in sites
            if (
                any(
                    _normalize(user_value) == _normalize(value)
                    for value in site["model_variants"]
                )
                if site.get("model_variants")
                else value_allowed(spec, user_value)
            )
        ]
        if not eligible:
            return [
                _skip(
                    spec,
                    f"requested value {user_value!r} is outside the documented range",
                )
            ]
        sites = eligible
    if not sites:
        return [_skip(spec, "not present in the code")]

    if not model and _needs_model(spec, sites, user_value):
        if user_value is not None:
            rows = _rule_rows(
                spec,
                [
                    site
                    for site in sites
                    if not site.get("force_model") and site["role"] != "call"
                ],
                user_value,
            )
        else:
            rows = _fallback_rows(spec, sites)
            if spec.name == "stop sequence":
                rows.extend(_rule_rows(spec, sites, None))
        return rows or [
            _skip(
                spec, "No safe predefined replacement for this site in rules-only mode"
            )
        ]

    if not _needs_model(spec, sites, user_value):
        rows = _rule_rows(spec, sites, user_value)
        if not rows:
            return [_skip(spec, "no alternate value inside the documented range")]
        return rows

    # Inclusive offline path for stop-sequence range tokens (run_fixed and run_buggy).
    # Keeps the LLM path below when no rule tokens are available.
    if user_value is None and spec.name == "stop sequence":
        rows = _rule_rows(spec, sites, None)
        if rows:
            return rows

    feedback = ""
    for _attempt in range(2):
        try:
            chosen = _llm_choose(model, spec, sites, user_value, feedback=feedback)
            rows = _llm_rows(spec, chosen, user_value)
            if rows:
                return rows
            feedback = (
                "Replacement was invalid. Change placeholder variables only, preserving all other prompt text; for structural sites follow the expression guidance."
                if spec.name == "prompt variable"
                else "Replacement was invalid. Follow the site's expression guidance and preserve every existing prompt placeholder."
            )
        except OllamaError as exc:
            feedback = str(exc)
    if user_value is None:
        rows = _fallback_rows(spec, sites)
        if rows:
            return rows
        if spec.name == "stop sequence":
            rows = _rule_rows(spec, sites, None)
            if rows:
                return rows
    return [_skip(spec, f"model decision failed after 2 attempts: {feedback}")]


def site_role_is_closed(spec: OperatorSpec, site: dict) -> bool:
    return spec.kind in {"enum", "bool"} and site["role"] in {
        "value",
        "callee",
        "keyword",
    }
