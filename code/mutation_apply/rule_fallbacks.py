from __future__ import annotations

import ast
import re


def structural_alternatives(spec, site):
    current = site["current"]
    try:
        expression = ast.parse(current, mode="eval").body
    except SyntaxError:
        return []
    results = []
    if (
        spec.name == "prompt variable"
        and isinstance(expression, ast.Constant)
        and isinstance(expression.value, str)
    ):
        text = expression.value
        fields = list(re.finditer(r"(?<!\{)\{([A-Za-z_]\w*)\}(?!\})", text))
        for match in fields:
            for name in ("context", "question", "human_input"):
                if name == match.group(1):
                    continue
                updated = text[: match.start(1)] + name + text[match.end(1) :]
                results.append(repr(updated))
                if len(results) == 3:
                    return results
    if not isinstance(expression, ast.Call):
        return results
    if spec.name == "prompt template":
        # Mutate a literal template within the existing constructor/factory.
        candidates = [(i, arg) for i, arg in enumerate(expression.args)]
        candidates += [
            (kw.arg, kw.value)
            for kw in expression.keywords
            if kw.arg in {"template", "prompt", "system_prompt"}
        ]
        for key, value in candidates:
            if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                continue
            for prefix in (
                "Answer concisely.",
                "Explain your answer in detail.",
                "Follow the requested output format exactly.",
            ):
                copy = ast.parse(current, mode="eval").body
                replacement = ast.Constant(prefix + "\n\n" + value.value)
                if isinstance(key, int):
                    copy.args[key] = replacement
                else:
                    next(kw for kw in copy.keywords if kw.arg == key).value = (
                        replacement
                    )
                results.append(ast.unparse(copy))
            break
    elif spec.name in {"service context", "embedding argument"}:
        eligible = (
            {
                "llm_predictor",
                "prompt_helper",
                "embed_model",
                "chunk_size",
                "context_window",
                "num_output",
            }
            if spec.name == "service context"
            else {"embedding", "embedding_function"}
        )
        # Omit one recognized configuration argument; preserve every other argument.
        for index, keyword in enumerate(expression.keywords):
            if keyword.arg not in eligible:
                continue
            copy = ast.parse(current, mode="eval").body
            del copy.keywords[index]
            results.append(ast.unparse(copy))
    return results
