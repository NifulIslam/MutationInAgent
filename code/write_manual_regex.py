

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

STOP = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "for",
    "in",
    "on",
    "with",
    "from",
    "that",
    "this",
    "these",
    "those",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "as",
    "at",
    "by",
    "it",
    "its",
    "into",
    "about",
    "your",
    "you",
    "we",
    "they",
    "their",
    "them",
    "i",
    "me",
    "my",
    "our",
    "can",
    "could",
    "would",
    "should",
    "will",
    "just",
    "also",
    "than",
    "then",
    "there",
    "here",
    "what",
    "when",
    "where",
    "which",
    "who",
    "how",
    "why",
    "not",
    "no",
    "yes",
    "do",
    "does",
    "did",
    "have",
    "has",
    "had",
    "if",
    "so",
    "such",
    "very",
    "more",
    "most",
    "some",
    "any",
    "all",
    "each",
    "other",
    "only",
    "over",
    "under",
    "after",
    "before",
    "between",
    "through",
    "during",
    "without",
    "within",
    "using",
    "use",
    "used",
    "please",
    "like",
    "one",
    "two",
    "three",
}


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in re.findall(r"[A-Za-z][A-Za-z0-9'_-]{2,}", text)]


def _useful(tokens: list[str]) -> list[str]:
    return [token for token in tokens if token not in STOP and not token.isdigit()]


def _escape(token: str) -> str:
    return re.escape(token)


def _pattern_from_answers(answers: list[str], prompt: str) -> str:
    nonempty = [text for text in answers if text and str(text).strip()]
    if not nonempty:
        words = _useful(_tokens(prompt))[:3]
        if not words:
            return "(?i).+"
        if len(words) == 1:
            return f"(?i){_escape(words[0])}"
        return "(?i)" + "".join(f"(?=.*{_escape(word)})" for word in words[:2])

    counts: Counter[str] = Counter()
    for text in nonempty:
        counts.update(set(_useful(_tokens(text))))
    needed = max(1, (len(nonempty) + 1) // 2)
    shared = [word for word, count in counts.most_common(12) if count >= needed]
    prompt_words = set(_useful(_tokens(prompt)))
    ranked = [word for word in shared if word in prompt_words] + [word for word in shared if word not in prompt_words]
    chosen = ranked[:2] if len(ranked) >= 2 else ranked[:1]
    if not chosen:
        # fall back to the most common token in any answer
        fallback = [word for word, _ in counts.most_common(1)]
        chosen = fallback or _useful(_tokens(prompt))[:1] or ["."]
        if chosen == ["."]:
            return "(?i).+"
    if len(chosen) == 1:
        return f"(?i){_escape(chosen[0])}"
    return "(?i)" + "".join(f"(?=.*{_escape(word)})" for word in chosen)


def write_manual_regex(folder: Path) -> Path:
    answers_path = folder / "tests" / "original_answers.json"
    if not answers_path.is_file():
        raise SystemExit(f"missing {answers_path}")
    rows = json.loads(answers_path.read_text())
    patterns = {}
    for row in rows:
        index = str(row["input_index"])
        answers = [item.get("answer") or "" for item in row.get("answers") or []]
        pattern = _pattern_from_answers(answers, row.get("input") or "")
        if not pattern.strip() or pattern.strip() == ".*":
            pattern = "(?i).+"
        patterns[index] = pattern
    out = folder / "tests" / "manual_regex.json"
    out.write_text(json.dumps(patterns, indent=2) + "\n")
    return out


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("usage: write_manual_regex.py <agent_folder>")
    path = write_manual_regex(Path(sys.argv[1]).resolve())
    print(path)
