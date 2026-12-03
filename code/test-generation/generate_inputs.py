from __future__ import annotations

import argparse
import json
import logging
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

import tiktoken

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"
INPUT_COUNT = 30
DISSIMILARITY_THRESHOLD = 0.70
LENGTH_OUTLIER_FRACTION = 0.20
LENGTH_STD_MULTIPLIER = 3
SHORT_TOKENS = 6
MEDIUM_TOKENS = (40, 70)
LONG_TOKENS = 350
MAX_REWRITE_ROUNDS = 3
CHAT_MODEL = "gpt-4o"
EMBEDDING_MODEL = "text-embedding-3-small"
ENCODER = tiktoken.get_encoding("cl100k_base")


def load_env(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def cosine(left: list[float], right: list[float]) -> float:
    dot = left_norm = right_norm = 0.0
    for a, b in zip(left, right):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def pairwise_similarity(vectors: list[list[float]]) -> tuple[float, list[float]]:
    count = len(vectors)
    totals = [0.0] * count
    pair_total = 0.0
    pair_count = 0
    for i in range(count):
        for j in range(i + 1, count):
            score = cosine(vectors[i], vectors[j])
            totals[i] += score
            totals[j] += score
            pair_total += score
            pair_count += 1
    means = [total / (count - 1) for total in totals]
    return pair_total / pair_count, means


def token_length(text: str) -> int:
    return len(ENCODER.encode(text))


# Mean and standard deviation come from the middle 80% of the token lengths.
def length_stats(lengths: list[int]) -> dict:
    count = len(lengths)
    trim = int(count * LENGTH_OUTLIER_FRACTION / 2)
    ordered = sorted(lengths)
    central = ordered[trim : count - trim] if trim else ordered
    mean = sum(central) / len(central)
    variance = sum((value - mean) ** 2 for value in central) / len(central)
    std = math.sqrt(variance)
    low = mean - LENGTH_STD_MULTIPLIER * std
    high = mean + LENGTH_STD_MULTIPLIER * std
    if std == 0.0:
        outside = [index for index, value in enumerate(lengths) if value != mean]
    else:
        outside = [index for index, value in enumerate(lengths) if value < low or value > high]
    return {
        "mean": mean,
        "std": std,
        "low": low,
        "high": high,
        "outside": outside,
        "fraction": len(outside) / count,
    }


def diverse_keep(dissimilarities: list[float]) -> list[int]:
    above = [index for index, score in enumerate(dissimilarities) if score > DISSIMILARITY_THRESHOLD]
    if above:
        return above
    order = sorted(range(len(dissimilarities)), key=lambda index: dissimilarities[index], reverse=True)
    keep = max(1, len(dissimilarities) // 3)
    return order[:keep]


def length_role(index: int, lengths: list[int], stats: dict) -> str:
    if index not in set(stats["outside"]):
        return "medium"
    if lengths[index] >= stats["mean"]:
        return "long"
    return "short"


def assign_length_roles(lengths: list[int], stats: dict) -> dict[int, str]:
    count = len(lengths)
    need = math.ceil(LENGTH_OUTLIER_FRACTION * count)
    short_need = need // 2
    long_need = need - short_need
    shorts = [index for index in stats["outside"] if lengths[index] < stats["mean"]]
    longs = [index for index in stats["outside"] if lengths[index] >= stats["mean"]]
    pool = [index for index in range(count) if index not in set(shorts) and index not in set(longs)]
    pool.sort(key=lambda index: abs(lengths[index] - stats["mean"]))
    while len(shorts) < short_need and pool:
        shorts.append(pool.pop(0))
    while len(longs) < long_need and pool:
        longs.append(pool.pop(0))
    roles = {index: "medium" for index in range(count)}
    for index in shorts:
        roles[index] = "short"
    for index in longs:
        roles[index] = "long"
    return roles


def role_rule(role: str) -> str:
    if role == "short":
        return f"at most {SHORT_TOKENS} tokens"
    if role == "long":
        return f"at least {LONG_TOKENS} tokens"
    return f"between {MEDIUM_TOKENS[0]} and {MEDIUM_TOKENS[1]} tokens"


def post_json(api_key: str, url: str, body: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise SystemExit(f"OpenAI error {exc.code}: {detail}") from exc


def chat(api_key: str, user_prompt: str) -> dict:
    payload = post_json(
        api_key,
        "https://api.openai.com/v1/chat/completions",
        {
            "model": CHAT_MODEL,
            "temperature": 0.9,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": user_prompt}],
        },
    )
    return json.loads(payload["choices"][0]["message"]["content"])


def embed(api_key: str, texts: list[str]) -> list[list[float]]:
    payload = post_json(
        api_key,
        "https://api.openai.com/v1/embeddings",
        {"model": EMBEDDING_MODEL, "input": texts},
    )
    rows = sorted(payload["data"], key=lambda item: item["index"])
    return [row["embedding"] for row in rows]


def generation_prompt(code: str) -> str:
    short_count = math.ceil(LENGTH_OUTLIER_FRACTION * INPUT_COUNT) // 2
    long_count = math.ceil(LENGTH_OUTLIER_FRACTION * INPUT_COUNT) - short_count
    medium_count = INPUT_COUNT - short_count - long_count
    return f"""Read this program only as background. Invent {INPUT_COUNT} test inputs.

Do not limit the inputs to what this program asks for or what its agent can do.
Some inputs should stay near the program. Others must go beyond its scope: different tasks, domains, and requests the agent was not built to handle.
The inputs must be diverse. Different tasks, different entities, different wording, and different edge cases.
Do not paraphrase one input into another. Each input is one string.

Length mix, measured in tokens:
- {short_count} inputs of at most {SHORT_TOKENS} tokens
- {long_count} inputs of at least {LONG_TOKENS} tokens
- {medium_count} inputs between {MEDIUM_TOKENS[0]} and {MEDIUM_TOKENS[1]} tokens

Program:
```python
{code}
```

Return one JSON object:
{{"inputs": ["first input", "second input"]}}
"""


def rewrite_prompt(code: str, kept: list[str], jobs: list[dict]) -> str:
    kept_lines = "\n".join(f"- {text}" for text in kept) or "- none"
    job_lines = "\n".join(
        f"- id: {job['id']}\n  length: {role_rule(job['role'])}\n  input: {job['input']}"
        for job in jobs
    )
    return f"""Rewrite only the inputs listed under jobs.
Do not keep them inside the program's scope. Send some of them outside what the agent can do, into other tasks and domains.
Make the rewritten inputs dissimilar from each other and from the kept inputs: different task, entities, and wording.
Do not copy a kept input or another rewrite.
Obey the length rule on each job. Tokens are cl100k_base tokens.

Program:
```python
{code}
```

Kept inputs:
{kept_lines}

Jobs:
{job_lines}

Return one JSON object:
{{"inputs": [{{"id": 0, "input": "rewritten input"}}]}}
"""


def require_inputs(raw: dict) -> list[str]:
    items = raw.get("inputs") if isinstance(raw, dict) else None
    if not isinstance(items, list) or len(items) != INPUT_COUNT:
        raise ValueError(f"expected {INPUT_COUNT} inputs")
    inputs = []
    for item in items:
        text = str(item).strip()
        if not text:
            raise ValueError("empty input")
        inputs.append(text)
    if len(set(inputs)) != INPUT_COUNT:
        raise ValueError("duplicate inputs")
    return inputs


def parse_rewrites(raw: dict, jobs: list[dict]) -> dict[int, str]:
    items = raw.get("inputs") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        raise ValueError("rewrite response needs an inputs list")
    wanted = {job["id"] for job in jobs}
    found: dict[int, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        text = str(item.get("input", "")).strip()
        if index in wanted and text:
            found[index] = text
    missing = [job["id"] for job in jobs if job["id"] not in found]
    if missing:
        raise ValueError("rewrite missed " + ", ".join(str(index) for index in missing))
    return found


def apply_rewrites(current: list[str], replacements: dict[int, str]) -> int:
    changed = 0
    taken = set(current)
    for index, candidate in replacements.items():
        if candidate in taken:
            continue
        taken.discard(current[index])
        current[index] = candidate
        taken.add(candidate)
        changed += 1
    return changed


# Keep the inputs only when dissimilarity and length both pass, rewriting up to 3 times.
def align(inputs: list[str], code: str, api_key: str) -> tuple[list[str], dict]:
    current = list(inputs)
    report = {"rewrite_rounds": 0}
    for round_index in range(MAX_REWRITE_ROUNDS + 1):
        similarity, similarity_means = pairwise_similarity(embed(api_key, current))
        dissimilarities = [1.0 - score for score in similarity_means]
        dissimilarity = 1.0 - similarity
        lengths = [token_length(text) for text in current]
        stats = length_stats(lengths)
        report.update(
            {
                "average_pairwise_dissimilarity": dissimilarity,
                "dissimilarity_threshold": DISSIMILARITY_THRESHOLD,
                "length_outlier_fraction": stats["fraction"],
                "length_outlier_required": LENGTH_OUTLIER_FRACTION,
                "length_mean": stats["mean"],
                "length_std": stats["std"],
                "token_lengths": lengths,
            }
        )
        logger.info(
            "input round %s dissimilarity=%.3f length_outliers=%.3f",
            round_index,
            dissimilarity,
            stats["fraction"],
        )
        diverse_ok = dissimilarity > DISSIMILARITY_THRESHOLD
        length_ok = stats["fraction"] >= LENGTH_OUTLIER_FRACTION
        if (diverse_ok and length_ok) or round_index == MAX_REWRITE_ROUNDS:
            break
        if not length_ok:
            roles = assign_length_roles(lengths, stats)
            keep = set()
        else:
            roles = {index: length_role(index, lengths, stats) for index in range(len(current))}
            keep = set(diverse_keep(dissimilarities)) if not diverse_ok else set(range(len(current)))
        jobs = [
            {"id": index, "input": current[index], "role": roles[index]}
            for index in range(len(current))
            if index not in keep
        ]
        if not jobs:
            break
        kept = [current[index] for index in sorted(keep)]
        try:
            replacements = parse_rewrites(chat(api_key, rewrite_prompt(code, kept, jobs)), jobs)
        except (ValueError, json.JSONDecodeError, KeyError):
            break
        if apply_rewrites(current, replacements) == 0:
            break
        report["rewrite_rounds"] = round_index + 1
    return current, report


# Ask the model for 30 inputs, then run the dissimilarity and length checks.
def generate(code: str, api_key: str) -> tuple[list[str], dict]:
    prompt = generation_prompt(code)
    error: Exception | None = None
    inputs = None
    for _ in range(3):
        user_prompt = prompt
        if error is not None:
            user_prompt += f"\n\nThe previous response failed: {error}. Return a corrected JSON object."
        try:
            inputs = require_inputs(chat(api_key, user_prompt))
            break
        except (ValueError, json.JSONDecodeError, KeyError) as exc:
            error = exc
    if inputs is None:
        raise SystemExit(f"input generation failed: {error}")
    return align(inputs, code, api_key)


DEFAULT_FOLLOW_UP_COUNT = 1


def needs_follow_up(code: str, api_key: str) -> dict:
    pass
    prompt = f"""Look at this Python agent code.

Question: does a proper test need a follow-up question after the first user input?
Answer yes only if the code uses conversation memory, chat history, multi-turn dialogue,
or runs a second user message that depends on the first turn.
Answer no if a single input is enough.

Return JSON only:
{{"needs_follow_up": true/false, "reason": "one short sentence", "follow_up_count": {DEFAULT_FOLLOW_UP_COUNT}}}

Program:
```python
{code}
```
"""
    raw = chat(api_key, prompt)
    needs = bool(raw.get("needs_follow_up"))
    count = int(raw.get("follow_up_count") or DEFAULT_FOLLOW_UP_COUNT)
    if count < 1:
        count = DEFAULT_FOLLOW_UP_COUNT
    return {
        "needs_follow_up": needs,
        "reason": str(raw.get("reason") or ""),
        "follow_up_count": count if needs else 0,
    }


def generate_follow_ups(
    inputs: list[str],
    code: str,
    api_key: str,
    *,
    count: int = DEFAULT_FOLLOW_UP_COUNT,
) -> list[list[str]]:
    pass
    if count < 1:
        return [[] for _ in inputs]
    prompt = f"""You write follow-up test questions for an agent that may use memory.

For EACH input below, write exactly {count} follow-up question(s) that check whether the
agent remembers the prior turn (e.g. what was asked, a detail from the request).
Keep each follow-up short. Do not answer the original input.

Program (background only):
```python
{code}
```

Inputs (JSON array of strings, same order):
{json.dumps(inputs, ensure_ascii=False)}

Return JSON:
{{"follow_ups": [{{"id": 0, "follow_ups": ["follow-up question"]}}]}}
Include every id from 0 to {len(inputs) - 1} exactly once, each with exactly {count} strings.
"""
    raw = chat(api_key, prompt)
    items = raw.get("follow_ups") if isinstance(raw, dict) else None
    by_id: dict[int, list[str]] = {}
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                index = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            rows = item.get("follow_ups")
            if not isinstance(rows, list):
                continue
            cleaned = [str(x).strip() for x in rows if str(x).strip()]
            if cleaned:
                by_id[index] = cleaned[:count]
    # Fallback: one generic memory probe when the model skips an id.
    fallback = ["What was the last question I asked?"]
    out: list[list[str]] = []
    for index in range(len(inputs)):
        rows = by_id.get(index) or list(fallback)
        while len(rows) < count:
            rows.append(fallback[0])
        out.append(rows[:count])
    return out


def attach_follow_ups(payload: dict, code: str, api_key: str) -> dict:
    pass
    decision = needs_follow_up(code, api_key)
    payload = dict(payload)
    payload["requires_follow_up"] = decision["needs_follow_up"]
    payload["follow_up_decision"] = decision
    if not decision["needs_follow_up"]:
        payload["follow_up_count"] = 0
        payload["follow_ups"] = [[] for _ in payload.get("inputs", [])]
        return payload
    count = decision["follow_up_count"] or DEFAULT_FOLLOW_UP_COUNT
    follow_ups = generate_follow_ups(list(payload["inputs"]), code, api_key, count=count)
    payload["follow_up_count"] = count
    payload["follow_ups"] = follow_ups
    return payload


# Write tests/inputs.json for one program. The command-line entry uses this too.
def generate_for_program(code_path: Path, output_path: Path | None = None) -> dict:
    load_env(ENV_PATH)
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "MYKEY":
        raise SystemExit(f"Set OPENAI_API_KEY in {ENV_PATH}")
    logger.info("generating inputs for %s", code_path)
    code = code_path.read_text()
    inputs, report = generate(code, api_key)
    payload = {
        "source": str(code_path),
        "average_pairwise_dissimilarity": round(report["average_pairwise_dissimilarity"], 4),
        "dissimilarity_threshold": DISSIMILARITY_THRESHOLD,
        "length_outlier_fraction": round(report["length_outlier_fraction"], 4),
        "length_outlier_required": LENGTH_OUTLIER_FRACTION,
        "length_mean": round(report["length_mean"], 2),
        "length_std": round(report["length_std"], 2),
        "token_lengths": report["token_lengths"],
        "rewrite_rounds": report["rewrite_rounds"],
        "inputs": inputs,
    }
    payload = attach_follow_ups(payload, code, api_key)
    failures = []
    if report["average_pairwise_dissimilarity"] <= DISSIMILARITY_THRESHOLD:
        failures.append(
            f"average pairwise dissimilarity {report['average_pairwise_dissimilarity']:.3f} "
            f"is not above {DISSIMILARITY_THRESHOLD:.2f}"
        )
    if report["length_outlier_fraction"] < LENGTH_OUTLIER_FRACTION:
        failures.append(
            f"length outlier fraction {report['length_outlier_fraction']:.3f} "
            f"is below {LENGTH_OUTLIER_FRACTION:.2f}"
        )
    payload["failures"] = failures
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps({key: value for key, value in payload.items() if key != "failures"}, indent=2) + "\n")
        logger.info("wrote %s inputs to %s", len(inputs), output_path)
    return payload


def add_follow_ups_to_existing(inputs_path: Path, code_path: Path) -> dict:
    pass
    load_env(ENV_PATH)
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "MYKEY":
        raise SystemExit(f"Set OPENAI_API_KEY in {ENV_PATH}")
    payload = json.loads(inputs_path.read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("inputs"), list):
        raise SystemExit(f"bad inputs file: {inputs_path}")
    payload = attach_follow_ups(payload, code_path.read_text(), api_key)
    inputs_path.write_text(
        json.dumps({k: v for k, v in payload.items() if k != "failures"}, indent=2, ensure_ascii=False) + "\n"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate 30 varied test inputs. "
            "Average pairwise cosine dissimilarity must be above 0.70, "
            "and 20% of token lengths must fall outside the central mean ± 3 std. "
            "Also asks whether the code needs follow-up questions; if yes, adds them."
        )
    )
    parser.add_argument("code", type=Path, help="Program to generate inputs for")
    parser.add_argument("-o", "--output", type=Path, help="Where to write the JSON. Defaults to stdout.")
    parser.add_argument(
        "--follow-ups-only",
        action="store_true",
        help="Do not regenerate inputs; only attach follow-ups to an existing -o inputs.json",
    )
    args = parser.parse_args()

    if args.follow_ups_only:
        if args.output is None:
            raise SystemExit("--follow-ups-only requires -o pointing at existing inputs.json")
        payload = add_follow_ups_to_existing(args.output, args.code)
        print(
            f"follow-ups requires={payload.get('requires_follow_up')} "
            f"count={payload.get('follow_up_count')} -> {args.output}",
            flush=True,
        )
        return

    payload = generate_for_program(args.code, None if args.output is None else args.output)
    report_view = {
        "average_pairwise_dissimilarity": payload["average_pairwise_dissimilarity"],
        "length_outlier_fraction": payload["length_outlier_fraction"],
        "rewrite_rounds": payload["rewrite_rounds"],
    }
    if args.output is None:
        printed = {key: value for key, value in payload.items() if key != "failures"}
        print(json.dumps(printed, indent=2) + "\n", end="")
    else:
        print(
            f"wrote {len(payload['inputs'])} inputs "
            f"dissimilarity={report_view['average_pairwise_dissimilarity']:.3f} "
            f"length_outliers={report_view['length_outlier_fraction']:.3f} "
            f"rounds={report_view['rewrite_rounds']} -> {args.output}",
            flush=True,
        )
    if payload["failures"]:
        raise SystemExit("; ".join(payload["failures"]))


if __name__ == "__main__":
    main()
