"""Rewrites the scenarios' caller lines with an LLM so they read like real callers, keeping every gold-deciding span.

python competition/frontdesk/rewrite.py --split train --n 5000 --out rewrites.jsonl \\
    --base-url https://api.mistral.ai/v1 --model mistral-large-2512 --key-env MISTRAL_API_KEY [--role receptionist]

`--role receptionist` rewrites the receptionist's spoken lines instead (training splits only), so the adapter
cannot key its decisions on one fixed receptionist wording; their anchors are the line's own facts.

One request per conversation. A rewritten line is kept only if every `keep` span survives (case-insensitive),
it adds no digit the original lacks, and it stays one short line; otherwise the template line stands. Output
rows are {id, turn, text}; rerunning skips conversations already in the file.
"""

import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from hard_eval import build_hard
from scenarios import build_refusal, build_scenario

# Disjoint persona pools keep train and eval phrasing from converging on one voice.
PERSONAS = {
    "train": [
        "a busy parent calling between errands, a bit rushed",
        "a polite retiree who speaks in full sentences",
        "a laid-back young caller who talks casually",
        "a small-business owner, direct and efficient",
        "a nervous first-time customer who over-explains a little",
        "someone calling from a noisy car, short phrases",
    ],
    "eval": [
        "a cheerful college student",
        "a tired night-shift nurse, brief and to the point",
        "a chatty neighbor type who adds small talk",
        "a non-native English speaker with simple, slightly formal wording",
    ],
}
PERSONAS["hard"] = PERSONAS["fresh"] = PERSONAS["eval-r"] = PERSONAS["eval"]
PERSONAS["train-r"] = PERSONAS["train"]
STAFF = [
    "a warm, chatty receptionist",
    "a brisk, efficient receptionist",
    "a formal, very polite receptionist",
    "a young, casual receptionist",
    "a calm, reassuring receptionist",
]
BUILDERS = {
    "train": lambda s: build_scenario(s, "train"),
    "eval": lambda s: build_scenario(s, "eval"),
    "train-r": lambda s: build_refusal(s, "train"),
    "eval-r": lambda s: build_refusal(s, "eval"),
    "hard": build_hard,
    "fresh": lambda s: build_hard(s, "fresh"),
}

PROMPT = """You rewrite the caller's lines of a phone call to a {vertical} so they sound like a real person: {persona}.
Keep each line's meaning and intent exactly. Vary the wording freely, as speech, not writing.
Rules for every line:
- It must contain each string in its "keep" list exactly as written (same characters; case may differ).
- Add no new facts: no new names, dates, times, numbers, services or requests.
- One line each, under 40 words.
Return JSON only: {{"lines": [<one string per input line, same order>]}}

Lines:
{lines}"""

STAFF_PROMPT = """You rewrite the receptionist's lines of a phone call at a {vertical} so they sound like {persona}.
Keep each line's meaning exactly: the same facts, the same question or offer. Vary the wording freely, as speech.
Rules for every line:
- It must contain each string in its "keep" list exactly as written (same characters; case may differ).
- Add no new facts: no new names, dates, times, numbers, prices or services.
- One line each, under 40 words.
Return JSON only: {{"lines": [<one string per input line, same order>]}}

Lines:
{lines}"""


def _digits(text: str) -> set[str]:
    return set(re.findall(r"\d+", text))


def normalize(text: str) -> str:
    """Folds typographic quotes to ASCII so a kept span like "o'clock" matches the model's "o’clock"."""
    return text.translate(str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})).strip()


def is_valid(original: str, rewritten: str, keep: list[str]) -> bool:
    if not isinstance(rewritten, str) or not rewritten.strip() or "\n" in rewritten:
        return False
    if len(rewritten.split()) > 45:
        return False
    if not all(k.casefold() in rewritten.casefold() for k in keep):
        return False
    return _digits(rewritten) <= _digits(original)


def _chat(base_url: str, model: str, key: str, prompt: str) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.9,
            "response_format": {"type": "json_object"},
        }
    ).encode()
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read())["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500 or attempt == 7:
                raise
            time.sleep(min(60, 2**attempt) + random.random())
    raise AssertionError("unreachable")


def rewrite_scenario(seed: int, split: str, role: str, base_url: str, model: str, key: str) -> list[dict]:
    scenario = BUILDERS[split](seed)
    wanted = "user" if role == "caller" else "assistant"
    turns = [(i, m) for i, m in enumerate(scenario["messages"]) if m["role"] == wanted and "keep" in m]
    if not turns:
        return []
    personas, prompt = (PERSONAS[split], PROMPT) if role == "caller" else (STAFF, STAFF_PROMPT)
    lines = json.dumps([{"line": m["content"], "keep": m["keep"]} for _, m in turns], indent=1)
    persona = personas[seed % len(personas)]
    reply = json.loads(
        _chat(base_url, model, key, prompt.format(vertical=scenario["vertical"], persona=persona, lines=lines))
    )["lines"]
    if len(reply) != len(turns):
        return []
    return [
        {"id": scenario["id"], "turn": i, "text": normalize(new)}
        for (i, m), new in zip(turns, reply, strict=True)
        if isinstance(new, str) and is_valid(m["content"], normalize(new), m["keep"])
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=sorted(BUILDERS), required=True)
    parser.add_argument("--role", choices=["caller", "receptionist"], default="caller")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--key-env", required=True, help="name of the env var holding the API key")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.role == "receptionist" and not args.split.startswith("train"):
        parser.error("receptionist lines are rewritten for training splits only; evals keep the template wording")
    key = os.environ[args.key_env]

    done = set()
    if args.out.exists():
        done = {json.loads(line)["id"] for line in args.out.read_text().splitlines()}
    ids = {s: BUILDERS[args.split](s)["id"] for s in range(args.n)}
    todo = [s for s in range(args.n) if ids[s] not in done]
    kept = failed = 0
    with args.out.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(rewrite_scenario, s, args.split, args.role, args.base_url, args.model, key): s for s in todo
        }
        for future in as_completed(futures):
            try:
                rows = future.result()
            except Exception as error:  # a failed call leaves the template lines; the rerun retries it
                failed += 1
                print(f"{ids[futures[future]]}: {type(error).__name__}: {error}"[:200])  # noqa: T201
                continue
            # The turn -1 row marks the conversation done even when no line passed the checks.
            for row in [*rows, {"id": ids[futures[future]], "turn": -1, "text": ""}]:
                f.write(json.dumps(row) + "\n")
            f.flush()
            kept += len(rows)
    print(f"{len(todo)} conversations, {kept} lines rewritten, {failed} calls failed")  # noqa: T201


if __name__ == "__main__":
    main()
