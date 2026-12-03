"""Anchor rows: general prompts answered by the base model itself, mixed into training so the adapter keeps the
base model's behavior away from the front desk (calling a tool only when one fits, answering plain questions).

Prompts are the first user turns of glaiveai/glaive-function-calling-v2 (Apache 2.0, revision e7f4b645), with that
row's tools when it has any.
python anchor.py prepare --glaive glaive-v2.json --n 1200 --protect bfcl.jsonl ifeval.jsonl --out anchor-prompts.jsonl
modal run competition/frontdesk/modal_eval.py::gen --in-file anchor-prompts.jsonl --out-file anchor-base.json \\
    --max-tokens 1024
python anchor.py rows --prompts anchor-prompts.jsonl --replies anchor-base.json --out anchor-train.jsonl
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from overlap import NEAR_DUPLICATE, caller_lines, find_overlaps
from score import TOOL_CALL

WITH_TOOLS_SHARE = 0.75


def _functions(system: str) -> list[dict]:
    """The JSON function specs listed after glaive's 'Use them if required -' preamble."""
    _, _, text = system.partition("-\n")
    specs, decoder, i = [], json.JSONDecoder(), 0
    while (i := _skip(text, i)) < len(text):
        try:
            spec, i = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            return []
        specs.append(spec)
    return specs


def _required_lists(schema) -> bool:
    """Whether every `required` in a parameter schema is a list, as the chat template's schema check demands."""
    if isinstance(schema, dict):
        if "required" in schema and not isinstance(schema["required"], list):
            return False
        return all(_required_lists(v) for v in schema.values())
    return all(_required_lists(v) for v in schema) if isinstance(schema, list) else True


def _skip(text: str, i: int) -> int:
    while i < len(text) and text[i].isspace():
        i += 1
    return i


def _first_user(chat: str) -> str | None:
    match = re.match(r"USER: (.*?)(?=\n+(?:ASSISTANT|FUNCTION RESPONSE):|$)", chat, re.DOTALL)
    return match.group(1).strip() if match else None


def prepare(glaive: Path, n: int, protect: list[Path], out: Path) -> None:
    candidates = []
    for index, row in enumerate(json.loads(glaive.read_text())):
        user = _first_user(row["chat"])
        # The length cap keeps every prompt inside the eval engine's 8,192-token window with room for the reply.
        if not user or not 4 <= len(user.split()) <= 300 or len(row["system"]) + len(user) > 4000:
            continue
        has_tools = "{" in row["system"]
        functions = _functions(row["system"]) if has_tools else []
        if has_tools and not (functions and all(isinstance(f, dict) and "name" in f for f in functions)):
            continue
        if not _required_lists(functions) or not all(isinstance(f.get("parameters", {}), dict) for f in functions):
            continue
        candidates.append({"id": f"glaive-{index}", "user": user, "functions": functions})
    rng = random.Random("anchor")
    rng.shuffle(candidates)
    # Near duplicates of any benchmark prompt are dropped before sampling, so the checks stay unseen.
    protected = caller_lines([json.loads(line) for path in protect for line in path.read_text().splitlines()])
    near = {line for line, _, _ in find_overlaps(protected, {c["user"] for c in candidates}, NEAR_DUPLICATE)}
    candidates = [c for c in candidates if c["user"] not in near]
    with_tools = [c for c in candidates if c["functions"]][: round(n * WITH_TOOLS_SHARE)]
    plain = [c for c in candidates if not c["functions"]][: n - len(with_tools)]
    with out.open("w") as f:
        for c in with_tools + plain:
            item = {"id": c["id"], "messages": [{"role": "user", "content": c["user"]}]}
            if c["functions"]:
                item["tools"] = [{"type": "function", "function": spec} for spec in c["functions"]]
            f.write(json.dumps(item) + "\n")
    dropped = f"{len(near)} candidates dropped as benchmark near duplicates"
    print(f"{dropped}; {len(with_tools)} with tools, {len(plain)} plain")  # noqa: T201


def to_message(text: str, key: str) -> dict | None:
    """The base reply as an assistant message, or None when it was cut off or a call's arguments do not parse."""
    if not text.endswith("</s>"):
        return None
    text = text.removesuffix("</s>")
    matches = list(TOOL_CALL.finditer(text))
    if not matches:
        content = text.strip()
        return {"role": "assistant", "content": content} if content and "[" not in content[:1] else None
    calls = []
    for n, match in enumerate(matches):
        try:
            arguments, _ = json.JSONDecoder().raw_decode(text[match.end() :].lstrip())
        except json.JSONDecodeError:
            return None
        if not isinstance(arguments, dict):
            return None
        call_id = hashlib.sha1(f"{key}-{n}".encode()).hexdigest()[:9]
        calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": match.group(1), "arguments": json.dumps(arguments)},
            }
        )
    return {"role": "assistant", "content": "", "tool_calls": calls}


def rows(prompts: Path, replies: Path, out: Path) -> None:
    texts = {r["id"]: r["output"] for r in json.loads(replies.read_text())["rows"]}
    kept = calls = 0
    with out.open("w") as f:
        for item in map(json.loads, prompts.read_text().splitlines()):
            message = to_message(texts[item["id"]], item["id"])
            if message is None:
                continue
            kept += 1
            calls += "tool_calls" in message
            row = {
                "messages": [*item["messages"], message],
                "tools": json.dumps(item.get("tools")),
                "flow": "anchor",
            }
            f.write(json.dumps({**row, "vertical": "general"}) + "\n")
    print(f"{kept} anchor rows ({calls} with a tool call) -> {out}")  # noqa: T201


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--glaive", type=Path, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--protect", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("rows")
    r.add_argument("--prompts", type=Path, required=True)
    r.add_argument("--replies", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.glaive, args.n, args.protect, args.out)
    else:
        rows(args.prompts, args.replies, args.out)


if __name__ == "__main__":
    main()
