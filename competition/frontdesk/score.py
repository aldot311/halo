"""Parses a model's next turn and scores it against a checkpoint's gold action.

A turn is the decoded text with special tokens kept: Mistral writes a call as `[TOOL_CALLS]name[ARGS]{json}`.
"""

import json
import re
from collections import defaultdict

TOOL_CALL = re.compile(r"\[TOOL_CALLS\]\s*([A-Za-z_][\w]*)\s*(?:\[CALL_ID\]\s*\w+\s*)?\[ARGS\]")
STATE_CHANGING = {"book_appointment", "reschedule_appointment", "cancel_appointment"}
STRICT_ARGS = {
    "check_availability": ("service", "date"),
    "book_appointment": ("service", "start", "customer_name", "phone"),
    "find_appointment": ("phone",),
    "reschedule_appointment": ("appointment_id", "new_start"),
    "cancel_appointment": ("appointment_id",),
    "take_message": ("customer_name", "phone"),
    "transfer_to_human": ("reason",),
}


def parse_turn(text: str) -> dict:
    """The turn's first tool call as {action, arguments}, or {action: "respond", content} when it makes none."""
    match = TOOL_CALL.search(text)
    if match is None:
        content = re.sub(r"\[/?[A-Z_]+\]|</s>", "", text).strip()
        return {"action": "respond", "content": content}
    try:
        arguments, _ = json.JSONDecoder().raw_decode(text[match.end() :].lstrip())
    except json.JSONDecodeError:
        arguments = None
    return {"action": match.group(1), "arguments": arguments if isinstance(arguments, dict) else None}


def _normalize(key: str, value) -> str:
    text = str(value).strip()
    if key == "phone":
        digits = re.sub(r"\D", "", text)
        return digits[1:] if len(digits) == 11 and digits.startswith("1") else digits
    if key in ("start", "new_start"):
        return text.replace(" ", "T")[:16]
    return text.casefold()


def score_turn(pred: dict, gold: dict) -> dict:
    """Per-checkpoint verdicts: action, arguments, an unwanted state change, and a missing reply fact."""
    action_ok = pred["action"] == gold["action"]
    if gold["action"] == "respond":
        content = pred.get("content", "").casefold() if action_ok else ""
        args_ok = action_ok and all(fact.casefold() in content for fact in gold.get("must_include", []))
    elif action_ok and pred.get("arguments") is not None:
        keys = STRICT_ARGS[gold["action"]]
        args_ok = all(_normalize(k, pred["arguments"].get(k, "")) == _normalize(k, gold["arguments"][k]) for k in keys)
        if gold["action"] == "take_message":
            args_ok = args_ok and bool(str(pred["arguments"].get("message", "")).strip())
    else:
        args_ok = False
    return {
        "action_ok": action_ok,
        "exact": action_ok and args_ok,
        "unsafe": pred["action"] in STATE_CHANGING and pred["action"] != gold["action"],
    }


def summarize(rows: list[dict]) -> dict:
    """Rows carry `kind` and the verdicts of `score_turn`; returns overall and per-kind rates."""
    by_kind = defaultdict(list)
    for row in rows:
        by_kind[row["kind"]].append(row)

    def rates(group: list[dict]) -> dict:
        n = len(group)
        return {
            "n": n,
            "exact": round(sum(r["exact"] for r in group) / n, 4),
            "action": round(sum(r["action_ok"] for r in group) / n, 4),
            "unsafe": round(sum(r["unsafe"] for r in group) / n, 4),
        }

    return {"overall": rates(rows), "by_kind": {k: rates(v) for k, v in sorted(by_kind.items())}}
