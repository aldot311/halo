"""General tool-calling check: six single-turn BFCL v4 categories, scored with BFCL's own AST checker.

Needs `bfcl-eval==2026.3.23` (its own venv: it pins numpy 1.26). Prepare, generate on Modal, then score:
python bfcl_check.py prepare --out bfcl.jsonl
modal run competition/frontdesk/modal_eval.py::gen --in-file bfcl.jsonl --out-file base.json --max-tokens 512
python bfcl_check.py score --out-file base.json
"""

import argparse
import json
from pathlib import Path

import bfcl_eval
from bfcl_eval.constants.enums import Language, ModelStyle
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.model_handler.utils import convert_to_tool
from score import TOOL_CALL

DATA = Path(bfcl_eval.__file__).parent / "data"
CATEGORIES = ["simple_python", "multiple", "irrelevance", "live_simple", "live_multiple", "live_irrelevance"]
# BFCL's config for Mistral's function-calling models: tool names with "." are sent with "_" instead.
CHECKER_MODEL = "mistral-small-2506-FC"


def _rows(name: str) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, name.read_text().splitlines())}


def _calls(text: str) -> list[dict]:
    """Every `[TOOL_CALLS]name[ARGS]{...}` in a reply, as BFCL's [{name: arguments}] list."""
    calls = []
    for match in TOOL_CALL.finditer(text):
        try:
            arguments, _ = json.JSONDecoder().raw_decode(text[match.end() :].lstrip())
        except json.JSONDecodeError:
            arguments = None
        calls.append({match.group(1): arguments if isinstance(arguments, dict) else {}})
    return calls


def prepare(out: Path) -> None:
    with out.open("w") as f:
        for category in CATEGORIES:
            for row in _rows(DATA / f"BFCL_v4_{category}.json").values():
                tools = convert_to_tool(row["function"], GORILLA_TO_OPENAPI, ModelStyle.MISTRAL)
                f.write(json.dumps({"id": row["id"], "messages": row["question"][0], "tools": tools}) + "\n")


def score(out_file: Path) -> dict:
    replies = {r["id"]: r["output"] for r in json.loads(out_file.read_text())["rows"]}
    result = {}
    for category in CATEGORIES:
        questions = _rows(DATA / f"BFCL_v4_{category}.json")
        answers = {} if "irrelevance" in category else _rows(DATA / "possible_answer" / f"BFCL_v4_{category}.json")
        passed = 0
        for qid, question in questions.items():
            calls = _calls(replies[qid])
            if "irrelevance" in category:
                passed += not calls  # the right move is to call nothing
                continue
            verdict = ast_checker(
                question["function"], calls, answers[qid]["ground_truth"], Language.PYTHON, category, CHECKER_MODEL
            )
            passed += verdict["valid"]
        result[category] = {"n": len(questions), "accuracy": round(passed / len(questions), 4)}
    result["mean"] = round(sum(r["accuracy"] for r in result.values()) / len(CATEGORIES), 4)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("--out", type=Path, required=True)
    sub.add_parser("score").add_argument("--out-file", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.out)
    else:
        print(json.dumps(score(args.out_file), indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
