"""General instruction-following check: IFEval's 541 prompts, scored with lm-eval's IFEval code.

Needs `lm-eval[ifeval]==0.4.13` (its own venv). Prepare, generate on Modal, then score:
python ifeval_check.py prepare --out ifeval.jsonl
modal run competition/frontdesk/modal_eval.py::gen --in-file ifeval.jsonl --out-file base.json --max-tokens 1280
python ifeval_check.py score --out-file base.json
"""

import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset
from lm_eval.tasks.ifeval.utils import process_results

DATASET = "google/IFEval"


def _docs() -> list[dict]:
    return list(load_dataset(DATASET, split="train"))


def prepare(out: Path) -> None:
    with out.open("w") as f:
        for doc in _docs():
            f.write(json.dumps({"id": doc["key"], "messages": [{"role": "user", "content": doc["prompt"]}]}) + "\n")


def score(out_file: Path) -> dict:
    replies = {r["id"]: r["output"] for r in json.loads(out_file.read_text())["rows"]}
    per_prompt = []
    for doc in _docs():
        text = re.sub(r"</s>$", "", replies[doc["key"]]).strip()
        per_prompt.append(process_results(doc, [text]))
    result = {"n": len(per_prompt)}
    for level in ("strict", "loose"):
        prompts = [r[f"prompt_level_{level}_acc"] for r in per_prompt]
        instructions = [ok for r in per_prompt for ok in r[f"inst_level_{level}_acc"]]
        result[f"prompt_{level}"] = round(sum(prompts) / len(prompts), 4)
        result[f"instruction_{level}"] = round(sum(instructions) / len(instructions), 4)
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
