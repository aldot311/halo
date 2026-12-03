"""Scores a model on the three front-desk eval sets: one command, run inside Halo's vLLM image on one GPU.

python3 competition/frontdesk/evaluate.py                                   # the base model
python3 competition/frontdesk/evaluate.py --adapter gnral1324/<adapter repo> --seed 1 --out /tmp/fd-eval

Decoding is greedy, so the seed changes nothing but the engine's own state. Prints overall and per-call-type
exact-match rates per set; with --out, also writes each set's predictions.
"""

import argparse
import json
from pathlib import Path

from eval_sets import build_eval_sets
from generation import MODEL, generate, versions
from score import parse_turn, score_turn, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", help="LoRA adapter: a Hub repo or a local directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sets = build_eval_sets()
    items = [item for name in sets for item in sets[name]]
    replies = dict(zip((it["id"] for it in items), generate(items, args.adapter, 256, seed=args.seed), strict=True))
    result = {"model": MODEL, "adapter": args.adapter, "seed": args.seed, "versions": versions(), "sets": {}}
    for name, set_items in sets.items():
        rows = [
            {
                "id": it["id"],
                "kind": it["kind"],
                "output": replies[it["id"]],
                **score_turn(parse_turn(replies[it["id"]]), it["gold"]),
            }
            for it in set_items
        ]
        result["sets"][name] = summarize(rows)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{name}-predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if args.out:
        (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
