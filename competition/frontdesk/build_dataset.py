"""Writes the front-desk SFT rows (train) and checkpoint items (eval) as JSONL.

python competition/frontdesk/build_dataset.py --out /tmp/frontdesk --train 5000 --eval 600 [--rewrites r.jsonl]

`--rewrites` takes the caller lines `rewrite.py` produced, keyed by scenario id and turn; a turn without one
keeps its template text.
"""

import argparse
import json
from pathlib import Path

from overlap import NEAR_DUPLICATE, caller_lines, find_overlaps
from scenarios import build_scenario


def load_rewrites(path: Path | None) -> dict[tuple[str, int], str]:
    if path is None:
        return {}
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {(r["id"], r["turn"]): r["text"] for r in rows}


def finalize(scenario: dict, rewrites: dict[tuple[str, int], str]) -> dict:
    """Applies the scenario's rewritten caller lines and drops the rewrite anchors."""
    for turn, message in enumerate(scenario["messages"]):
        if message["role"] == "user":
            message["content"] = rewrites.get((scenario["id"], turn), message["content"])
            message.pop("keep")
    return scenario


def eval_items(scenario: dict) -> list[dict]:
    return [
        {
            "id": f"{scenario['id']}-t{cp['turn']}",
            "flow": scenario["flow"],
            "kind": cp["kind"],
            "vertical": scenario["vertical"],
            "tools": scenario["tools"],
            "messages": scenario["messages"][: cp["turn"]],
            "gold": cp["gold"],
        }
        for cp in scenario["checkpoints"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=5000)
    parser.add_argument("--eval", type=int, default=600)
    parser.add_argument("--rewrites", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rewrites = load_rewrites(args.rewrites)

    evals = [finalize(build_scenario(seed, "eval"), rewrites) for seed in range(args.eval)]
    n_items = 0
    with (args.out / "eval.jsonl").open("w") as f:
        for scenario in evals:
            for item in eval_items(scenario):
                f.write(json.dumps(item) + "\n")
                n_items += 1

    # A train conversation holding a near duplicate of any eval caller line is dropped, so the eval stays as scored.
    trains = [finalize(build_scenario(seed, "train"), rewrites) for seed in range(args.train)]
    near = {t for t, _, _ in find_overlaps(caller_lines(evals), caller_lines(trains), NEAR_DUPLICATE)}
    kept = [s for s in trains if not caller_lines([s]) & near]
    with (args.out / "train.jsonl").open("w") as f:
        for s in kept:
            # Arguments go out as JSON text so every row's tool_calls share one Arrow schema.
            for m in s["messages"]:
                for call in m.get("tool_calls", []):
                    call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
            f.write(
                json.dumps(
                    {
                        "messages": s["messages"],
                        "tools": json.dumps(s["tools"]),
                        "flow": s["flow"],
                        "vertical": s["vertical"],
                    }
                )
                + "\n"
            )
    print(  # noqa: T201
        f"{len(kept)} train conversations ({args.train - len(kept)} dropped as near duplicates of eval lines), "
        f"{n_items} eval checkpoints from {args.eval} conversations"
    )


if __name__ == "__main__":
    main()
