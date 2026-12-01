"""Writes the front-desk SFT rows (train) and checkpoint items (eval) as JSONL.

python competition/frontdesk/build_dataset.py --out /tmp/frontdesk --train 5000 --eval 600
"""

import argparse
import json
from pathlib import Path

from scenarios import build_scenario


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
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with (args.out / "train.jsonl").open("w") as f:
        for seed in range(args.train):
            s = build_scenario(seed, "train")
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
    n_items = 0
    with (args.out / "eval.jsonl").open("w") as f:
        for seed in range(args.eval):
            for item in eval_items(build_scenario(seed, "eval")):
                f.write(json.dumps(item) + "\n")
                n_items += 1
    print(f"{args.train} train conversations, {n_items} eval checkpoints from {args.eval} conversations")  # noqa: T201


if __name__ == "__main__":
    main()
