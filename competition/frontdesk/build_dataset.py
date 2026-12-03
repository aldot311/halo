"""Writes the front-desk SFT rows (train) and checkpoint items (eval) as JSONL.

python competition/frontdesk/build_dataset.py --out /tmp/frontdesk --train 5000 --eval 600 \\
    [--train-refusals 1000 --eval-refusals 100] [--rewrites r.jsonl ...] [--protect hard.jsonl ...] [--anchors a.jsonl]

`--rewrites` takes the caller lines `rewrite.py` produced, keyed by scenario id and turn; a turn without one
keeps its template text. `--protect` names other eval files whose caller lines training must not nearly repeat.
`--anchors` appends anchor.py's general rows, already written in the training row shape, to train.jsonl.
"""

import argparse
import json
from pathlib import Path

from overlap import NEAR_DUPLICATE, caller_lines, find_overlaps
from scenarios import build_refusal, build_scenario


def load_rewrites(paths: list[Path] | Path | None) -> dict[tuple[str, int], str]:
    paths = [paths] if isinstance(paths, Path) else paths or []
    rows = (json.loads(line) for path in paths for line in path.read_text().splitlines())
    return {(r["id"], r["turn"]): r["text"] for r in rows}


def finalize(scenario: dict, rewrites: dict[tuple[str, int], str]) -> dict:
    """Applies the scenario's rewritten lines (caller or receptionist) and drops the rewrite anchors."""
    for turn, message in enumerate(scenario["messages"]):
        if "keep" in message:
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
    parser.add_argument("--train-refusals", type=int, default=0)
    parser.add_argument("--eval-refusals", type=int, default=0)
    parser.add_argument("--rewrites", type=Path, nargs="*")
    parser.add_argument("--protect", type=Path, nargs="*", default=[])
    parser.add_argument("--anchors", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rewrites = load_rewrites(args.rewrites)

    evals = [finalize(build_scenario(seed, "eval"), rewrites) for seed in range(args.eval)]
    evals += [finalize(build_refusal(seed, "eval"), rewrites) for seed in range(args.eval_refusals)]
    n_items = 0
    with (args.out / "eval.jsonl").open("w") as f:
        for scenario in evals:
            for item in eval_items(scenario):
                f.write(json.dumps(item) + "\n")
                n_items += 1

    # A train conversation holding a near duplicate of any eval caller line is dropped, so the eval stays as scored.
    trains = [finalize(build_scenario(seed, "train"), rewrites) for seed in range(args.train)]
    trains += [finalize(build_refusal(seed, "train"), rewrites) for seed in range(args.train_refusals)]
    protected = caller_lines(evals) | caller_lines(
        [json.loads(line) for path in args.protect for line in path.read_text().splitlines()]
    )
    near = {t for t, _, _ in find_overlaps(protected, caller_lines(trains), NEAR_DUPLICATE)}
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
        anchors = args.anchors.read_text().splitlines() if args.anchors else []
        f.writelines(line + "\n" for line in anchors)
    dropped = len(trains) - len(kept)
    print(  # noqa: T201
        f"{len(kept)} train conversations ({dropped} dropped as near duplicates of eval lines), "
        f"{len(anchors)} anchor rows, {n_items} eval checkpoints from {len(evals)} conversations"
    )


if __name__ == "__main__":
    main()
