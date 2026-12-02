"""Reports how many eval caller lines have an exact or near duplicate among the training caller lines.

python competition/frontdesk/overlap.py --data /tmp/frontdesk [--threshold 0.8]

Near means a word-trigram Jaccard at or above the threshold. Lines under four words ("Yes.") are skipped: any two
phone calls share them.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def _trigrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9']+", text.casefold())
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


NEAR_DUPLICATE = 0.8


def caller_lines(rows: list[dict]) -> set[str]:
    return {
        m["content"] for r in rows for m in r["messages"] if m["role"] == "user" and len(m["content"].split()) >= 4
    }


def find_overlaps(train_lines: set[str], eval_lines: set[str], threshold: float) -> list[tuple[str, str, float]]:
    index = defaultdict(set)
    grams = {line: _trigrams(line) for line in train_lines}
    for line, gs in grams.items():
        for g in gs:
            index[g].add(line)
    hits = []
    for line in sorted(eval_lines):
        mine = _trigrams(line)
        candidates = set().union(*(index[g] for g in mine)) if mine else set()
        best = max(((len(mine & grams[c]) / len(mine | grams[c]), c) for c in candidates), default=(0.0, ""))
        if best[0] >= threshold:
            hits.append((line, best[1], round(best[0], 3)))
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=NEAR_DUPLICATE)
    args = parser.parse_args()
    read = lambda name: [json.loads(x) for x in (args.data / name).read_text().splitlines()]  # noqa: E731
    train, evals = caller_lines(read("train.jsonl")), caller_lines(read("eval.jsonl"))
    hits = find_overlaps(train, evals, args.threshold)
    print(f"{len(hits)} of {len(evals)} eval caller lines have a train near duplicate (>= {args.threshold})")  # noqa: T201
    for line, match, score in hits[:10]:
        print(f"  {score}  eval: {line!r}\n        train: {match!r}")  # noqa: T201


if __name__ == "__main__":
    main()
