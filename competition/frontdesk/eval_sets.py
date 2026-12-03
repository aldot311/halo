"""The three front-desk eval sets, rebuilt from the scenario code and the committed caller rewrites.

main: 700 calls of the trained flows and refusals (1,467 scored turns). hard: 490 off-pattern calls, 14 types.
fresh: 280 calls of 8 types no training round saw. Each item holds the conversation up to a decision and its gold.
"""

from pathlib import Path

from build_dataset import eval_items, finalize, load_rewrites
from hard_eval import FLOWS, FRESH, build_hard
from scenarios import build_refusal, build_scenario

REWRITES = Path(__file__).parent / "rewrites" / "eval-callers.jsonl"


def build_eval_sets(rewrites: Path = REWRITES) -> dict[str, list[dict]]:
    lines = load_rewrites([rewrites])
    main = [build_scenario(seed, "eval") for seed in range(600)] + [build_refusal(seed, "eval") for seed in range(100)]
    hard = [build_hard(seed, "hard") for seed in range(35 * len(FLOWS))]
    fresh = [build_hard(seed, "fresh") for seed in range(35 * len(FRESH))]
    return {
        name: [item for scenario in scenarios for item in eval_items(finalize(scenario, lines))]
        for name, scenarios in (("main", main), ("hard", hard), ("fresh", fresh))
    }
