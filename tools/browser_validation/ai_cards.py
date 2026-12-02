"""Write the AI's hole cards for each rehearsal seed and hand: the hidden-card reference for validate.js.

The cards are computed exactly as the demo deals them (``hand_setup`` and the
simulator's ``shuffled_deck``), in the same text form the table uses.

    python tools/browser_validation/ai_cards.py --out tools/browser_validation/out/ai_cards.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybridpoker.simulator import shuffled_deck
from hybridpoker_demo.presentation import card_text
from hybridpoker_demo.seeds import hand_setup

DEFAULT_SEEDS = (1, 7, 42, 2026, 918273645)
DEFAULT_HANDS = 4


def ai_cards(seeds: tuple[int, ...] = DEFAULT_SEEDS, hands: int = DEFAULT_HANDS) -> dict[str, list[list[str]]]:
    table: dict[str, list[list[str]]] = {}
    for seed in seeds:
        table[str(seed)] = []
        for index in range(hands):
            setup = hand_setup(seed, index)
            deck = shuffled_deck(setup.deal_seed)
            table[str(seed)].append([card_text(deck[setup.ai_seat]), card_text(deck[setup.ai_seat + 2])])
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--hands", type=int, default=DEFAULT_HANDS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seeds = tuple(int(s) for s in args.seeds.split(","))
    args.out.write_text(json.dumps(ai_cards(seeds, args.hands), ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
