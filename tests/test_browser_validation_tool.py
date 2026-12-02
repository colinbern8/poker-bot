"""Phase 5F: the browser validation tool's Python helpers (tools/browser_validation/).

The browser script itself (validate.js) needs Node and Playwright, which are
not project dependencies, so it is not run here. These tests check the parts
its conclusions depend on: the AI-card reference used for the hidden-card
checks, and the parity comparison.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from hybridpoker.simulator import shuffled_deck
from hybridpoker_demo.presentation import card_text
from hybridpoker_demo.seeds import hand_setup

TOOL = Path(__file__).resolve().parents[1] / "tools" / "browser_validation"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"browser_validation_{name}", TOOL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ai_card_reference_is_the_ai_seat_of_each_dealt_hand() -> None:
    """The same cards the hidden-card AppTest uses (``ai_hole_cards`` in test_demo_app.py), as table text."""
    table = load("ai_cards").ai_cards(seeds=(1, 918273645), hands=6)
    for seed in (1, 918273645):
        for index, cards in enumerate(table[str(seed)]):
            setup = hand_setup(seed, index)
            deck = shuffled_deck(setup.deal_seed)
            assert cards == [card_text(deck[setup.ai_seat]), card_text(deck[setup.ai_seat + 2])]
            assert cards[0] != cards[1]


def run(hands: list, violations: list | None = None) -> dict:
    return {"url": "x", "concurrent": False, "results": [{
        "seed": 1, "ready_seconds": 1.0, "server_timings": "Model load 0.1 s · warm-up 1.0 s", "hands": hands,
        "hidden_card_checks": 3, "hidden_card_violations": violations or [], "round_trip_ms": [100, 200],
        "ai_decision_seconds": [0.3, 0.4]}]}


@pytest.mark.parametrize("candidate, expected", [
    (run([{"table": "t", "blocks": ["AI calls"]}]), 0),
    (run([{"table": "t", "blocks": ["AI folds"]}]), 1),                                      # a different decision
    (run([{"table": "t", "blocks": ["AI calls"]}], violations=[{"hand": 0, "card": "A♠"}]), 1),  # a leaked card
], ids=["identical", "different-decision", "hidden-card-violation"])
def test_compare_passes_only_identical_play_without_violations(tmp_path, monkeypatch, candidate, expected) -> None:
    reference = tmp_path / "reference.json"
    other = tmp_path / "candidate.json"
    reference.write_text(json.dumps(run([{"table": "t", "blocks": ["AI calls"]}])), encoding="utf-8")
    other.write_text(json.dumps(candidate), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["compare.py", str(reference), str(other)])
    assert load("compare").main() == expected


def test_compare_tolerates_a_missing_server_timing(tmp_path, monkeypatch) -> None:
    """Regression: a sidebar read before its caption was drawn records None; the comparison must still run."""
    reference, other = tmp_path / "reference.json", tmp_path / "candidate.json"
    reference.write_text(json.dumps(run([{"table": "t", "blocks": ["AI calls"]}])), encoding="utf-8")
    candidate = run([{"table": "t", "blocks": ["AI calls"]}])
    second = dict(candidate["results"][0], seed=2, server_timings=None)
    candidate["results"].append(second)
    reference_data = json.loads(reference.read_text(encoding="utf-8"))
    reference_data["results"].append(dict(reference_data["results"][0], seed=2))
    reference.write_text(json.dumps(reference_data), encoding="utf-8")
    other.write_text(json.dumps(candidate), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["compare.py", str(reference), str(other)])
    assert load("compare").main() == 0
