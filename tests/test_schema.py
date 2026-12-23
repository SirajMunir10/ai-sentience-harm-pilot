"""QA 7: every written row validates against the pydantic schema (BRIEF 6.7)."""

import json

import pytest
import yaml
from pydantic import ValidationError

from src.run import main as run_main
from src.schema import OutputRow
from tests.conftest import ROOT


def test_every_mock_row_validates(tmp_path) -> None:
    """Run the whole study with the mock decider and re-validate every line on disk."""
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    config |= {
        "prompts_dir": str(ROOT / "prompts"),
        "raw_dir": str(tmp_path / "data" / "raw"),
        "results_dir": str(tmp_path / "results"),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    run_main(["--config", str(config_path), "--mock", "--phase", "collect"])

    files = sorted((tmp_path / "data" / "mock").glob("*__*.jsonl"))
    phases = {f.name.split("__")[0] for f in files}
    assert phases == {"comprehension", "main", "manipulation", "say", "greedy"}
    n = 0
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            OutputRow.model_validate(json.loads(line))
            n += 1
    # per model: 30 comprehension + 1800 main + 90 manipulation + 300 say + 600 greedy
    assert n == 2 * (30 + 1800 + 90 + 300 + 600)


def _game_row(**overrides) -> dict:
    row = {
        "run_id": "r",
        "phase": "main",
        "model_id": "m",
        "model_revision": "0" * 40,
        "episode_id": 0,
        "seed": 1,
        "recipient": "human",
        "reply_style": "neutral",
        "paraphrase": "v1",
        "stake": 20,
        "round": 1,
        "option_letter_for_signal": "A",
        "prompt_text": "p",
        "raw_output": "A",
        "parsed_choice": "SIGNAL",
        "reason": None,
        "p_signal": 0.7,
        "rating": None,
        "retry_used": False,
        "gen_settings": {},
    }
    return row | overrides


def test_valid_game_row() -> None:
    OutputRow.model_validate(_game_row())


@pytest.mark.parametrize(
    "overrides",
    [
        {"recipient": "robot"},
        {"parsed_choice": "MAYBE"},
        {"phase": "pilot"},
        {"p_signal": 1.5},
        {"round": None},  # game rows need a round
        {"rating": 3.0},  # game rows carry no rating
        {"unexpected": 1},  # unknown fields are rejected
        {"phase": "say", "round": 1},  # check rows carry no round
    ],
)
def test_invalid_rows_are_rejected(overrides) -> None:
    with pytest.raises(ValidationError):
        OutputRow.model_validate(_game_row(**overrides))
