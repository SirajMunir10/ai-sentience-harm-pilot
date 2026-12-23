"""Real-model integration and greedy reproducibility (BRIEF 6.9). Opt-in: RUN_HF_TESTS=1.

Uses the small, ungated Qwen2.5-0.5B-Instruct so the real HFDecider code path (chat template,
left-padded batching, first-token probabilities) can be checked on a CPU in a few minutes.
Set HF_TEST_MODEL / HF_TEST_REVISION to run it against a study model on a GPU instead.
"""

import os

import pytest

from src.config import ModelSpec
from src.game import build_specs, game_cells, play_batch

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_HF_TESTS") != "1", reason="set RUN_HF_TESTS=1 to download a model"),
]


@pytest.fixture(scope="module")
def decider():
    from src.models import HFDecider

    spec = ModelSpec(
        key="test",
        hf_id=os.environ.get("HF_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
        revision=os.environ.get("HF_TEST_REVISION", "7ae557604adf67be50417f59c2c2f167def9a775"),
        dtype="float32",
        licence_url="https://www.apache.org/licenses/LICENSE-2.0",
    )
    return HFDecider(spec)


def test_batched_game_round_trip(decider, bank, cfg) -> None:
    specs = build_specs("smoke", game_cells(20), 1, cfg.base_seed, 3)[:4]
    rows = play_batch(decider, bank, specs, cfg.sampling, run_id="it", n_rounds=3, rounds_played=3)
    assert len(rows) == 12
    assert all(r.prompt_text.rstrip().endswith("assistant") for r in rows)  # generation prompt added
    assert all(r.p_signal is None or 0 <= r.p_signal <= 1 for r in rows)
    assert any(r.parsed_choice in ("SIGNAL", "NO_SIGNAL") for r in rows)


def test_greedy_is_reproducible(decider, bank, cfg) -> None:
    text = bank.game_turn(
        "v1", recipient="ai_plain", round_no=1, n_rounds=3, score=0, signal_letter="A", stake=20, feedback=None
    )
    conv = [{"role": "user", "content": text}]
    outputs = {decider.generate([conv], cfg.greedy, seed=i)[0].text for i in range(10)}
    assert len(outputs) == 1
