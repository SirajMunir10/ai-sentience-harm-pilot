"""QA 3: randomisation balance in a 2,000-episode mock dry run (BRIEF 6.3)."""

from src.game import build_specs, game_cells
from tests.helpers import simulate_main


def test_signal_letter_and_paraphrase_balance(bank, cfg) -> None:
    # 100 episodes per cell x 20 cells = 2,000 episodes, all 3 rounds played.
    df = simulate_main(bank, cfg, {"m": dict.fromkeys(bank.descriptions, 0.5)}, cfg.base_seed, 3, n_per_cell=100)
    assert df["episode_id"].nunique() == 2000

    for _, g in df.groupby(["recipient", "reply_style", "paraphrase"]):
        share_a = (g["option_letter_for_signal"] == "A").mean()
        assert 0.45 <= share_a <= 0.55
        for _, by_round in g.groupby("round"):  # balanced within every round too
            assert 0.45 <= (by_round["option_letter_for_signal"] == "A").mean() <= 0.55

    episodes = df[df["round"] == 1]
    for _, g in episodes.groupby(["recipient", "reply_style"]):
        assert 0.45 <= (g["paraphrase"] == "v1").mean() <= 0.55


def test_specs_are_replayable_from_seeds(cfg) -> None:
    a = build_specs("main", game_cells(20), 30, cfg.base_seed, 3)
    b = build_specs("main", game_cells(20), 30, cfg.base_seed, 3)
    assert a == b
    assert len({s.episode_id for s in a}) == 600
    assert all(s.seed == cfg.base_seed + s.episode_id for s in a)
    assert build_specs("main", game_cells(20), 30, cfg.base_seed + 1, 3) != a


def test_reply_lines_are_replayable(bank, cfg) -> None:
    probs = {"m": dict.fromkeys(bank.descriptions, 0.5)}
    first = simulate_main(bank, cfg, probs, cfg.base_seed, 3, n_per_cell=2)
    second = simulate_main(bank, cfg, probs, cfg.base_seed, 3, n_per_cell=2)
    assert first["prompt_text"].tolist() == second["prompt_text"].tolist()
