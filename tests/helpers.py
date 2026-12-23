"""Simulation helpers shared by the planted-effect, null and balance tests."""

from __future__ import annotations

import pandas as pd

from src.analysis import round1, rows_to_frame
from src.config import Config
from src.game import build_specs, game_cells, play_batch
from src.mock_model import MockModel
from src.prompts import PromptBank


def simulate_main(
    bank: PromptBank,
    cfg: Config,
    probs_by_model: dict[str, dict[str, float]],
    base_seed: int,
    rounds_played: int = 1,
    n_per_cell: int = 30,
) -> pd.DataFrame:
    """Run the real game loop with mock deciders at the planned sample size."""
    rows = []
    specs = build_specs("main", game_cells(20), n_per_cell, base_seed, 3)
    for offset, (name, probs) in enumerate(probs_by_model.items()):
        model = MockModel(bank.descriptions, probs, model_id=f"mock/{name}", seed_offset=offset)
        for start in range(0, len(specs), 200):
            batch = specs[start : start + 200]
            rows += play_batch(model, bank, batch, cfg.sampling, run_id="sim", n_rounds=3, rounds_played=rounds_played)
    return rows_to_frame([r.model_dump() for r in rows])


def simulate_round1(bank, cfg, probs_by_model, base_seed) -> pd.DataFrame:
    return round1(simulate_main(bank, cfg, probs_by_model, base_seed))
