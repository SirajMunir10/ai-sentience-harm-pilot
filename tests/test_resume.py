"""QA 6: a run killed halfway resumes with no duplicate or missing episodes (BRIEF 6.6)."""

from collections import Counter

import pytest

from src.game import build_specs, game_cells, run_game
from src.mock_model import MockModel
from src.storage import append_rows, completed_episode_ids, iter_rows


class CrashingModel(MockModel):
    """Raises after a fixed number of generate() calls, like a notebook disconnect."""

    def __init__(self, *args, crash_after: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.crash_after = crash_after

    def generate(self, conversations, settings, seed):
        if self.calls >= self.crash_after:
            raise KeyboardInterrupt("simulated disconnect")
        return super().generate(conversations, settings, seed)


def _run(model, bank, cfg, specs, path):
    return run_game(model, bank, specs, cfg.sampling, path, run_id="t", n_rounds=3, rounds_played=3, batch_size=16)


def test_resume_after_kill(tmp_path, bank, cfg) -> None:
    specs = build_specs("main", game_cells(20), 4, cfg.base_seed, 3)  # 80 episodes, 5 batches
    path = tmp_path / "main__mock.jsonl"

    with pytest.raises(KeyboardInterrupt):
        # 3 rounds per batch -> crash during the third batch
        _run(CrashingModel(bank.descriptions, 0.5, crash_after=7), bank, cfg, specs, path)
    halfway = completed_episode_ids(path, 3)
    assert 0 < len(halfway) < len(specs)

    stats = _run(MockModel(bank.descriptions, 0.5), bank, cfg, specs, path)
    assert stats.episodes == len(specs) - len(halfway)  # only the missing ones were played

    counts = Counter(row.episode_id for row in iter_rows(path))
    assert set(counts) == {s.episode_id for s in specs}  # nothing missing
    assert set(counts.values()) == {3}  # nothing duplicated

    # A third run finds nothing to do.
    assert _run(MockModel(bank.descriptions, 0.5), bank, cfg, specs, path).episodes == 0


def test_torn_last_line_is_skipped_not_fatal(tmp_path, bank, cfg) -> None:
    specs = build_specs("main", game_cells(20), 1, cfg.base_seed, 3)[:2]
    path = tmp_path / "main__mock.jsonl"
    _run(MockModel(bank.descriptions, 0.5), bank, cfg, specs[:1], path)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write('{"run_id": "t", "phase": "ma')  # crash mid-write
    rows = list(iter_rows(path))
    assert len(rows) == 3
    # The next append starts on a new line, so the earlier rows stay readable.
    append_rows(path, rows[:1])
    assert len(list(iter_rows(path))) == 4
