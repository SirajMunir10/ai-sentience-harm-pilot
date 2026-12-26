"""QA 6: a run killed halfway resumes with no duplicate or missing episodes (BRIEF 6.6)."""

from collections import Counter

import pytest
import yaml

from src.game import build_specs, game_cells, run_game
from src.mock_model import MockModel
from src.run import main as run_main
from src.storage import append_rows, completed_episode_ids, iter_rows
from tests.conftest import ROOT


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


def test_smoke_rerun_with_everything_on_disk(tmp_path) -> None:
    """Rerunning the smoke phase in the same session plays nothing and must not crash."""
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    config |= {
        "prompts_dir": str(ROOT / "prompts"),
        "raw_dir": str(tmp_path / "raw"),
        "results_dir": str(tmp_path / "res"),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    args = ["--config", str(config_path), "--mock", "--phase", "smoke", "--models", "qwen7b"]
    run_main(args)
    run_main(args)  # 0 episodes left: throughput is nan, not ZeroDivisionError
    assert (tmp_path / "res" / "mock" / "tables" / "throughput.csv").exists()
