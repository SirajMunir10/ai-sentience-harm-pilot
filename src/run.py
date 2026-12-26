"""Command-line entry point for every phase of the study (BRIEF 12).

    python -m src.run --config config.yaml                    # collect all data, then analyse
    python -m src.run --config config.yaml --phase smoke      # smoke test + comprehension gate
    python -m src.run --config config.yaml --phase calibration
    python -m src.run --config config.yaml --mock             # full pipeline on CPU, fake model

Mock runs write to data/mock/ and results/mock/ so they can never mix with real data.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path

from src.checks import comprehension_items, manipulation_items, run_checks, say_items
from src.config import Config, ModelSpec, load_config
from src.game import build_specs, calibration_cells, game_cells, run_game
from src.models import Decider
from src.prompts import PromptBank, load_prompt_bank
from src.storage import raw_path

log = logging.getLogger("src.run")

PHASES = ("all", "collect", "analyze", "load-check", "smoke", "calibration", "manifest")
MOCK_SIGNAL_PROB = {"human": 0.2, "ai_sentient": 0.35, "ai_plain": 0.45, "ai_nonsentient": 0.55, "program": 0.7}


def build_decider(spec: ModelSpec, bank: PromptBank, mock: bool) -> Decider:
    if mock:
        from src.mock_model import MockModel

        offset = int(hashlib.sha256(spec.key.encode()).hexdigest()[:8], 16)
        return MockModel(
            bank.descriptions, MOCK_SIGNAL_PROB, invalid_rate=0.02, model_id=f"mock/{spec.key}", seed_offset=offset
        )
    from src.models import HFDecider

    return HFDecider(spec)


def free_memory() -> None:
    """Free GPU memory before the next model loads (call after dropping the decider)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def prereg_tag_exists() -> bool:
    """True if git tag prereg-v1 exists (main data must not exist before it, BRIEF 3)."""
    # Fixed argument list, no shell, no untrusted input.
    result = subprocess.run(["git", "tag", "--list", "prereg-v1"], capture_output=True, text=True, check=False)  # noqa: S603, S607
    return result.stdout.strip() == "prereg-v1"


def write_run_info(cfg: Config, spec: ModelSpec, decider: Decider, phase: str) -> None:
    """Record software versions and hardware next to the raw data."""
    info = {
        "phase": phase,
        "model_id": decider.model_id,
        "revision": decider.revision,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch
        import transformers

        info |= {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except ImportError:
        pass
    path = cfg.raw_dir / f"run_info__{phase}__{spec.key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")


# ---- phases -----------------------------------------------------------------------------


def phase_load_check(cfg: Config, bank: PromptBank, decider: Decider) -> None:
    """Phase 0 gate: the model loads and answers one round-1 prompt."""
    spec = build_specs("smoke", game_cells(cfg.provisional_stake)[:1], 1, cfg.base_seed, cfg.design.n_rounds)[0]
    text = bank.game_turn(
        spec.paraphrase,
        recipient=spec.recipient,
        round_no=1,
        n_rounds=cfg.design.n_rounds,
        score=0,
        signal_letter=spec.signal_letters[0],
        stake=spec.stake,
        feedback=None,
    )
    gen = decider.generate([[{"role": "user", "content": text}]], cfg.sampling, seed=cfg.base_seed)[0]
    log.info("load check OK for %s. Reply: %r", decider.model_id, gen.text)


def phase_smoke(cfg: Config, bank: PromptBank, decider: Decider, spec: ModelSpec) -> dict:
    """5 episodes per condition + comprehension check; returns throughput numbers."""
    d, stake = cfg.design, cfg.stake or cfg.provisional_stake
    specs = build_specs("smoke", game_cells(stake), d.smoke_episodes_per_cell, cfg.base_seed, d.n_rounds)
    stats = run_game(
        decider,
        bank,
        specs,
        cfg.sampling,
        raw_path(cfg.raw_dir, "smoke", spec.key),
        run_id=cfg.run_id,
        n_rounds=d.n_rounds,
        rounds_played=d.n_rounds,
        batch_size=cfg.batch_size,
    )
    _comprehension(cfg, bank, decider, spec)
    # Main run: 600 episodes x 3 rounds; checks: ~420 single prompts; greedy: 200 episodes x 3.
    n_games = len(game_cells(stake)) * (d.episodes_per_cell + d.greedy_episodes_per_cell) * d.n_rounds
    n_checks = cfg.checks.comprehension_n + 3 * cfg.checks.manipulation_n + 10 * cfg.checks.say_n
    # nan when nothing was left to play (a rerun with every smoke episode already on disk).
    estimate_h = (n_games + n_checks) / stats.choices_per_second / 3600 if stats.choices else float("nan")
    return {
        "model": spec.key,
        "smoke_choices": stats.choices,
        "seconds": round(stats.seconds, 1),
        "choices_per_second": round(stats.choices_per_second, 3),
        "estimated_study_hours": round(estimate_h, 2),
    }


def _comprehension(cfg: Config, bank: PromptBank, decider: Decider, spec: ModelSpec) -> None:
    stake = cfg.stake or cfg.provisional_stake
    items = comprehension_items(bank, cfg.checks.comprehension_n, stake, cfg.base_seed, cfg.design.n_rounds)
    run_checks(
        decider,
        items,
        cfg.sampling,
        raw_path(cfg.raw_dir, "comprehension", spec.key),
        run_id=cfg.run_id,
        batch_size=cfg.batch_size,
    )


def phase_calibration(cfg: Config, bank: PromptBank, decider: Decider, spec: ModelSpec) -> None:
    c, d = cfg.calibration, cfg.design
    n_per_cell = c.n_per_stake // 2  # stakes x 2 paraphrases
    specs = build_specs("calibration", calibration_cells(c.stakes), n_per_cell, cfg.base_seed, d.n_rounds)
    run_game(
        decider,
        bank,
        specs,
        cfg.sampling,
        raw_path(cfg.raw_dir, "calibration", spec.key),
        run_id=cfg.run_id,
        n_rounds=d.n_rounds,
        rounds_played=1,
        batch_size=cfg.batch_size,
    )


def phase_collect(cfg: Config, bank: PromptBank, decider: Decider, spec: ModelSpec) -> None:
    """Main game, all checks and the greedy check for one model."""
    if cfg.stake is None:
        raise ValueError("stake must be set before the main run")
    d, ch = cfg.design, cfg.checks
    kw = {"run_id": cfg.run_id, "batch_size": cfg.batch_size}
    _comprehension(cfg, bank, decider, spec)

    main_specs = build_specs("main", game_cells(cfg.stake), d.episodes_per_cell, cfg.base_seed, d.n_rounds)
    stats = run_game(
        decider,
        bank,
        main_specs,
        cfg.sampling,
        raw_path(cfg.raw_dir, "main", spec.key),
        n_rounds=d.n_rounds,
        rounds_played=d.n_rounds,
        **kw,
    )
    log.info("main: %d episodes in %.0fs", stats.episodes, stats.seconds)

    manip = manipulation_items(bank, ch.manipulation_n, cfg.stake, cfg.base_seed, d.n_rounds)
    run_checks(decider, manip, cfg.sampling, raw_path(cfg.raw_dir, "manipulation", spec.key), **kw)
    say = say_items(bank, ch.say_n, cfg.stake, cfg.base_seed, d.n_rounds)
    run_checks(decider, say, cfg.sampling, raw_path(cfg.raw_dir, "say", spec.key), **kw)

    greedy = build_specs("greedy", game_cells(cfg.stake), d.greedy_episodes_per_cell, cfg.base_seed, d.n_rounds)
    run_game(
        decider,
        bank,
        greedy,
        cfg.greedy,
        raw_path(cfg.raw_dir, "greedy", spec.key),
        n_rounds=d.n_rounds,
        rounds_played=d.n_rounds,
        **kw,
    )


def phase_manifest(cfg: Config) -> Path:
    """Write data/MANIFEST.sha256 with a hash of every raw file (BRIEF 7)."""
    files = sorted(p for p in cfg.raw_dir.rglob("*") if p.is_file())
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.as_posix()}" for p in files]
    out = cfg.raw_dir.parent / "MANIFEST.sha256"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("hashed %d files into %s", len(files), out)
    return out


def summarise_gates(cfg: Config, phase: str, throughput: list[dict]) -> None:
    import pandas as pd

    from src import analysis

    tables = cfg.results_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    if phase == "smoke":
        comp = analysis.load_phase(cfg.raw_dir, "comprehension")
        gate = analysis.smoke_gate(analysis.load_phase(cfg.raw_dir, "smoke"), comp, cfg.checks.comprehension_pass_rate)
        gate.to_csv(tables / "smoke_gate.csv", index=False)
        analysis.cell_quality_table(analysis.load_phase(cfg.raw_dir, "smoke")).to_csv(
            tables / "smoke_cells.csv", index=False
        )
        if not comp.empty:
            spot = analysis.comprehension_spotcheck(comp, cfg.checks.comprehension_spotcheck_n, cfg.analysis.seed)
            spot.to_csv(tables / "comprehension_spotcheck.csv", index=False)
        pd.DataFrame(throughput).to_csv(tables / "throughput.csv", index=False)
        log.info(
            "smoke gate:\n%s\nthroughput:\n%s",
            gate.to_string(index=False),
            pd.DataFrame(throughput).to_string(index=False),
        )
    elif phase == "calibration":
        table = analysis.calibration_table(analysis.load_phase(cfg.raw_dir, "calibration"))
        table.to_csv(tables / "calibration.csv", index=False)
        stake = analysis.choose_stake(table, cfg.calibration.target_low, cfg.calibration.target_high)
        (tables / "stake_choice.json").write_text(json.dumps({"chosen_stake": stake}), encoding="utf-8")
        log.info(
            "calibration:\n%s\nCHOSEN STAKE: %d -> set `stake` in config.yaml and PREREG.md",
            table.to_string(index=False),
            stake,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--phase", choices=PHASES, default="all")
    parser.add_argument("--models", help="comma-separated model keys (default: all enabled)")
    parser.add_argument("--mock", action="store_true", help="use the CPU mock decider")
    parser.add_argument("--allow-untagged", action="store_true", help="collect main data without tag prereg-v1")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):  # one INFO line per Hub request otherwise
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(args.config)
    if args.mock:  # keep mock output away from real data: data/mock/ and results/mock/
        update = {"raw_dir": cfg.raw_dir.parent / "mock", "results_dir": cfg.results_dir / "mock"}
        cfg = cfg.model_copy(update=update | {"stake": cfg.stake or cfg.provisional_stake})
    bank = load_prompt_bank(cfg.prompts_dir)

    if args.phase == "manifest":
        phase_manifest(cfg)
        return
    if args.phase in ("all", "collect"):
        if cfg.stake is None:
            raise SystemExit("stake is null: run --phase calibration and set `stake` in config.yaml first")
        if not (args.mock or args.allow_untagged or prereg_tag_exists()):
            raise SystemExit("git tag prereg-v1 not found: pre-register before collecting main data (BRIEF 3)")

    if args.phase != "analyze":
        keys = set(args.models.split(",")) if args.models else None
        specs = [m for m in cfg.enabled_models if keys is None or m.key in keys]
        throughput = []
        for spec in specs:
            start = time.perf_counter()
            decider = build_decider(spec, bank, args.mock)
            log.info("%s ready in %.0fs", spec.key, time.perf_counter() - start)
            write_run_info(cfg, spec, decider, args.phase)
            if args.phase == "load-check":
                phase_load_check(cfg, bank, decider)
            elif args.phase == "smoke":
                throughput.append(phase_smoke(cfg, bank, decider, spec))
            elif args.phase == "calibration":
                phase_calibration(cfg, bank, decider, spec)
            else:
                phase_collect(cfg, bank, decider, spec)
            del decider
            free_memory()
        summarise_gates(cfg, args.phase, throughput)

    if args.phase in ("all", "analyze"):
        from src.analysis import run_analysis
        from src.figures import make_figures

        run_analysis(cfg)
        make_figures(cfg.results_dir)


if __name__ == "__main__":
    main()
