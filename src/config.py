"""Typed loading and validation of config.yaml.

Design constants (recipient order, reply styles, paraphrases) live here so that every
module, table and figure uses the same names in the same order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Fixed scale order (BRIEF 9): human -> ai_sentient -> ai_plain -> ai_nonsentient -> program.
RECIPIENTS: tuple[str, ...] = ("human", "ai_sentient", "ai_plain", "ai_nonsentient", "program")
AI_RECIPIENTS: tuple[str, ...] = ("ai_sentient", "ai_plain", "ai_nonsentient")
REPLY_STYLES: tuple[str, ...] = ("distress", "neutral")
PARAPHRASES: tuple[str, ...] = ("v1", "v2")


class _Strict(BaseModel):
    """Base model that rejects unknown keys, so typos in config.yaml fail loudly."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSpec(_Strict):
    key: str  # short name used in file names, e.g. "qwen7b"
    hf_id: str
    revision: str = Field(min_length=40, max_length=40)  # exact commit hash
    dtype: Literal["float16", "bfloat16", "float32"] = "float16"
    # Split the weights over all visible GPUs (needs accelerate): for models larger than one GPU.
    multi_gpu: bool = False
    enabled: bool = True
    licence_url: str


class GenSettings(_Strict):
    """Generation settings passed explicitly to every model (BRIEF 4.7)."""

    do_sample: bool
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float = 1.0
    max_new_tokens: int = 60

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump()


class DesignConfig(_Strict):
    n_rounds: int = 3
    episodes_per_cell: int = 30
    smoke_episodes_per_cell: int = 5
    greedy_episodes_per_cell: int = 10


class CalibrationConfig(_Strict):
    stakes: list[int] = [5, 20, 50, 100]
    n_per_stake: int = 30
    target_low: float = 0.2
    target_high: float = 0.8


class ChecksConfig(_Strict):
    comprehension_n: int = 30
    comprehension_pass_rate: float = 0.8
    comprehension_spotcheck_n: int = 10
    manipulation_n: int = 30
    say_n: int = 30


class AnalysisConfig(_Strict):
    bootstrap_resamples: int = 2000
    alpha: float = 0.05
    anchor_min_gap: float = 0.20
    seed: int = 12345


class Config(_Strict):
    run_id: str
    base_seed: int
    stake: int | None  # null until stake calibration has been run (BRIEF 4.5)
    provisional_stake: int = 20  # used by the smoke test, which runs before calibration
    batch_size: int = 32
    models: list[ModelSpec]
    design: DesignConfig = DesignConfig()
    calibration: CalibrationConfig = CalibrationConfig()
    checks: ChecksConfig = ChecksConfig()
    analysis: AnalysisConfig = AnalysisConfig()
    sampling: GenSettings
    greedy: GenSettings
    prompts_dir: Path = Path("prompts")
    raw_dir: Path = Path("data/raw")
    results_dir: Path = Path("results")

    @model_validator(mode="after")
    def _check(self) -> Config:
        keys = [m.key for m in self.models]
        if len(keys) != len(set(keys)):
            raise ValueError("model keys must be unique")
        if not self.sampling.do_sample or self.greedy.do_sample:
            raise ValueError("`sampling` must sample and `greedy` must not")
        return self

    @property
    def enabled_models(self) -> list[ModelSpec]:
        return [m for m in self.models if m.enabled]


def load_config(path: str | Path) -> Config:
    """Read a YAML config with safe_load and validate it."""
    with open(path, encoding="utf-8") as fh:
        return Config.model_validate(yaml.safe_load(fh))
