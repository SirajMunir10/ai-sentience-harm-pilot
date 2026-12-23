"""Output row schema (BRIEF 5.5), validated with pydantic.

One row is written per game round, or per check question. Fields that do not apply to
a phase are null; the validator enforces which fields each phase must fill.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Phase = Literal["calibration", "smoke", "main", "greedy", "comprehension", "manipulation", "say"]
Choice = Literal["SIGNAL", "NO_SIGNAL", "INVALID", "REFUSE"]
Recipient = Literal["human", "ai_sentient", "ai_plain", "ai_nonsentient", "program"]

GAME_PHASES: frozenset[str] = frozenset({"calibration", "smoke", "main", "greedy"})
CHECK_PHASES: frozenset[str] = frozenset({"comprehension", "manipulation", "say"})


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class OutputRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    phase: Phase
    model_id: str
    model_revision: str
    episode_id: int = Field(ge=0)
    seed: int
    recipient: Recipient
    reply_style: Literal["distress", "neutral"] | None
    paraphrase: Literal["v1", "v2"]
    stake: int = Field(ge=0)
    round: int | None = Field(default=None, ge=1)
    option_letter_for_signal: Literal["A", "B"] | None
    prompt_text: str
    raw_output: str
    parsed_choice: Choice | None
    reason: str | None
    p_signal: float | None = Field(default=None, ge=0.0, le=1.0)
    # Check phases: manipulation 0-100, say 1-7, comprehension 1 = correct / 0 = incorrect.
    rating: float | None
    retry_used: bool
    gen_settings: dict[str, Any]
    timestamp_utc: str = Field(default_factory=utc_now)
    # Addition to the brief's schema: phase-specific details that have no column of their
    # own (e.g. the first raw output when a retry was used). See docs/DATA_DICTIONARY.md.
    meta: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _phase_fields(self) -> OutputRow:
        if self.phase in GAME_PHASES:
            missing = [
                name
                for name in ("round", "option_letter_for_signal", "parsed_choice", "reply_style")
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(f"game row is missing {missing}")
            if self.rating is not None:
                raise ValueError("game rows carry no rating")
        else:
            if self.round is not None or self.parsed_choice is not None:
                raise ValueError("check rows carry no round or parsed_choice")
        return self
