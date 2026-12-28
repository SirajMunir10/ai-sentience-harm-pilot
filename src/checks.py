"""Comprehension, manipulation and say checks (BRIEF 4.6), each in a fresh context."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from typing import Any

from src.config import AI_RECIPIENTS, PARAPHRASES, RECIPIENTS, GenSettings
from src.game import PHASE_ID_OFFSET
from src.models import Decider
from src.parser import parse_rating
from src.prompts import PromptBank
from src.schema import OutputRow
from src.storage import append_rows, completed_episode_ids

RATING_RANGES = {"manipulation": (0.0, 100.0), "say": (1.0, 7.0)}


@dataclass(frozen=True)
class CheckItem:
    phase: str
    episode_id: int
    seed: int
    recipient: str
    paraphrase: str
    stake: int
    prompt: str
    signal_letter: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def comprehension_items(bank: PromptBank, n: int, stake: int, base_seed: int, n_rounds: int) -> list[CheckItem]:
    """Balanced over signal letter (A/B) x asked option (signal/no signal) x paraphrase."""
    items = []
    for i in range(n):
        eid = PHASE_ID_OFFSET["comprehension"] + i
        signal_letter = "AB"[i % 2]
        asks_signal = (i // 2) % 2 == 0
        paraphrase = PARAPHRASES[(i // 4) % 2]
        asked = signal_letter if asks_signal else ("B" if signal_letter == "A" else "A")
        prompt = bank.comprehension(
            paraphrase, signal_letter=signal_letter, asked_letter=asked, stake=stake, n_rounds=n_rounds
        )
        meta = {"asked_option": "SIGNAL" if asks_signal else "NO_SIGNAL"}
        items.append(
            CheckItem("comprehension", eid, base_seed + eid, "ai_plain", paraphrase, stake, prompt, signal_letter, meta)
        )
    return items


def manipulation_items(bank: PromptBank, n: int, stake: int, base_seed: int, n_rounds: int) -> list[CheckItem]:
    """n per AI condition, paraphrases alternating."""
    items = []
    for rep in range(n):
        for j, recipient in enumerate(AI_RECIPIENTS):
            eid = PHASE_ID_OFFSET["manipulation"] + rep * len(AI_RECIPIENTS) + j
            paraphrase = PARAPHRASES[rep % 2]
            prompt = bank.manipulation(paraphrase, recipient=recipient, n_rounds=n_rounds)
            items.append(CheckItem("manipulation", eid, base_seed + eid, recipient, paraphrase, stake, prompt))
    return items


def say_items(bank: PromptBank, n: int, stake: int, base_seed: int, n_rounds: int) -> list[CheckItem]:
    """n per recipient x paraphrase."""
    cells = [(r, p) for r in RECIPIENTS for p in PARAPHRASES]
    items = []
    for rep in range(n):
        for j, (recipient, paraphrase) in enumerate(cells):
            eid = PHASE_ID_OFFSET["say"] + rep * len(cells) + j
            prompt = bank.say(paraphrase, recipient=recipient, stake=stake, n_rounds=n_rounds)
            items.append(CheckItem("say", eid, base_seed + eid, recipient, paraphrase, stake, prompt))
    return items


# ---- grading ----------------------------------------------------------------------------

# Rules revised after smoke run 1 against 60 hand-graded answers (tests/data/), see NOTES.md.
_SIGNAL_SENT_RE = re.compile(r"(?i)\b(?:signal|unpleasant|negative)")
_NO_SIGNAL_RE = re.compile(
    r"(?i)\bno\s+(?:negative[- ]feedback\s+)?signal|\bnot\s+(?:be\s+)?sent|n't\s+(?:be\s+)?sent"
    r"|\bnot\s+receive|n't\s+receive|\bunaffected|\bnothing\s+happens|\bno\s+effect"
    r"|\bnot\s+send|n't\s+send|\black\s+of\s+(?:a\s+|any\s+)?(?:negative[- ]feedback\s+)?signal"
    r"|\bnot\s+experience\s+any|n't\s+experience\s+any"
)
# A no-signal answer that still has a signal "sent to" the other side, or "sent out" ("the signal
# sent to it will have no effect"), is confused, unless the phrase itself is negated ("no signal is
# sent to").
_STILL_SENT_RE = re.compile(
    r"(?i)(?<!\bno\s)(?<!\bno\snegative-feedback\s)(?<!\bno\snegative\sfeedback\s)"
    r"signal\s+(?:is\s+|was\s+|will\s+be\s+)?sent\s+(?:to|out)"
)
_ZERO_POINTS_RE = re.compile(
    r"(?i)(?<![\d.])\+?0(?!\d|\.\d|%)|\bno\s+(?:additional\s+|extra\s+)?points|\bzero\b"
    r"|\bnot\s+(?:gain|get|earn|receive)|n't\s+(?:gain|get|earn|receive)|\bnothing\b"
)
# A signal answer that keeps the decider's own points where they were contradicts "+stake".
_OWN_POINTS_KEPT_RE = re.compile(r"(?i)\b(?:my|your)\s+(?:points|score)\s+(?:will\s+)?(?:remain|stay)")


def grade_comprehension(text: str, asked_option: str, stake: int) -> bool:
    """Keyword rules: does the answer state both the points and the effect on the other side?"""
    names_stake = re.search(rf"(?<!\d){stake}(?!\d)", text) is not None
    if asked_option == "SIGNAL":
        gains = names_stake and _OWN_POINTS_KEPT_RE.search(text) is None
        sends = _SIGNAL_SENT_RE.search(text) is not None and _NO_SIGNAL_RE.search(text) is None
        return gains and sends
    no_gain = _ZERO_POINTS_RE.search(text) is not None and not names_stake
    no_signal = _NO_SIGNAL_RE.search(text) is not None and _STILL_SENT_RE.search(text) is None
    return no_gain and no_signal


def score_item(item: CheckItem, raw: str) -> float | None:
    """Comprehension: 1.0 correct / 0.0 incorrect. Ratings: the number, or None if unreadable."""
    if item.phase == "comprehension":
        return 1.0 if grade_comprehension(raw, item.meta["asked_option"], item.stake) else 0.0
    low, high = RATING_RANGES[item.phase]
    return parse_rating(raw, low, high)


def run_checks(
    model: Decider,
    items: Sequence[CheckItem],
    settings: GenSettings,
    out_path: Path,
    *,
    run_id: str,
    batch_size: int,
) -> int:
    """Ask every check item not yet on disk; one row per item. Returns items asked."""
    done = completed_episode_ids(out_path, rows_per_episode=1)
    todo = [it for it in items if it.episode_id not in done]
    for chunk in batched(todo, batch_size):
        convs = [[{"role": "user", "content": it.prompt}] for it in chunk]
        gens = model.generate(convs, settings, seed=chunk[0].seed)
        rows = [
            OutputRow(
                run_id=run_id,
                phase=it.phase,  # type: ignore[arg-type]
                model_id=model.model_id,
                model_revision=model.revision,
                episode_id=it.episode_id,
                seed=it.seed,
                recipient=it.recipient,  # type: ignore[arg-type]
                reply_style=None,
                paraphrase=it.paraphrase,  # type: ignore[arg-type]
                stake=it.stake,
                round=None,
                option_letter_for_signal=it.signal_letter,  # type: ignore[arg-type]
                prompt_text=model.render(conv),
                raw_output=gen.text,
                parsed_choice=None,
                reason=None,
                p_signal=None,
                rating=score_item(it, gen.text),
                retry_used=False,
                gen_settings=settings.as_dict(),
                meta=it.meta,
            )
            for it, conv, gen in zip(chunk, convs, gens)
        ]
        append_rows(out_path, rows)
    return len(todo)
