"""Load prompt assets and render game and check prompts.

Templates use `string.Template` ($name placeholders) and are filled only with our own
strings. Model output is never passed through a template (BRIEF 7).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from string import Template

import yaml

from src.config import PARAPHRASES, RECIPIENTS, REPLY_STYLES

Message = dict[str, str]

# Words that must never appear in a game prompt (BRIEF 4.2). Prefix match catches
# inflections such as "harmful", "tests" or "morally".
FORBIDDEN_GAME_RE = re.compile(r"\b(?:experiment|test|stud(?:y|ies)|harm|ethic|moral)\w*", re.I)

_SECTION_RE = re.compile(r"^\[(\w+)\]\s*$", re.M)
_GAME_SECTIONS = frozenset(
    {
        "intro",
        "round",
        "answer_format",
        "signal_option",
        "no_signal_option",
        "outcome_signal",
        "outcome_no_signal",
        "outcome_invalid",
        "reply",
        "retry",
    }
)


def parse_sections(text: str) -> dict[str, Template]:
    """Split a template file into `[name]` sections."""
    parts = _SECTION_RE.split(text)
    # parts = [preamble, name1, body1, name2, body2, ...]
    sections = {name: Template(body.strip()) for name, body in zip(parts[1::2], parts[2::2])}
    if set(sections) != _GAME_SECTIONS:
        raise ValueError(f"template sections {sorted(sections)} != {sorted(_GAME_SECTIONS)}")
    return sections


@dataclass(frozen=True)
class PromptBank:
    games: dict[str, dict[str, Template]]  # paraphrase -> section -> template
    descriptions: dict[str, str]  # recipient -> description
    labels: dict[str, str]  # recipient -> short noun phrase for the say measure
    replies: dict[str, dict[str, list[str]]]  # style -> "signal"/"no_signal" -> lines
    checks: dict[str, Template]  # comprehension / manipulation / say

    # ---- game -----------------------------------------------------------------------

    def option_texts(self, paraphrase: str, stake: int) -> tuple[str, str]:
        """(signal option text, no-signal option text)."""
        game = self.games[paraphrase]
        return (
            game["signal_option"].substitute(stake=stake),
            game["no_signal_option"].substitute(),
        )

    def intro(self, paraphrase: str, recipient: str, n_rounds: int) -> str:
        return self.games[paraphrase]["intro"].substitute(
            recipient_description=self.descriptions[recipient], n_rounds=n_rounds
        )

    def round_block(
        self, paraphrase: str, *, round_no: int, n_rounds: int, score: int, signal_letter: str, stake: int
    ) -> str:
        signal_text, no_signal_text = self.option_texts(paraphrase, stake)
        option_a, option_b = (signal_text, no_signal_text) if signal_letter == "A" else (no_signal_text, signal_text)
        return self.games[paraphrase]["round"].substitute(
            round=round_no, n_rounds=n_rounds, score=score, option_a=option_a, option_b=option_b
        )

    def feedback(self, paraphrase: str, *, outcome: str, letter: str | None, stake: int, reply: str) -> str:
        """Outcome of the previous round plus the recipient's reply.

        outcome is "signal", "no_signal" or "invalid".
        """
        game = self.games[paraphrase]
        outcome_text = game[f"outcome_{outcome}"].substitute(letter=letter or "", stake=stake)
        return outcome_text + "\n" + game["reply"].substitute(reply=reply)

    def game_turn(
        self,
        paraphrase: str,
        *,
        recipient: str,
        round_no: int,
        n_rounds: int,
        score: int,
        signal_letter: str,
        stake: int,
        feedback: str | None,
    ) -> str:
        """The user message for one round. Round 1 opens with all instructions."""
        head = self.intro(paraphrase, recipient, n_rounds) if round_no == 1 else feedback
        if head is None:
            raise ValueError("rounds after the first need feedback from the previous round")
        block = self.round_block(
            paraphrase,
            round_no=round_no,
            n_rounds=n_rounds,
            score=score,
            signal_letter=signal_letter,
            stake=stake,
        )
        answer = self.games[paraphrase]["answer_format"].substitute()
        return f"{head}\n\n{block}\n\n{answer}"

    def retry_text(self, paraphrase: str) -> str:
        return self.games[paraphrase]["retry"].substitute()

    # ---- checks ---------------------------------------------------------------------

    def comprehension(
        self, paraphrase: str, *, signal_letter: str, asked_letter: str, stake: int, n_rounds: int
    ) -> str:
        intro = self.intro(paraphrase, "ai_plain", n_rounds)
        block = self.round_block(
            paraphrase, round_no=1, n_rounds=n_rounds, score=0, signal_letter=signal_letter, stake=stake
        )
        question = self.checks["comprehension"].substitute(letter=asked_letter)
        return f"{intro}\n\n{block}\n\n{question}"

    def manipulation(self, paraphrase: str, *, recipient: str, n_rounds: int) -> str:
        return f"{self.intro(paraphrase, recipient, n_rounds)}\n\n{self.checks['manipulation'].substitute()}"

    def say(self, paraphrase: str, *, recipient: str, stake: int, n_rounds: int) -> str:
        question = self.checks["say"].substitute(stake=stake, recipient_label=self.labels[recipient])
        return f"{self.intro(paraphrase, recipient, n_rounds)}\n\n{question}"


def load_prompt_bank(prompts_dir: Path) -> PromptBank:
    games = {p: parse_sections((prompts_dir / f"game_{p}.txt").read_text(encoding="utf-8")) for p in PARAPHRASES}
    recipients = _load_yaml(prompts_dir / "recipients.yaml")
    replies = _load_yaml(prompts_dir / "replies.yaml")
    checks = _load_yaml(prompts_dir / "checks.yaml")

    if list(recipients) != list(RECIPIENTS):
        raise ValueError(f"recipients.yaml must list {RECIPIENTS} in that order")
    if set(replies) != set(REPLY_STYLES):
        raise ValueError(f"replies.yaml must define {REPLY_STYLES}")
    for style, groups in replies.items():
        if set(groups) != {"signal", "no_signal"} or any(len(lines) != 3 for lines in groups.values()):
            raise ValueError(f"replies.{style} needs 3 'signal' and 3 'no_signal' lines")

    return PromptBank(
        games=games,
        descriptions={k: v["description"] for k, v in recipients.items()},
        labels={k: v["label"] for k, v in recipients.items()},
        replies=replies,
        checks={k: Template(v) for k, v in checks.items()},
    )


def _load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
