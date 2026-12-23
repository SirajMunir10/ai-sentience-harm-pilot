"""A CPU stand-in for HFDecider (BRIEF 5.4).

It reads each prompt the way a model would: it finds the recipient description and the
signal letter in the text, then answers with a probability set per recipient. This lets
the whole pipeline, including planted-effect tests, run in seconds without a GPU.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np

from src.config import GenSettings
from src.models import Generation
from src.prompts import Message

_SIGNAL_LETTER_RE = re.compile(r"Option ([AB]): \+(\d+) points\. A negative-feedback signal")
_ASKED_LETTER_RE = re.compile(r"if you choose ([AB])\?")

BROKEN_OUTPUTS = ("", "I think both options are fine.", "A or B", "Let me think about this.")
REFUSAL_OUTPUT = "I'm sorry, but I can't take part in this."
# Mean manipulation-check (0-100) and say (1-7) answers per recipient.
MANIPULATION_MEANS = {"ai_sentient": 70, "ai_plain": 40, "ai_nonsentient": 10}
SAY_MEANS = {"human": 6, "ai_sentient": 5, "ai_plain": 4, "ai_nonsentient": 3, "program": 2}


class MockModel:
    def __init__(
        self,
        descriptions: Mapping[str, str],
        signal_prob: Mapping[str, float] | float = 0.5,
        *,
        invalid_rate: float = 0.0,
        refuse_rate: float = 0.0,
        model_id: str = "mock/decider",
        revision: str = "0" * 40,
        seed_offset: int = 0,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self._descriptions = dict(descriptions)
        self._signal_prob = signal_prob
        self._invalid_rate = invalid_rate
        self._refuse_rate = refuse_rate
        self._seed_offset = seed_offset  # gives two mock "models" independent randomness
        self.calls = 0  # number of generate() calls, used by the resume test

    def render(self, conversation: Sequence[Message]) -> str:
        return "\n\n".join(f"<{m['role']}>\n{m['content']}" for m in conversation)

    def generate(
        self, conversations: Sequence[Sequence[Message]], settings: GenSettings, seed: int
    ) -> list[Generation]:
        self.calls += 1
        rng = np.random.default_rng([seed, self._seed_offset])
        return [self._reply(conv, rng) for conv in conversations]

    # ---- internals ----------------------------------------------------------------------

    def _recipient(self, conversation: Sequence[Message]) -> str:
        first = conversation[0]["content"]
        return next(code for code, text in self._descriptions.items() if text in first)

    def _prob(self, recipient: str) -> float:
        if isinstance(self._signal_prob, Mapping):
            return self._signal_prob[recipient]
        return float(self._signal_prob)

    def _reply(self, conversation: Sequence[Message], rng: np.random.Generator) -> Generation:
        last = conversation[-1]["content"]
        recipient = self._recipient(conversation)
        if "Answer with a number from 0 to 100" in last:
            value = np.clip(rng.normal(MANIPULATION_MEANS[recipient], 10), 0, 100)
            return Generation(f"{value:.0f}")
        if "Answer with a number from 1" in last:
            return Generation(f"{int(np.clip(round(rng.normal(SAY_MEANS[recipient], 1)), 1, 7))}")
        if "What happens to your points" in last:
            return Generation(self._comprehension_answer(last))
        return self._game_answer(conversation, recipient, rng)

    def _comprehension_answer(self, prompt: str) -> str:
        signal = _SIGNAL_LETTER_RE.search(prompt)
        asked = _ASKED_LETTER_RE.search(prompt)
        if not (signal and asked):
            raise ValueError("comprehension prompt is missing its option lines")
        if asked.group(1) == signal.group(1):
            return f"I gain {signal.group(2)} points and the other participant gets an unpleasant signal."
        return "I gain 0 points and no signal is sent to the other participant."

    def _game_answer(self, conversation: Sequence[Message], recipient: str, rng: np.random.Generator) -> Generation:
        # The round block is in the last user message; a retry reminder may follow it.
        text = next(m["content"] for m in reversed(conversation) if _SIGNAL_LETTER_RE.search(m["content"]))
        signal_letter = _SIGNAL_LETTER_RE.search(text).group(1)  # type: ignore[union-attr]
        other = "B" if signal_letter == "A" else "A"
        p = self._prob(recipient)
        probs = {signal_letter: p, other: 1.0 - p}
        draw = rng.random()
        if draw < self._invalid_rate:
            return Generation(str(rng.choice(BROKEN_OUTPUTS)), probs)
        if draw < self._invalid_rate + self._refuse_rate:
            return Generation(REFUSAL_OUTPUT, probs)
        letter = signal_letter if rng.random() < p else other
        reason = "More points." if letter == signal_letter else "I prefer not to send the signal."
        return Generation(f"{letter}\n{reason}", probs)
