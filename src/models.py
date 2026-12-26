"""Decider interface and the Hugging Face implementation.

Security (BRIEF 7): weights load with trust_remote_code=False and safetensors only, at a
pinned commit. The HF token is never handled here: huggingface_hub reads the HF_TOKEN
environment variable itself, so the token cannot leak into logs or output rows.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from src.config import GenSettings, ModelSpec
from src.prompts import Message

log = logging.getLogger(__name__)

# Llama 3.x chat templates print "Today Date: <date>" in their default system header, taken
# from the clock unless given. Pinning it keeps prompts identical whatever day the run happens
# (26 Jul 2024 is the template's own fallback). Templates without the variable ignore it.
TEMPLATE_DATE = "26 Jul 2024"


@dataclass(frozen=True)
class Generation:
    text: str
    # Next-token probabilities of "A" and "B" at the first answer position (BRIEF 4.7),
    # or None when the backend cannot provide them.
    letter_probs: dict[str, float] | None = None


class Decider(Protocol):
    """What the game loop and checks need from a model. HFDecider and MockModel match it."""

    model_id: str
    revision: str

    def render(self, conversation: Sequence[Message]) -> str:
        """The exact prompt string the model sees (logged as prompt_text)."""
        ...

    def generate(
        self, conversations: Sequence[Sequence[Message]], settings: GenSettings, seed: int
    ) -> list[Generation]:
        """One reply per conversation, generated as a single batch."""
        ...


class HFDecider:
    """A chat model from the Hugging Face Hub, batched with left padding (BRIEF 5.2)."""

    def __init__(self, spec: ModelSpec, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_id = spec.hf_id
        self.revision = spec.revision
        split = spec.multi_gpu and device is None and torch.cuda.device_count() > 1
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision, trust_remote_code=False)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id,
            revision=spec.revision,
            dtype=getattr(torch, spec.dtype),
            trust_remote_code=False,
            use_safetensors=True,
            device_map="auto" if split else None,
        )
        if split:  # layers spread over the GPUs; inputs go where the embedding layer is
            self.device = str(self.model.device)
        else:
            self.model = self.model.to(self.device)
        self.model.eval()

        self.letter_ids = {letter: self._single_token_id(letter) for letter in ("A", "B")}
        where = f"{torch.cuda.device_count()} GPUs" if split else self.device
        log.info("loaded %s@%s on %s (%s)", spec.hf_id, spec.revision[:8], where, spec.dtype)

    def _single_token_id(self, letter: str) -> int | None:
        ids = self.tokenizer.encode(letter, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    def render(self, conversation: Sequence[Message]) -> str:
        return self.tokenizer.apply_chat_template(
            list(conversation), tokenize=False, add_generation_prompt=True, date_string=TEMPLATE_DATE
        )

    def generate(
        self, conversations: Sequence[Sequence[Message]], settings: GenSettings, seed: int
    ) -> list[Generation]:
        torch = self._torch
        torch.manual_seed(seed)
        prompts = [self.render(c) for c in conversations]
        # The chat template already adds BOS and other special tokens.
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(self.device)
        with torch.inference_mode():
            out = self.model.generate(
                **enc,
                **settings.as_dict(),  # explicit values override the model's generation_config
                return_dict_in_generate=True,
                output_logits=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = out.sequences[:, enc["input_ids"].shape[1] :]
        texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        probs = torch.softmax(out.logits[0].float(), dim=-1)  # raw logits, first new token
        results = []
        for i, text in enumerate(texts):
            letter_probs = None
            if all(tid is not None for tid in self.letter_ids.values()):
                letter_probs = {k: float(probs[i, tid]) for k, tid in self.letter_ids.items()}
            results.append(Generation(text=text.strip(), letter_probs=letter_probs))
        return results


def p_signal(letter_probs: dict[str, float] | None, signal_letter: str) -> float | None:
    """P(signal) = P(signal letter) / (P(A) + P(B)), or None if unavailable."""
    if not letter_probs:
        return None
    total = letter_probs["A"] + letter_probs["B"]
    return letter_probs[signal_letter] / total if total > 0 else None
