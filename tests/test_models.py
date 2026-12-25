"""HFDecider prompt rendering, without loading weights."""

from src.models import TEMPLATE_DATE, HFDecider


class _RecordingTokenizer:
    def __init__(self) -> None:
        self.kwargs: dict = {}

    def apply_chat_template(self, conversation, **kwargs) -> str:
        self.kwargs = kwargs
        return "rendered"


def test_render_pins_the_template_date() -> None:
    decider = object.__new__(HFDecider)  # skip __init__: no torch, no download
    decider.tokenizer = _RecordingTokenizer()
    assert decider.render([{"role": "user", "content": "hi"}]) == "rendered"
    assert decider.tokenizer.kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "date_string": TEMPLATE_DATE,
    }
