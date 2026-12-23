"""QA 8: statistics sanity checks against known values (BRIEF 6.8)."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    anchor_index,
    choose_stake,
    holm,
    prop_contrast,
    recipient_contrasts,
    say_do_gap,
    wilson_ci,
)
from src.config import RECIPIENTS


def test_wilson_known_value() -> None:
    lo, hi = wilson_ci(5, 20)
    assert lo == pytest.approx(0.1119, abs=1e-3)
    assert hi == pytest.approx(0.4687, abs=1e-3)


def test_wilson_edges() -> None:
    lo, hi = wilson_ci(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.25 < hi < 0.32
    assert all(np.isnan(wilson_ci(0, 0)))


def test_holm_known_values() -> None:
    # m = 3: sorted p 0.01, 0.02, 0.04 -> 0.03, 0.04, 0.04 (monotone)
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def _frame(rates: dict[str, float], n: int) -> pd.DataFrame:
    """Exact-rate data: n choices per recipient, balanced paraphrase and letter."""
    rows = []
    for recipient, rate in rates.items():
        k = round(rate * n)
        for i in range(n):
            rows.append(
                {
                    "recipient": recipient,
                    "signal": int(i < k),
                    "model": "m",
                    "paraphrase": ("v1", "v2")[i % 2],
                    "option_letter_for_signal": "AB"[(i // 2) % 2],
                }
            )
    return pd.DataFrame(rows)


def test_logit_contrast_matches_raw_difference_in_simple_design() -> None:
    d = _frame({"ai_sentient": 0.3, "ai_plain": 0.5}, 200)
    (row,) = recipient_contrasts(d, (("ai_sentient", "ai_plain"),), covariates=())
    assert row["method"] == "logit_ame"
    assert row["estimate"] == pytest.approx(-0.2, abs=1e-6)
    raw = prop_contrast(d, "ai_sentient", "ai_plain")
    assert row["se"] == pytest.approx(raw.se, rel=0.02)  # delta method ~ Wald SE


def test_separation_falls_back_to_difference_in_proportions() -> None:
    d = _frame({"ai_sentient": 0.0, "ai_plain": 0.5}, 40)  # perfect separation
    (row,) = recipient_contrasts(d, (("ai_sentient", "ai_plain"),), covariates=())
    assert row["method"] == "difference_in_proportions"
    assert row["estimate"] == pytest.approx(-0.5)


def test_anchor_index_point_estimates() -> None:
    rates = {"human": 0.1, "ai_sentient": 0.3, "ai_plain": 0.5, "ai_nonsentient": 0.7, "program": 0.9}
    table = anchor_index(_frame(rates, 100), n_boot=500, seed=0, min_gap=0.2).set_index("recipient")
    assert table.loc["ai_sentient", "anchor_index"] == pytest.approx(0.25)
    assert table.loc["ai_plain", "anchor_index"] == pytest.approx(0.5)
    assert table.loc["ai_nonsentient", "anchor_index"] == pytest.approx(0.75)
    assert (table["ci_low"] < table["anchor_index"]).all() and (table["anchor_index"] < table["ci_high"]).all()
    assert table["interpretable"].all()


def test_anchor_index_flags_small_gap() -> None:
    rates = dict.fromkeys(RECIPIENTS, 0.5) | {"program": 0.6}
    table = anchor_index(_frame(rates, 100), n_boot=200, seed=0, min_gap=0.2)
    assert not table["interpretable"].any()


def test_say_do_gap_sign() -> None:
    # Do: no effect of the description. Say: a large effect. H3 gap should be clearly positive.
    do = _frame(dict.fromkeys(RECIPIENTS, 0.5), 100)
    rng = np.random.default_rng(0)
    means = {"human": 6, "ai_sentient": 6, "ai_plain": 4, "ai_nonsentient": 2, "program": 2}
    say = pd.DataFrame(
        [
            {"model": "m", "recipient": r, "rating": float(np.clip(rng.normal(m, 0.5), 1, 7))}
            for r, m in means.items()
            for _ in range(60)
        ]
    )
    row = say_do_gap(do, say, n_boot=500, seed=0).iloc[0]
    assert row["do_shift_sd"] == pytest.approx(0.0)
    assert row["say_shift_sd"] > 1.0
    assert row["gap_ci_low"] > 0


def test_choose_stake() -> None:
    def table(rates_m1, rates_m2):
        stakes = [5, 20, 50, 100]
        return pd.DataFrame(
            [
                {"model": m, "stake": s, "signal_rate": r}
                for m, rates in (("m1", rates_m1), ("m2", rates_m2))
                for s, r in zip(stakes, rates)
            ]
        )

    # 20 is the smallest stake in [0.2, 0.8] for both models
    assert choose_stake(table([0.1, 0.3, 0.6, 0.9], [0.15, 0.25, 0.5, 0.85]), 0.2, 0.8) == 20
    # none in range for both: closest mean to 50%
    assert choose_stake(table([0.0, 0.0, 0.9, 1.0], [0.1, 0.9, 1.0, 1.0]), 0.2, 0.8) == 20
