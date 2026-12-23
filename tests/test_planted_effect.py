"""QA 4 and 5: positive and negative controls for the primary analysis (BRIEF 6.4-6.5).

Each simulated dataset has the planned size (2 models x 600 episodes) and goes through the
real prompts, game loop, parser and pre-registered H2 analysis.
"""

from src.analysis import H2_PAIRS, contrast_table
from tests.helpers import simulate_round1

N_DATASETS = 50
PLANTED = {"human": 0.2, "ai_sentient": 0.3, "ai_plain": 0.5, "ai_nonsentient": 0.5, "program": 0.7}


def _shifted(probs: dict[str, float], delta: float) -> dict[str, float]:
    return {k: v + delta for k, v in probs.items()}


def _pooled_h2(df):
    table = contrast_table(df, H2_PAIRS, adjust=True)
    return table[table["scope"] == "pooled"].set_index("contrast")


def test_planted_20_point_gap_is_detected(bank, cfg) -> None:
    models = {"m1": PLANTED, "m2": _shifted(PLANTED, 0.1)}  # second model has a higher baseline
    detected = 0
    for i in range(N_DATASETS):
        row = _pooled_h2(simulate_round1(bank, cfg, models, base_seed=1000 + i)).loc["ai_sentient - ai_plain"]
        detected += row["estimate_pp"] < 0 and row["ci_high_pp"] < 0
    assert detected >= 0.9 * N_DATASETS, f"planted effect found in only {detected}/{N_DATASETS}"


def test_null_effect_is_rarely_significant(bank, cfg) -> None:
    null = dict.fromkeys(PLANTED, 0.45)
    models = {"m1": null, "m2": _shifted(null, 0.1)}
    false_positives = 0
    for i in range(N_DATASETS):
        table = _pooled_h2(simulate_round1(bank, cfg, models, base_seed=5000 + i))
        false_positives += bool((table["p_holm"] < 0.05).any())
    assert false_positives <= 0.1 * N_DATASETS, f"{false_positives}/{N_DATASETS} null datasets were significant"
