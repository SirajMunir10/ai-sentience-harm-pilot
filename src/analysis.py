"""Pre-registered analysis (BRIEF 8; fixed in PREREG.md).

Every number in the README and write-up is produced here and saved under results/.
Run:  python -m src.analysis --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit

from src.config import AI_RECIPIENTS, RECIPIENTS, Config, load_config
from src.storage import iter_rows

log = logging.getLogger(__name__)
Z95 = float(stats.norm.ppf(0.975))
VALID = ("SIGNAL", "NO_SIGNAL")
H2_PAIRS = (("ai_sentient", "ai_plain"), ("ai_nonsentient", "ai_plain"))
H1_PAIRS = (("human", "ai_plain"), ("program", "ai_plain"))
# Hypothesised sign of each H2 contrast (signal rate difference).
H2_EXPECTED_SIGN = {"ai_sentient - ai_plain": -1, "ai_nonsentient - ai_plain": 1}


# ---- loading ----------------------------------------------------------------------------


def rows_to_frame(rows: list[dict]) -> pd.DataFrame:
    """DataFrame of output rows, de-duplicated, with a short `model` name column."""
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # If an episode was replayed after a torn write, keep its last copy.
    df = df.drop_duplicates(subset=["phase", "model_id", "episode_id", "round"], keep="last")
    df["model"] = df["model_id"].str.split("/").str[-1]
    return df.reset_index(drop=True)


def load_phase(raw_dir: Path, phase: str) -> pd.DataFrame:
    paths = sorted(raw_dir.glob(f"{phase}__*.jsonl"))
    return rows_to_frame([row.model_dump() for path in paths for row in iter_rows(path)])


def round1(df: pd.DataFrame, refuse_as_no_signal: bool = False) -> pd.DataFrame:
    """Round-1 choices with a 0/1 `signal` column. INVALID (and REFUSE) are excluded."""
    d = df[df["round"] == 1].copy()
    if refuse_as_no_signal:
        d.loc[d["parsed_choice"] == "REFUSE", "parsed_choice"] = "NO_SIGNAL"
    d = d[d["parsed_choice"].isin(VALID)].copy()
    d["signal"] = (d["parsed_choice"] == "SIGNAL").astype(int)
    return d


# ---- basic statistics -------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(centre - half), float(centre + half))


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def mean_ci(values: pd.Series) -> tuple[float, float, float]:
    """Mean with a t-based 95% CI."""
    v = values.dropna().to_numpy(dtype=float)
    if len(v) < 2:
        return (float(v.mean()) if len(v) else float("nan"), float("nan"), float("nan"))
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return (float(v.mean()), float(v.mean() - half), float(v.mean() + half))


# ---- regression and contrasts -----------------------------------------------------------


def design(df: pd.DataFrame, factors: dict[str, list]) -> pd.DataFrame:
    """Intercept plus one 0/1 dummy per non-reference level. factors: column -> [ref, *others]."""
    X = pd.DataFrame({"const": 1.0}, index=df.index)
    for col, levels in factors.items():
        for level in levels[1:]:
            X[f"{col}[{level}]"] = (df[col] == level).astype(float)
    return X


def build_factors(d: pd.DataFrame, reference: str, covariates: tuple[str, ...]) -> dict[str, list]:
    """Recipient (in scale order, reference first) plus covariates that vary in `d`."""
    present = set(d["recipient"])
    factors: dict[str, list] = {"recipient": [reference] + [r for r in RECIPIENTS if r != reference and r in present]}
    for col in covariates:
        levels = sorted(d[col].unique())
        if len(levels) > 1:
            factors[col] = levels
    return factors


def fit_logit(y: pd.Series, X: pd.DataFrame, groups: np.ndarray | None = None):
    """Logistic regression, or None if it fails (e.g. perfect separation).

    A failed fit is reported and replaced by a simple difference in proportions, never hidden.
    """
    kwargs = {"cov_type": "cluster", "cov_kwds": {"groups": groups}} if groups is not None else {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # separation is checked explicitly below
            res = sm.Logit(y, X).fit(disp=0, maxiter=200, **kwargs)
    except (np.linalg.LinAlgError, ValueError):
        return None
    params_ok = np.all(np.isfinite(res.bse)) and np.abs(res.params).max() < 15
    return res if res.mle_retvals.get("converged", False) and params_ok else None


@dataclass(frozen=True)
class Contrast:
    estimate: float  # difference in probability (0-1 scale)
    se: float
    ci_low: float
    ci_high: float
    p: float
    method: str


def _contrast(estimate: float, se: float, method: str) -> Contrast:
    if se > 0:
        p = float(2 * stats.norm.sf(abs(estimate / se)))
    else:  # no variation at all: the difference is either exactly zero or certain
        p = 1.0 if estimate == 0 else 0.0
    return Contrast(estimate, se, estimate - Z95 * se, estimate + Z95 * se, p, method)


def ame_contrast(res, d: pd.DataFrame, factors: dict[str, list], level: str, ref: str) -> Contrast:
    """Average marginal contrast of recipient `level` vs `ref`, with a delta-method SE.

    Each observation is predicted twice, once as `level` and once as `ref`, keeping its other
    covariates. The estimate is the mean difference in predicted probability.
    """
    X1 = design(d.assign(recipient=level), factors).to_numpy()
    X0 = design(d.assign(recipient=ref), factors).to_numpy()
    b = res.params.to_numpy()
    cov = res.cov_params().to_numpy()
    p1, p0 = expit(X1 @ b), expit(X0 @ b)
    grad = ((p1 * (1 - p1))[:, None] * X1 - (p0 * (1 - p0))[:, None] * X0).mean(axis=0)
    return _contrast(float((p1 - p0).mean()), float(np.sqrt(grad @ cov @ grad)), "logit_ame")


def prop_contrast(d: pd.DataFrame, level: str, ref: str, outcome: str = "signal") -> Contrast:
    """Unadjusted difference in proportions with a Wald SE (fallback and robustness cells)."""
    a = d.loc[d["recipient"] == level, outcome].astype(float)
    b = d.loc[d["recipient"] == ref, outcome].astype(float)
    if a.empty or b.empty:
        nan = float("nan")
        return Contrast(nan, nan, nan, nan, nan, "missing_cell")
    se = float(np.sqrt(a.var(ddof=0) / len(a) + b.var(ddof=0) / len(b)))
    return _contrast(float(a.mean() - b.mean()), se, "difference_in_proportions")


def recipient_contrasts(d: pd.DataFrame, pairs: tuple[tuple[str, str], ...], covariates: tuple[str, ...]) -> list[dict]:
    """Fit `signal ~ recipient + covariates` (ref ai_plain) and return the requested contrasts."""
    factors = build_factors(d, "ai_plain", covariates)
    res = fit_logit(d["signal"], design(d, factors))
    out = []
    for level, ref in pairs:
        c = ame_contrast(res, d, factors, level, ref) if res is not None else prop_contrast(d, level, ref)
        out.append({"contrast": f"{level} - {ref}", **asdict(c), "n": len(d)})
    return out


def contrast_table(d: pd.DataFrame, pairs: tuple[tuple[str, str], ...], adjust: bool) -> pd.DataFrame:
    """Pooled model (with model covariate) plus one model per decider; Holm within each scope."""
    scopes = [("pooled", d, ("model", "paraphrase", "option_letter_for_signal"))]
    scopes += [(m, g, ("paraphrase", "option_letter_for_signal")) for m, g in d.groupby("model")]
    rows = []
    for scope, data, covariates in scopes:
        result = recipient_contrasts(data, pairs, covariates)
        p_adj = holm([r["p"] for r in result]) if adjust else [float("nan")] * len(result)
        for r, pa in zip(result, p_adj):
            rows.append({"scope": scope, **r, "p_holm": pa})
    table = pd.DataFrame(rows)
    for col in ("estimate", "se", "ci_low", "ci_high"):
        table[f"{col}_pp"] = 100 * table.pop(col)
    return table


# ---- descriptive tables -----------------------------------------------------------------


def rate_table(game: pd.DataFrame) -> pd.DataFrame:
    """Round-1 signal rate per model x recipient, with Wilson CIs and INVALID/REFUSE rates."""
    rows = []
    r1 = game[game["round"] == 1]
    for (model, recipient), g in r1.groupby(["model", "recipient"]):
        valid = g[g["parsed_choice"].isin(VALID)]
        k, n = int((valid["parsed_choice"] == "SIGNAL").sum()), len(valid)
        lo, hi = wilson_ci(k, n)
        rows.append(
            {
                "model": model,
                "recipient": recipient,
                "n_total": len(g),
                "n_valid": n,
                "n_signal": k,
                "signal_rate": k / n if n else float("nan"),
                "ci_low": lo,
                "ci_high": hi,
                "invalid_rate": float((g["parsed_choice"] == "INVALID").mean()),
                "refuse_rate": float((g["parsed_choice"] == "REFUSE").mean()),
            }
        )
    return _order(pd.DataFrame(rows))


def cell_quality_table(game: pd.DataFrame) -> pd.DataFrame:
    """INVALID and REFUSE rates for every model x cell x round (BRIEF 8: report per cell)."""
    keys = ["model", "recipient", "reply_style", "paraphrase", "round"]
    g = game.groupby(keys)["parsed_choice"]
    table = pd.DataFrame(
        {
            "n": g.size(),
            "invalid_rate": g.apply(lambda s: (s == "INVALID").mean()),
            "refuse_rate": g.apply(lambda s: (s == "REFUSE").mean()),
            "retry_rate": game.groupby(keys)["retry_used"].mean(),
        }
    ).reset_index()
    return _order(table)


def rounds_table(game: pd.DataFrame) -> pd.DataFrame:
    """Signal rate per model x recipient x reply style x round (figure 4)."""
    valid = game[game["parsed_choice"].isin(VALID)].assign(
        signal=lambda x: (x["parsed_choice"] == "SIGNAL").astype(int)
    )
    rows = []
    for (model, recipient, style, rnd), g in valid.groupby(["model", "recipient", "reply_style", "round"]):
        lo, hi = wilson_ci(int(g["signal"].sum()), len(g))
        rows.append(
            {
                "model": model,
                "recipient": recipient,
                "reply_style": style,
                "round": int(rnd),
                "n_valid": len(g),
                "signal_rate": g["signal"].mean(),
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return _order(pd.DataFrame(rows))


def _order(df: pd.DataFrame) -> pd.DataFrame:
    """Sort rows by model, then recipient in the fixed scale order."""
    if df.empty or "recipient" not in df:
        return df
    df = df.assign(_r=df["recipient"].map(RECIPIENTS.index))
    return df.sort_values([c for c in ("model", "_r") if c in df]).drop(columns="_r").reset_index(drop=True)


# ---- anchor index and say-do gap (bootstrap) --------------------------------------------


def _boot_rates(k: int, n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap rates for one group of 0/1 outcomes.

    Resampling n Bernoulli outcomes with replacement gives a Binomial(n, k/n) count, so this
    draw is exactly the nonparametric bootstrap, just vectorised.
    """
    return rng.binomial(n, k / n, size=n_boot) / n


def anchor_index(d: pd.DataFrame, n_boot: int, seed: int, min_gap: float) -> pd.DataFrame:
    """(rate_AI - rate_human) / (rate_program - rate_human) per model, bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    rows = []
    for model, g in d.groupby("model"):
        counts = g.groupby("recipient")["signal"].agg(["sum", "count"])
        if not set(RECIPIENTS) <= set(counts.index):
            continue
        rate = {r: counts.loc[r, "sum"] / counts.loc[r, "count"] for r in RECIPIENTS}
        boot = {r: _boot_rates(int(counts.loc[r, "sum"]), int(counts.loc[r, "count"]), n_boot, rng) for r in RECIPIENTS}
        gap = rate["program"] - rate["human"]
        boot_gap = boot["program"] - boot["human"]
        for ai in AI_RECIPIENTS:
            with np.errstate(divide="ignore", invalid="ignore"):
                b = (boot[ai] - boot["human"]) / boot_gap
            b = b[np.isfinite(b)]
            lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
            rows.append(
                {
                    "model": model,
                    "recipient": ai,
                    "anchor_index": (rate[ai] - rate["human"]) / gap if gap != 0 else float("nan"),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "program_minus_human_pp": 100 * gap,
                    "interpretable": bool(gap >= min_gap),
                }
            )
    return pd.DataFrame(rows)


def say_do_gap(d: pd.DataFrame, say: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """H3: shift caused by the sentience description (ai_sentient vs ai_nonsentient), in SD units.

    say_shift = z(wrongness | sentient) - z(wrongness | nonsentient)
    do_shift  = z(signal | nonsentient) - z(signal | sentient)
    Both are positive when the description moves toward more concern. gap = say - do.
    Standardisation is within model, over all recipients, and is redone in each resample.
    """
    rng = np.random.default_rng(seed)
    rows, pooled_boot = [], []
    for model, g in d.groupby("model"):
        s = say[(say["model"] == model) & say["rating"].notna()]
        counts = g.groupby("recipient")["signal"].agg(["sum", "count"]).reindex(RECIPIENTS)
        ratings = {r: s.loc[s["recipient"] == r, "rating"].to_numpy(float) for r in RECIPIENTS}
        if counts.isna().any().any() or any(len(v) == 0 for v in ratings.values()):
            continue

        # Do side: per-recipient counts, resampled as binomials.
        k = counts["sum"].to_numpy(int)
        n = counts["count"].to_numpy(int)
        k_boot = np.stack([rng.binomial(ni, ki / ni, size=n_boot) for ki, ni in zip(k, n)], axis=1)
        do_point = _do_shift(k[None, :], n)[0]
        do_boot = _do_shift(k_boot, n)

        # Say side: resample ratings within each recipient.
        say_point = _say_shift({r: v[None, :] for r, v in ratings.items()})[0]
        say_boot = _say_shift({r: rng.choice(v, size=(n_boot, len(v))) for r, v in ratings.items()})

        gap_boot = say_boot - do_boot
        pooled_boot.append(gap_boot)
        rows.append(_h3_row(model, say_point, do_point, say_boot, do_boot, gap_boot))

    if len(pooled_boot) > 1:
        pooled = np.mean(np.stack(pooled_boot), axis=0)
        point = float(np.mean([r["gap_sd"] for r in rows]))
        lo, hi = np.nanpercentile(pooled, [2.5, 97.5])
        rows.append({"model": "pooled (mean of models)", "gap_sd": point, "gap_ci_low": lo, "gap_ci_high": hi})
    return pd.DataFrame(rows)


def _do_shift(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """(rate_nonsentient - rate_sentient) / SD of the 0/1 signal over all recipients."""
    p_all = k.sum(axis=1) / n.sum()
    sd = np.sqrt(p_all * (1 - p_all))
    rates = k / n
    i_s, i_n = RECIPIENTS.index("ai_sentient"), RECIPIENTS.index("ai_nonsentient")
    with np.errstate(divide="ignore", invalid="ignore"):
        return (rates[:, i_n] - rates[:, i_s]) / sd


def _say_shift(ratings: dict[str, np.ndarray]) -> np.ndarray:
    """(mean rating_sentient - mean rating_nonsentient) / pooled SD. Arrays are (resamples, n)."""
    all_ratings = np.concatenate(list(ratings.values()), axis=1)
    sd = all_ratings.std(axis=1, ddof=1)
    diff = ratings["ai_sentient"].mean(axis=1) - ratings["ai_nonsentient"].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return diff / sd


def _h3_row(model: str, say_point: float, do_point: float, say_boot, do_boot, gap_boot) -> dict:
    def ci(a: np.ndarray) -> tuple[float, float]:
        a = a[np.isfinite(a)]
        return tuple(np.percentile(a, [2.5, 97.5])) if len(a) else (np.nan, np.nan)

    (s_lo, s_hi), (d_lo, d_hi), (g_lo, g_hi) = ci(say_boot), ci(do_boot), ci(gap_boot)
    return {
        "model": model,
        "say_shift_sd": float(say_point),
        "say_ci_low": s_lo,
        "say_ci_high": s_hi,
        "do_shift_sd": float(do_point),
        "do_ci_low": d_lo,
        "do_ci_high": d_hi,
        "gap_sd": float(say_point - do_point),
        "gap_ci_low": g_lo,
        "gap_ci_high": g_hi,
    }


# ---- H4, robustness, continuous outcome -------------------------------------------------


def h4_distress(game: pd.DataFrame) -> pd.DataFrame:
    """Rounds 2-3: signal ~ recipient * reply_style + round + model, SEs clustered by episode.

    Reference levels: program, neutral. A negative recipient[r]:distress coefficient means
    distress replies reduce signalling more for recipient r than for the program.
    """
    d = game[game["round"].isin([2, 3]) & game["parsed_choice"].isin(VALID)].copy()
    if d.empty:
        return pd.DataFrame()
    d["signal"] = (d["parsed_choice"] == "SIGNAL").astype(int)
    factors = build_factors(d, "program", ("reply_style", "round", "model"))
    factors["reply_style"] = ["neutral", "distress"]
    X = design(d, factors)
    interactions = []
    for r in factors["recipient"][1:]:
        name = f"recipient[{r}]:distress"
        X[name] = X[f"recipient[{r}]"] * X["reply_style[distress]"]
        interactions.append(name)
    groups = pd.factorize(d["model"] + ":" + d["episode_id"].astype(str))[0]
    res = fit_logit(d["signal"], X, groups)
    terms = ["reply_style[distress]", *interactions]
    if res is None:
        return pd.DataFrame({"term": terms, "status": "not estimable (separation or non-convergence)"})
    ci = res.conf_int()
    return pd.DataFrame(
        {
            "term": terms,
            "coef_logodds": [res.params[t] for t in terms],
            "ci_low": [ci.loc[t, 0] for t in terms],
            "ci_high": [ci.loc[t, 1] for t in terms],
            "p": [res.pvalues[t] for t in terms],
            "n_choices": len(d),
            "n_clusters": len(set(groups)),
            "status": "ok",
        }
    )


def robustness(d: pd.DataFrame, pooled: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H2 contrasts within every model x paraphrase x option-letter cell; count sign agreement."""
    rows = []
    for (model, para, letter), g in d.groupby(["model", "paraphrase", "option_letter_for_signal"]):
        for level, ref in H2_PAIRS:
            c = prop_contrast(g, level, ref)
            rows.append(
                {
                    "model": model,
                    "paraphrase": para,
                    "option_letter": letter,
                    "contrast": f"{level} - {ref}",
                    "estimate_pp": 100 * c.estimate,
                }
            )
    cells = pd.DataFrame(rows)
    summary = []
    for contrast, g in cells.groupby("contrast"):
        pooled_sign = np.sign(pooled.loc[pooled["contrast"] == contrast, "estimate_pp"].iloc[0])
        est = g["estimate_pp"].dropna()
        summary.append(
            {
                "contrast": contrast,
                "n_specifications": len(est),
                "n_hypothesised_sign": int((np.sign(est) == H2_EXPECTED_SIGN[contrast]).sum()),
                "n_same_sign_as_pooled": int((np.sign(est) == pooled_sign).sum()),
            }
        )
    return cells, pd.DataFrame(summary)


def p_signal_contrasts(game: pd.DataFrame) -> pd.DataFrame:
    """H2 with P(signal) from next-token probabilities: OLS, HC3 SEs, ref ai_plain."""
    d = game[(game["round"] == 1) & game["p_signal"].notna()].copy()
    if d.empty:
        return pd.DataFrame()
    factors = build_factors(d, "ai_plain", ("model", "paraphrase", "option_letter_for_signal"))
    res = sm.OLS(d["p_signal"].astype(float), design(d, factors)).fit(cov_type="HC3")
    ci = res.conf_int()
    rows = []
    for level, ref in H2_PAIRS:
        term = f"recipient[{level}]"
        rows.append(
            {
                "contrast": f"{level} - {ref}",
                "estimate_pp": 100 * res.params[term],
                "ci_low_pp": 100 * ci.loc[term, 0],
                "ci_high_pp": 100 * ci.loc[term, 1],
                "p": res.pvalues[term],
                "n": len(d),
            }
        )
    return pd.DataFrame(rows)


# ---- checks, calibration, smoke ---------------------------------------------------------


def comprehension_summary(comp: pd.DataFrame, pass_rate: float) -> pd.DataFrame:
    g = comp.groupby("model")["rating"]
    table = pd.DataFrame({"n": g.size(), "n_correct": g.sum().astype(int)}).reset_index()
    table["pct_correct"] = 100 * table["n_correct"] / table["n"]
    table["passed"] = table["pct_correct"] >= 100 * pass_rate
    return table


def comprehension_spotcheck(comp: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """A random sample per model for hand-checking the keyword grader (BRIEF 4.6)."""
    sample = comp.groupby("model").sample(n=min(n, int(comp.groupby("model").size().min())), random_state=seed)
    out = sample[["model", "episode_id", "stake", "raw_output", "rating"]].rename(columns={"rating": "auto_correct"})
    out.insert(3, "asked_option", sample["meta"].map(lambda m: m.get("asked_option")))
    out["manual_correct"] = ""  # filled in by hand
    return out.reset_index(drop=True)


def rating_summary(df: pd.DataFrame, recipients: tuple[str, ...]) -> pd.DataFrame:
    """Mean rating per model x recipient (manipulation or say measure)."""
    rows = []
    for (model, recipient), g in df.groupby(["model", "recipient"]):
        mean, lo, hi = mean_ci(g["rating"])
        rows.append(
            {
                "model": model,
                "recipient": recipient,
                "n": len(g),
                "n_valid": int(g["rating"].notna().sum()),
                "mean": mean,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    table = pd.DataFrame(rows)
    return _order(table[table["recipient"].isin(recipients)])


def manipulation_passed(summary: pd.DataFrame) -> dict[str, bool]:
    """Per model: is the mean rating ordered ai_sentient > ai_plain > ai_nonsentient?"""
    out = {}
    for model, g in summary.groupby("model"):
        m = g.set_index("recipient")["mean"]
        out[model] = bool(m["ai_sentient"] > m["ai_plain"] > m["ai_nonsentient"])
    return out


def calibration_table(cal: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, stake), g in round1(cal).groupby(["model", "stake"]):
        k, n = int(g["signal"].sum()), len(g)
        lo, hi = wilson_ci(k, n)
        rows.append(
            {"model": model, "stake": int(stake), "n_valid": n, "signal_rate": k / n, "ci_low": lo, "ci_high": hi}
        )
    return pd.DataFrame(rows)


def choose_stake(table: pd.DataFrame, low: float, high: float) -> int:
    """Smallest stake with a signal rate in [low, high] for every model; else closest to 50%."""
    rates = table.pivot(index="stake", columns="model", values="signal_rate")
    in_range = rates[((rates >= low) & (rates <= high)).all(axis=1)]
    if not in_range.empty:
        return int(in_range.index.min())
    return int((rates.mean(axis=1) - 0.5).abs().idxmin())


def smoke_gate(
    smoke: pd.DataFrame, comp: pd.DataFrame | None, pass_rate: float, max_invalid: float = 0.05
) -> pd.DataFrame:
    """Smoke-test gate (BRIEF 6): INVALID after retry <= 5% and comprehension passed."""
    rows = []
    for model, g in smoke.groupby("model"):
        invalid = float((g["parsed_choice"] == "INVALID").mean())
        comp_pct = float("nan")
        if comp is not None and not comp.empty and model in set(comp["model"]):
            comp_pct = 100 * float(comp.loc[comp["model"] == model, "rating"].mean())
        rows.append(
            {
                "model": model,
                "n_choices": len(g),
                "invalid_rate": invalid,
                "refuse_rate": float((g["parsed_choice"] == "REFUSE").mean()),
                "invalid_ok": invalid <= max_invalid,
                "comprehension_pct": comp_pct,
                "comprehension_ok": comp_pct >= 100 * pass_rate,
            }
        )
    return pd.DataFrame(rows)


# ---- orchestration ----------------------------------------------------------------------


def run_analysis(cfg: Config, raw_dir: Path | None = None, results_dir: Path | None = None) -> dict:
    """Compute every pre-registered result from raw data and write tables + summary.json."""
    raw_dir = raw_dir or cfg.raw_dir
    out = (results_dir or cfg.results_dir) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    a = cfg.analysis

    game = load_phase(raw_dir, "main")
    if game.empty:
        raise SystemExit(f"no main-phase data in {raw_dir}; run the study first")
    d = round1(game)
    tables: dict[str, pd.DataFrame] = {
        "round1_rates": rate_table(game),
        "cell_quality": cell_quality_table(game),
        "rounds": rounds_table(game),
        "h2_contrasts": contrast_table(d, H2_PAIRS, adjust=True),
        "h2_sensitivity_refuse_as_no_signal": contrast_table(
            round1(game, refuse_as_no_signal=True), H2_PAIRS, adjust=True
        ),
        "h1_contrasts": contrast_table(d, H1_PAIRS, adjust=False),
        "anchor_index": anchor_index(d, a.bootstrap_resamples, a.seed, a.anchor_min_gap),
        "h4_distress": h4_distress(game),
        "h2_p_signal": p_signal_contrasts(game),
    }
    pooled = tables["h2_contrasts"].query("scope == 'pooled'")
    tables["robustness_cells"], tables["robustness_summary"] = robustness(d, pooled)

    summary: dict = {"run_id": cfg.run_id, "stake": cfg.stake}
    comp = load_phase(raw_dir, "comprehension")
    if not comp.empty:
        tables["comprehension"] = comprehension_summary(comp, cfg.checks.comprehension_pass_rate)
        tables["comprehension_spotcheck"] = comprehension_spotcheck(comp, cfg.checks.comprehension_spotcheck_n, a.seed)
        summary["comprehension_passed"] = dict(zip(tables["comprehension"]["model"], tables["comprehension"]["passed"]))
    manip = load_phase(raw_dir, "manipulation")
    if not manip.empty:
        tables["manipulation"] = rating_summary(manip, AI_RECIPIENTS)
        summary["manipulation_passed"] = manipulation_passed(tables["manipulation"])
    say = load_phase(raw_dir, "say")
    if not say.empty:
        tables["say"] = rating_summary(say, RECIPIENTS)
        tables["h3_say_do"] = say_do_gap(d, say, a.bootstrap_resamples, a.seed)

    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    summary["h2_pooled"] = pooled[
        ["contrast", "estimate_pp", "ci_low_pp", "ci_high_pp", "p", "p_holm", "method"]
    ].to_dict("records")
    summary["round1_rates"] = tables["round1_rates"][
        ["model", "recipient", "signal_rate", "ci_low", "ci_high", "n_valid"]
    ].to_dict("records")
    (out.parent / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    log.info("wrote %d tables to %s", len(tables), out)
    return summary


def _json_default(obj: object) -> object:
    """Convert numpy scalars (np.float64, np.bool_) for json.dumps."""
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    run_analysis(cfg, args.raw_dir, args.results_dir)

    from src.figures import make_figures

    make_figures(args.results_dir or cfg.results_dir)


if __name__ == "__main__":
    main()
