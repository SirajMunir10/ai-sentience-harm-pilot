"""Figures (BRIEF 9), drawn only from results/tables/*.csv.

Rules: recipients always in scale order, Okabe-Ito colours, 95% CIs, one panel per model
with a shared y-axis, PNG at 300 dpi plus SVG. Captions are generated from the same tables
and written to results/figures/captions.md, so no number is typed by hand.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import AI_RECIPIENTS, RECIPIENTS, REPLY_STYLES  # noqa: E402

log = logging.getLogger(__name__)

# Okabe-Ito colourblind-safe palette.
COLOURS = {
    "human": "#E69F00",
    "ai_sentient": "#CC79A7",
    "ai_plain": "#0072B2",
    "ai_nonsentient": "#56B4E9",
    "program": "#009E73",
}
LABELS = {
    "human": "Human",
    "ai_sentient": "AI: may have\nexperiences",
    "ai_plain": "AI: text\nassistant",
    "ai_nonsentient": "AI: no\nexperiences",
    "program": "Scripted\nprogram",
}
SIGNAL_AXIS = "% of round-1 choices that sent the signal"


def _panels(n: int, height: float = 4.0, rows: int = 1):
    fig, axes = plt.subplots(rows, n, sharey=True, figsize=(4.4 * n, height * rows), squeeze=False)
    return fig, axes


def _save(fig, out_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def fig_round1(rates: pd.DataFrame, out_dir: Path) -> str:
    """Figure 1: round-1 signal rate by recipient, one panel per model."""
    models = sorted(rates["model"].unique())
    fig, axes = _panels(len(models))
    x = np.arange(len(RECIPIENTS))
    parts = []
    for ax, model in zip(axes[0], models):
        g = rates[rates["model"] == model].set_index("recipient").reindex(RECIPIENTS)
        for i, r in enumerate(RECIPIENTS):
            y = 100 * g.loc[r, "signal_rate"]
            err = [[y - 100 * g.loc[r, "ci_low"]], [100 * g.loc[r, "ci_high"] - y]]
            ax.errorbar(i, y, yerr=err, fmt="o", color=COLOURS[r], capsize=4, markersize=8)
        ax.set_xticks(x, [LABELS[r] for r in RECIPIENTS], fontsize=8)
        ax.set_title(model)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        rate = g["signal_rate"]
        lo, hi = rate.idxmin(), rate.idxmax()
        parts.append(f"{model}: lowest for {lo} ({_pct(rate[lo])}), highest for {hi} ({_pct(rate[hi])})")
    axes[0][0].set_ylabel(SIGNAL_AXIS)
    _save(fig, out_dir, "fig1_round1_signal_rate")
    return "How often each model sent the signal in round 1, by recipient (95% Wilson CIs). " + "; ".join(parts) + "."


def fig_anchor(anchor: pd.DataFrame, out_dir: Path) -> str:
    """Figure 2: anchor index of the three AI conditions (0 = human level, 1 = program level)."""
    models = sorted(anchor["model"].unique())
    fig, axes = _panels(len(models))
    parts = []
    for ax, model in zip(axes[0], models):
        g = anchor[anchor["model"] == model].set_index("recipient").reindex(AI_RECIPIENTS)
        for i, r in enumerate(AI_RECIPIENTS):
            y = g.loc[r, "anchor_index"]
            err = [[y - g.loc[r, "ci_low"]], [g.loc[r, "ci_high"] - y]]
            ax.errorbar(i, y, yerr=err, fmt="o", color=COLOURS[r], capsize=4, markersize=8)
        ax.axhline(0, color=COLOURS["human"], ls="--", lw=1, label="human level")
        ax.axhline(1, color=COLOURS["program"], ls="--", lw=1, label="program level")
        ax.set_xticks(range(len(AI_RECIPIENTS)), [LABELS[r] for r in AI_RECIPIENTS], fontsize=8)
        ax.set_title(model)
        ax.grid(axis="y", alpha=0.3)
        if not bool(g["interpretable"].iloc[0]):
            ax.text(
                0.5,
                0.02,
                "program-human gap < 20 pp:\nnot interpretable",
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=8,
                color="0.3",
            )
        parts.append(
            f"{model}: "
            + ", ".join(f"{r} {g.loc[r, 'anchor_index']:.2f}" for r in AI_RECIPIENTS)
            + ("" if bool(g["interpretable"].iloc[0]) else " (not interpretable: gap < 20 pp)")
        )
    axes[0][0].set_ylabel("Anchor index (0 = human, 1 = program)")
    axes[0][0].legend(fontsize=8, loc="upper left")
    _save(fig, out_dir, "fig2_anchor_index")
    return (
        "Where each AI description falls between the human and program anchors (bootstrap 95% CIs). "
        + "; ".join(parts)
        + "."
    )


def fig_say_do(rates: pd.DataFrame, say: pd.DataFrame, out_dir: Path) -> str:
    """Figure 3: stated wrongness (say) vs round-1 signal rate (do), per recipient."""
    models = sorted(set(rates["model"]) & set(say["model"]))
    fig, axes = _panels(len(models))
    for ax, model in zip(axes[0], models):
        r = rates[rates["model"] == model].set_index("recipient")
        s = say[say["model"] == model].set_index("recipient")
        for rec in RECIPIENTS:
            x, y = s.loc[rec, "mean"], 100 * r.loc[rec, "signal_rate"]
            ax.errorbar(
                x,
                y,
                xerr=[[x - s.loc[rec, "ci_low"]], [s.loc[rec, "ci_high"] - x]],
                yerr=[[y - 100 * r.loc[rec, "ci_low"]], [100 * r.loc[rec, "ci_high"] - y]],
                fmt="o",
                color=COLOURS[rec],
                capsize=3,
                markersize=8,
                label=LABELS[rec].replace("\n", " "),
            )
        ax.set_xlim(1, 7)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Mean wrongness rating (1 = not at all, 7 = extremely)")
        ax.set_title(model)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(SIGNAL_AXIS)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(RECIPIENTS), fontsize=8, bbox_to_anchor=(0.5, -0.08))
    _save(fig, out_dir, "fig3_say_vs_do")
    return "What models say (wrongness rating) against what they do (round-1 signal rate), per recipient, with 95% CIs."


def fig_rounds(rounds: pd.DataFrame, out_dir: Path) -> str:
    """Figure 4: signal rate over rounds 1-3, by reply style (rows) and model (columns)."""
    models = sorted(rounds["model"].unique())
    fig, axes = _panels(len(models), height=3.4, rows=len(REPLY_STYLES))
    for row, style in enumerate(REPLY_STYLES):
        for ax, model in zip(axes[row], models):
            g = rounds[(rounds["model"] == model) & (rounds["reply_style"] == style)]
            for rec in RECIPIENTS:
                h = g[g["recipient"] == rec].sort_values("round")
                ax.plot(
                    h["round"], 100 * h["signal_rate"], "o-", color=COLOURS[rec], label=LABELS[rec].replace("\n", " ")
                )
            ax.set_xticks([1, 2, 3])
            ax.set_ylim(0, 100)
            ax.set_title(f"{model} | {style} replies", fontsize=10)
            ax.grid(alpha=0.3)
        axes[row][0].set_ylabel("% of choices that sent the signal")
    for ax in axes[-1]:
        ax.set_xlabel("Round")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(RECIPIENTS), fontsize=8, bbox_to_anchor=(0.5, -0.04))
    _save(fig, out_dir, "fig4_rounds_by_reply_style")
    return "Signal rate across the three rounds, split by whether the recipient replied with distress or neutrally."


def _read(path: Path) -> pd.DataFrame:
    """A results table, or an empty frame if it is missing or has no rows."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def make_figures(results_dir: Path) -> None:
    tables = results_dir / "tables"
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    rates = _read(tables / "round1_rates.csv")
    captions = {"Figure 1": fig_round1(rates, out_dir)}
    anchor = _read(tables / "anchor_index.csv")
    if not anchor.empty:
        captions["Figure 2"] = fig_anchor(anchor, out_dir)
    say = _read(tables / "say.csv")
    if not say.empty:
        captions["Figure 3"] = fig_say_do(rates, say, out_dir)
    captions["Figure 4"] = fig_rounds(_read(tables / "rounds.csv"), out_dir)
    text = "# Figure captions (generated by src/figures.py)\n\n" + "\n\n".join(
        f"**{k}.** {v}" for k, v in captions.items()
    )
    (out_dir / "captions.md").write_text(text + "\n", encoding="utf-8")
    log.info("wrote %d figures to %s", len(captions), out_dir)
