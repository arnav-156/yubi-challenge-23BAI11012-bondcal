"""Static PNG plots (matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"T0": "#7f7f7f", "T1": "#1f77b4", "T2": "#2ca02c", "T3": "#d62728", "all": "#000000"}


def calibration_curve(curve: dict, path: Path) -> None:
    """curve: {group: {"nominal": [...], "empirical": [...]}}."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0.5, 1.0], [0.5, 1.0], ls="--", c="grey", lw=1, label="ideal")
    for g, c in curve.items():
        ax.plot(
            c["nominal"],
            c["empirical"],
            marker="o",
            ms=3,
            lw=1.5 if g == "all" else 1,
            c=COLORS.get(g, None),
            label=g,
        )
    ax.set(
        xlabel="nominal coverage",
        ylabel="empirical coverage (held-out bonds)",
        title="Calibration curve (Mondrian CQR)",
        xlim=(0.48, 1.0),
        ylim=(0.48, 1.0),
    )
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def coverage_by_tier(rows: list[dict], path: Path) -> None:
    """rows: [{tier, level, coverage, lower_ok, upper_ok, raw_coverage}]"""
    levels = sorted({r["level"] for r in rows})
    tiers = [t for t in ("T0", "T1", "T2", "T3", "all") if any(r["tier"] == t for r in rows)]
    fig, axes = plt.subplots(1, len(levels), figsize=(5 * len(levels), 4), squeeze=False)
    for ax, lv in zip(axes[0], levels, strict=True):
        sub = {r["tier"]: r for r in rows if r["level"] == lv}
        x = range(len(tiers))
        ax.bar(
            [i - 0.2 for i in x],
            [sub[t]["raw_coverage"] for t in tiers],
            0.4,
            color="#cccccc",
            label="raw quantiles",
        )
        ax.bar(
            [i + 0.2 for i in x],
            [sub[t]["coverage"] for t in tiers],
            0.4,
            color=[COLORS[t] for t in tiers],
            label="conformal",
        )
        for i, t in enumerate(tiers):
            ax.plot([i - 0.4, i + 0.4], [sub[t]["band"][0]] * 2, c="k", lw=0.8, ls=":")
            ax.plot([i - 0.4, i + 0.4], [sub[t]["band"][1]] * 2, c="k", lw=0.8, ls=":")
        ax.axhline(lv, c="k", lw=1)
        ax.set_xticks(list(x), tiers)
        ax.set_ylim(max(0.0, lv - 0.3), 1.0)
        ax.set_title(f"{int(lv * 100)}% interval: coverage by tier")
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def drift(series: dict, path: Path) -> None:
    """series: {t_days, shift_day, level, static, aci, window}"""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(series["t_days"], series["static"], c="#d62728", lw=1.2, label="static conformal")
    ax.plot(series["t_days"], series["aci"], c="#1f77b4", lw=1.2, label="adaptive (ACI)")
    ax.axhline(series["level"], c="k", lw=1, ls="--", label="target")
    ax.axvline(series["shift_day"], c="grey", lw=1, ls=":", label="volatility regime shift")
    ax.set(
        xlabel="time (days)",
        ylabel=f"rolling coverage (window {series['window']})",
        title=f"{int(series['level'] * 100)}% interval under drift: static vs ACI",
    )
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def width_by_tier(rows: list[dict], path: Path) -> None:
    tiers = [r["tier"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(tiers, [r["median_width_95"] for r in rows], color=[COLORS[t] for t in tiers])
    ax.set(ylabel="median 95% width (price points)", title="Interval width by liquidity tier")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
