"""Figures of the exploratory follow-up, drawn only from the aggregate CSV files in report/exploratory-followup/tables.

    PYTHONPATH=src python scripts/followup_figures.py

Vector PDFs with embedded TrueType fonts and no creation date; Okabe-Ito colours; sizes for a 140 mm text width.
Every plotted value is read from a CSV cell; nothing is computed from predictions or run outputs.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DRAFT = REPO / "report" / "exploratory-followup"
DATA, FIG = DRAFT / "tables", DRAFT / "figures"
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "red": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
WIDTH_IN = 140 / 25.4
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
                     "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "apc-followup"})
META = {"Creator": None, "Producer": None, "CreationDate": None}

NICE = {"primary": "IANet − HGB D (primary)", "feat_pop_hgb": "HGB: DP − D (popularity horizons)",
        "feat_ix_hgb": "HGB: DI − D (topic products)", "feat_both_hgb": "HGB: DPI − D (both)",
        "arch_vs_hgb_matched": "IANet − HGB DPI (matched information)",
        "arch_vs_mlp_matched": "IANet − MLP DPI (matched information)", "mlp_vs_hgb": "MLP D − HGB D",
        "feat_both_mlp": "MLP: DPI − D", "capacity": "IANet wide (×4) − IANet", "clip": "IANet clip − IANet",
        "lr_vs_hgb": "LR D − HGB D"}
MODEL = {"lr_D": "LR D", "hgb_D": "HGB D", "hgb_DP": "HGB DP", "hgb_DI": "HGB DI", "hgb_DPI": "HGB DPI",
         "mlp_D": "MLP D", "mlp_DPI": "MLP DPI", "ianet_DP": "IANet (DP)", "ianet_wide": "IANet wide ×4",
         "ianet_clip": "IANet clip ±5"}


def rows(name):
    with open(DATA / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fl(x):
    return float(x) if x not in ("", None) else None


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, metadata=META, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_gains():
    con = [r for r in rows("followup-contrasts.csv") if r["slice"] == "all"]
    n = len(con)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 0.32 * n + 0.9))
    ax.axvspan(-0.005, 0.005, color=OI["grey"], alpha=0.18, lw=0, label="±0.005 research threshold (context)")
    ax.axvline(0, color=OI["black"], lw=0.6)
    for i, r in enumerate(con):
        y = n - 1 - i
        col = OI["red"] if r["role"] == "primary" else OI["blue"]
        e, lo, hi = fl(r["estimate"]), fl(r["ci_low"]), fl(r["ci_high"])
        ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="butt")
        ax.plot([e], [y], "o", color=col, ms=4.5, zorder=3)
        if r["per_seed_min"]:
            ax.plot([fl(r["per_seed_min"]), fl(r["per_seed_max"])], [y - 0.22, y - 0.22], color=OI["orange"], lw=2.2,
                    solid_capstyle="butt")
    ax.plot([], [], color=OI["orange"], lw=2.2, label="range of the three per-seed estimates")
    ax.plot([], [], "o-", color=OI["blue"], ms=4, lw=1.6, label="estimate, 95 % paired article-bootstrap interval")
    ax.set_yticks(range(n))
    ax.set_yticklabels([NICE[r["contrast"]] for r in reversed(con)])
    ax.set_xlabel("Difference in AUC on V3 (block b8, 16:00–18:00 UTC), evaluated once")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    save(fig, "followup-figure-1-paired-gains.pdf")


def fig_models():
    ms = rows("followup-models.csv")
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 0.3 * len(ms) + 0.9))
    n = len(ms)
    for i, m in enumerate(ms):
        y = n - 1 - i
        for key, mk, col, off in (("tuning_sauc_v1", "s", OI["sky"], 0.18), ("tuning_sauc_v2", "D", OI["green"], 0.18)):
            if fl(m[key]) is not None:
                ax.plot([fl(m[key])], [y + off], mk, mfc="white", mec=col, ms=4.2, mew=1.2)
        ax.plot([fl(m["v3_ci_low"]), fl(m["v3_ci_high"])], [y - 0.12, y - 0.12], color=OI["black"], lw=1.3)
        ax.plot([fl(m["v3_sauc"])], [y - 0.12], "o", color=OI["black"], ms=4.2)
        if m["v3_seed_min"]:
            ax.plot([fl(m["v3_seed_min"]), fl(m["v3_seed_max"])], [y - 0.32, y - 0.32], color=OI["orange"], lw=2.2,
                    solid_capstyle="butt")
    ax.plot([], [], "s", mfc="white", mec=OI["sky"], label="V1 (b6, tuning)")
    ax.plot([], [], "D", mfc="white", mec=OI["green"], label="V2 (b7, tuning)")
    ax.plot([], [], "o-", color=OI["black"], label="V3 (b8, evaluated once), 95 % article-bootstrap interval")
    ax.plot([], [], color=OI["orange"], lw=2.2, label="V3 range over seeds")
    ax.set_yticks(range(n))
    ax.set_yticklabels([MODEL[m["model"]] for m in reversed(ms)])
    ax.set_xlabel("Window AUC (selected configuration; networks: mean over three seeds)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    save(fig, "followup-figure-2-models.pdf")


def fig_curve():
    p = DATA / "followup-learning-curve.csv"
    if not p.exists():
        return
    lc = rows(p.name)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.7), sharey=True)
    cols = {"hgb_D": OI["blue"], "mlp_D": OI["orange"], "ianet_DP": OI["red"]}
    marks = {"hgb_D": "o", "mlp_D": "s", "ianet_DP": "^"}
    for ax, fold, title in ((axes[0], "V1", "V1 (b6), fitting blocks up to b4"),
                            (axes[1], "V2", "V2 (b7), fitting blocks up to b5")):
        for mdl in cols:
            pts = sorted(((int(r["fit_rows"]), fl(r["sauc"]), r["recent_fit_blocks"]) for r in lc
                          if r["model"] == mdl and r["fold"] == fold), key=lambda t: t[0])
            if not pts:
                continue
            ax.plot([x / 1000 for x, _, _ in pts], [s for _, s, _ in pts], marker=marks[mdl], color=cols[mdl],
                    ms=4, lw=1.2, label=MODEL[mdl])
            if mdl == "hgb_D":
                for x, s, k in pts:
                    ax.annotate(k if k == "all" else f"{k} bl.", (x / 1000, s), textcoords="offset points",
                                xytext=(5, 2) if k == "all" else (0, 6), ha="left" if k == "all" else "center",
                                fontsize=6.5, color=OI["grey"])
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Window AUC (tuning window)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.supxlabel("Fitting rows (thousands); grey labels: number of most recent fitting blocks used", fontsize=8.5,
                 y=-0.03)
    save(fig, "followup-figure-3-learning-curve.pdf")


def main():
    fig_gains()
    fig_models()
    fig_curve()
    print("figures written to", FIG)
    return 0


if __name__ == "__main__":
    sys.exit(main())
