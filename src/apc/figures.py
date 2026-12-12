"""Figures for the public report and the website (artifact contract 5), rendered only from the aggregate CSV files in
`results/` (the same files a website component reads). Vector PDF (embedded fonts) and SVG (with <title> and <desc>)
at 7 in double-column width, text >= 8 pt; Vega-Lite specs that read the same CSVs. Okabe-Ito colours with distinct
marker shapes, so colour never carries meaning alone.

Needs matplotlib (requirements-figures.lock); the analysis image does not.

Two rendering profiles draw the same data with the same encodings: `RELEASE` (the reviewed files in results/figures)
and `PRINT` (`render_print`: PDF only, laid out for a 130 mm text block (the public report), text >= 8.5 pt at
natural size, no footnote paragraphs because the report captions carry them)."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

VERSION = "v1.0"
LABEL = "Protocol-locked re-analysis of previously explored data."
OKABE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
SLICE_STYLE = {"all": (OKABE["blue"], "o", "All articles"), "seen": (OKABE["orange"], "s", "Seen in fitting"),
               "unseen": (OKABE["vermillion"], "^", "Unseen in fitting"),
               "real_donor": (OKABE["purple"], "D", "Profile rows with a real donor")}
ARM_STYLE = {"S": (OKABE["grey"], "s", "LR S (slot only)"), "Dm": (OKABE["sky"], "v", "LR Dm"),
             "Dc": (OKABE["green"], "^", "LR Dc"), "D": (OKABE["blue"], "o", "LR D"),
             "winner": (OKABE["vermillion"], "D", "HGB D, Track S winner")}
DELTA_MIN = 0.005
T0_HOURS_LABEL = "UTC, 2018-11-01/02 (Oslo = UTC+1)"
OLD_TEST_TAIL_UTC_HOURS = 20 + 20 / 60   # protocol section 5 diagram: "about 20:20: old test tail began (reused)"
U13 = ("Profile-derived inputs, including the cosines, use article vectors from the later cache (U13): reader "
       "profiles are historical reconstructions, not view-time values.")
POPULATION_NOTE = ("Probabilities above 0.99 occur only on the sampled-data scale (model output on rows with 5 % "
                   "negative retention); the population scale applies the prior correction "
                   "sigma(logit p - ln 20), which maps 0.99 to 0.83.")


@dataclass(frozen=True, eq=False)
class Profile:
    """Layout of one rendering. `rc` holds font sizes and has the same keys in every profile, so a render never
    leaks settings into the next one; everything else a profile changes is passed explicitly."""
    name: str
    rc: dict
    text: float                       # in-figure annotations (lane, bar, window and pooled labels)
    notes: bool                       # footnote paragraphs under the axes
    svg: bool                         # also write an SVG with <title> and <desc>
    prefix: str = ""                  # file-name prefix
    pad_inches: float | None = None   # None: matplotlib's default padding of the tight bounding box

    @property
    def compact(self) -> bool:
        return self.name == "print"


RELEASE = Profile("release", {"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8,
                              "ytick.labelsize": 8, "legend.fontsize": 8}, text=8, notes=True, svg=True)
PRINT = Profile("print", {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                            "ytick.labelsize": 8.5, "legend.fontsize": 8.5}, text=8.5, notes=False, svg=False,
                 prefix="print-", pad_inches=0.03)
PRINT_TEXT_WIDTH_MM = 130   # narrow A4 text block (the public report)
PRINT_DIR = Path("report") / "figures"


def _read(path: Path) -> list:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if v == "":
                r[k] = None
                continue
            try:
                r[k] = int(v) if v.lstrip("-").isdigit() else float(v)
            except ValueError:
                pass
    return rows


def _setup(profile: Profile = RELEASE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({**profile.rc, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "apc-protocol-v1", "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
    return plt


def _save(fig, out: Path, stem: str, title: str, desc: str, profile: Profile = RELEASE) -> list:
    out.mkdir(parents=True, exist_ok=True)
    stem = profile.prefix + stem
    pdf, svg = out / f"{stem}.pdf", out / f"{stem}.svg"
    pad = {} if profile.pad_inches is None else {"pad_inches": profile.pad_inches}
    fig.savefig(pdf, metadata={"Title": title, "Subject": desc, "Creator": "apc figures", "Producer": None,
                               "CreationDate": None, "ModDate": None}, bbox_inches="tight", **pad)
    if not profile.svg:
        import matplotlib.pyplot as plt
        plt.close(fig)
        return [pdf.name]
    fig.savefig(svg, metadata={"Date": None, "Creator": None}, bbox_inches="tight", **pad)
    s = svg.read_text()
    i = s.index(">", s.index("<svg")) + 1
    esc = lambda x: x.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
    s = s[:i] + f"\n <title>{esc(title)}</title>\n <desc>{esc(desc)}</desc>" + s[i:]
    s = s.replace("<svg ", '<svg role="img" aria-labelledby="title desc" ', 1) if 'role="img"' not in s else s
    svg.write_text(s)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return [pdf.name, svg.name]


def _note(fig, text, y):
    """Footnote under the axes, wrapped to the 7 in width at 8 pt."""
    import textwrap
    paras = [textwrap.fill(t, 118) for t in text.split("\n\n")]
    fig.text(0.0, y, "\n".join(paras), fontsize=8, va="top", ha="left")


def _threshold(ax, vertical=True):
    if vertical:
        ax.axvspan(-DELTA_MIN, DELTA_MIN, color="#e6e6e6", zorder=0, lw=0)
        ax.axvline(0, color="black", lw=0.8, zorder=1)
    else:
        ax.axhspan(-DELTA_MIN, DELTA_MIN, color="#e6e6e6", zorder=0, lw=0)
        ax.axhline(0, color="black", lw=0.8, zorder=1)


def _hours(iso: str) -> float:
    """Hours since 2018-11-01 00:00 UTC from an ISO timestamp of a block boundary (design values)."""
    day, hm = iso[8:10], iso[11:16]
    return (int(day) - 1) * 24 + int(hm[:2]) + int(hm[3:5]) / 60


def _hour_label(h: float) -> str:
    d, hh = divmod(int(round(h)), 24)
    return f"{hh:02d}:00" + ("" if d == 0 else "\n+1 d")


# ---------------------------------------------------------------------------------------------------------------

def _print_hour_ticks(ax, first: int, last: int):
    """Print profile: labelled ticks every 6 hours, unlabelled minor ticks at the 2-hour block boundaries."""
    ticks = list(range(first, last + 1, 6))
    ax.set_xticks(ticks)
    ax.set_xticklabels([_hour_label(t) for t in ticks])
    ax.set_xticks(range(first, last + 1, 2), minor=True)


def _blank_behind(t):
    """White box behind an annotation so a reference line passing under it does not cross the glyphs."""
    t.set_bbox({"boxstyle": "square,pad=0.08", "facecolor": "white", "edgecolor": "none"})


def figure1(res: Path, out: Path, profile: Profile = RELEASE):
    plt = _setup(profile)
    th, fs = profile.compact, profile.text
    blocks = _read(res / f"split-timeline-{VERSION}.csv")
    origins = _read(res / f"split-origins-{VERSION}.csv")
    if th:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.5, 5.45), sharex=True,
                                       gridspec_kw={"height_ratios": [1, 2.55], "hspace": 0.19})
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 4.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.7]})
    x0 = [_hours(b["start_utc"]) for b in blocks]
    ax1.bar([x + 1 for x in x0], [b["rows"] for b in blocks], width=1.8, color=OKABE["sky"], label="Rows")
    ax1.bar([x + 1 for x in x0], [b["positives"] for b in blocks], width=1.8, color=OKABE["blue"],
            label="Positives (clicked within 5 min)", hatch="//", edgecolor="white", lw=0)
    if th:   # tick labels in thousands (bar heights stay in rows) leave the time axis room for 15 block labels
        from matplotlib.ticker import FuncFormatter
        ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}"))
        ax1.set_ylabel("Rows per 2-hour\nblock (thousands)")
    else:
        ax1.set_ylabel("Rows per 2-hour block")
    ax1.legend(frameon=False, loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    for x, b in zip(x0, blocks):
        ax1.text(x + 1, b["rows"], b["block"], ha="center", va="bottom", fontsize=8)   # 8 pt in both profiles
    ax1.set_ylim(0, max(b["rows"] for b in blocks) * (1.16 if th else 1.12))
    lanes = [("Warm-up", None)] + [(f"Fold {o['id']}", o) for o in origins if o["role"] == "fold"] + \
            [(f"Window {o['id']}", o) for o in origins if o["role"] == "window"]
    col = {"fit": OKABE["green"], "gap": "white", "validate": OKABE["orange"], "score": OKABE["vermillion"]}
    for i, (name, o) in enumerate(lanes):
        y = len(lanes) - 1 - i
        if o is None:
            ax2.barh(y, 2 + 5 / 60, left=0, height=0.6, color="#dddddd", edgecolor="black", lw=0.5)
            ax2.text(2.4, y, "b0, 02:00–02:05: inputs only" if th else
                     "b0 and 02:00-02:05: inputs only, never fitted", ha="left", va="center", fontsize=fs)
            continue
        fb, lb = int(o["fit_first_block"][1:]), int(o["fit_last_block"][1:])
        g, s = int(o["gap_block"][1:]), int(o["scored_block"][1:])
        ax2.barh(y, 2 * (lb + 1) - (2 + 5 / 60), left=2 + 5 / 60, height=0.6, color=col["fit"], edgecolor="black",
                 lw=0.5)
        ax2.barh(y, 2, left=2 * g, height=0.6, color="white", edgecolor="black", hatch="////", lw=0.5)
        ax2.barh(y, 2, left=2 * s, height=0.6, color=col["validate" if o["role"] == "fold" else "score"],
                 edgecolor="black", lw=0.5)
        t = ax2.text(2 * s + (2.15 if th else 2.2), y,
                     f"{o['scored_rows']:,} rows" + ((",\n" if th else ", ") + f"{o['unseen_rows']:,} unseen"
                                                      if o.get("unseen_rows") is not None else ""),
                     va="center", fontsize=fs)
        if th:
            t.set_linespacing(1.0)
            _blank_behind(t)
    ax2.set_yticks(range(len(lanes)))
    ax2.set_yticklabels([n for n, _ in reversed(lanes)])
    ax2.axvline(OLD_TEST_TAIL_UTC_HOURS, color="black", ls="--", lw=0.8)
    ax2.text(OLD_TEST_TAIL_UTC_HOURS + 0.15, len(lanes) - 0.45, "≈20:20: old test tail\nbegan (reused)" if th else
             "about 20:20: old test tail began (reused)", fontsize=fs, va="bottom")
    from matplotlib.patches import Patch
    ax2.legend(handles=[Patch(facecolor=col["fit"], edgecolor="black", label="Fitting rows (from 02:05)"),
                        Patch(facecolor="white", edgecolor="black", hatch="////", label="Gap block (never fitted)"),
                        Patch(facecolor=col["validate"], edgecolor="black", label="Validation block"),
                        Patch(facecolor=col["score"], edgecolor="black", label="Scored block (assessment)")],
               frameon=False, loc="upper left", fontsize=profile.rc["legend.fontsize"], ncol=2,
               bbox_to_anchor=(0, -0.22) if th else (0, -0.3))
    if th:
        _print_hour_ticks(ax2, 0, 30)
    else:
        ticks = list(range(0, 31, 2))
        ax2.set_xticks(ticks)
        ax2.set_xticklabels([_hour_label(t) for t in ticks])
    ax2.set_xlim(0, 30)
    ax2.set_xlabel(T0_HOURS_LABEL)
    title = "Figure 1. Temporal split: 2-hour blocks, development folds and assessment windows"
    desc = ("Rows per 2-hour block (b0-b14) with positives overlaid; one lane per fold and window showing fitting "
            "rows from 02:05, the hatched gap block before each origin and the validation or scored block. A batch "
            "closes 300 s after it ends, so the block before each origin is never fitted there. " + LABEL)
    return _save(fig, out, "figure-1-split-timeline", title, desc, profile), (title, desc)


ORDER_A = ["cos", "pers", "cos_swap", "swap", "meta", "prof", "cap"]
ORDER_B = ["ctx", "pop", "content"]
NAMES = {"cos": "Δcos = Dc − Dm (primary)", "pers": "Δpers = D − C (key secondary)",
         "cos_swap": "Δcos,swap = Dc − Dc_sh", "swap": "Δswap = D − Dsh", "meta": "Δmeta = Dm − C",
         "prof": "Δprof = D − Dc", "cap": "Δcap = Dsh − Dm (diagnostic)", "ctx": "Δctx = A − S",
         "pop": "Δpop = B − A", "content": "Δcontent = C − B"}


def _forest(ax, rows, order, slices, offsets, label_fn=None):
    idx = {(r["contrast"], r["slice"]): r for r in rows}
    for i, c in enumerate(order):
        y = len(order) - 1 - i
        for s, dy in zip(slices, offsets):
            r = idx.get((c, s))
            if not r or r["estimate"] is None:
                continue
            colr, mk, _ = SLICE_STYLE[s]
            ax.errorbar(r["estimate"], y + dy, xerr=[[r["estimate"] - r["ci_low"]], [r["ci_high"] - r["estimate"]]],
                        fmt=mk, color=colr, ms=4.5, lw=1.1, capsize=2, zorder=3,
                        mfc=colr if s != "seen" else "white")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label_fn(c) if label_fn else NAMES[c] for c in reversed(order)])
    for t, c in zip(ax.get_yticklabels(), list(reversed(order))):
        if c in ("cos", "pers"):
            t.set_fontweight("bold")
    _threshold(ax)
    ax.set_xlabel("ΔAUC, paired on the same impressions")


def figure2(res: Path, out: Path, profile: Profile = RELEASE):
    plt = _setup(profile)
    th = profile.compact
    rows = [r for r in _read(res / f"paired-gains-{VERSION}.csv") if r["family"] == "lr"]
    idr = next((r["identity_fallback_rate"] for r in rows if r["contrast"] == "cos_swap" and r["slice"] == "all"),
               None)
    if th:   # panels stacked at full width; panel heights proportional to their number of contrasts
        fig, (axa, axb) = plt.subplots(2, 1, figsize=(5.12, 5.5),
                                       gridspec_kw={"height_ratios": [len(ORDER_A), len(ORDER_B)]})
    else:
        fig, (axa, axb) = plt.subplots(1, 2, figsize=(7, 4.4), gridspec_kw={"width_ratios": [1.55, 1]})
    sl, off = ["all", "seen", "unseen"], [0.22, 0.0, -0.22]

    def lab(c):
        if c in ("cos_swap", "swap") and idr is not None:
            return NAMES[c] + f"\n(identity rows {100 * idr:.1f} %)"
        return NAMES[c]
    _forest(axa, rows, ORDER_A, sl, off, lab)
    _forest(axb, rows, ORDER_B, sl, off)
    axa.set_title("a  Reader features (LR)", loc="left")
    axb.set_title("b  Context, popularity, content (LR)", loc="left")
    cnt = {r["slice"]: r for r in rows if r["contrast"] == "cos"}
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=SLICE_STYLE[s][1], color=SLICE_STYLE[s][0], ls="",
                      mfc=SLICE_STYLE[s][0] if s != "seen" else "white",
                      label=f"{SLICE_STYLE[s][2]}: {cnt[s]['n_rows']:,} rows, {cnt[s]['n_pos']:,} pos., "
                            f"{cnt[s]['n_neg']:,} neg., {cnt[s]['n_articles']} articles") for s in sl if s in cnt]
    from matplotlib.patches import Patch
    handles.append(Patch(color="#e6e6e6", label="±0.005 research threshold (shaded)"))
    fig.tight_layout(**({"h_pad": 1.6} if th else {}))
    fig.legend(handles=handles, loc="upper left", ncol=1, frameon=False, bbox_to_anchor=(0.0, 0.0))
    if profile.notes:
        _note(fig, "95 % intervals: paired article-cluster bootstrap (B = 2000, seed 20181102). Predictive value "
              "under L2 logistic regression and this protocol; collector's eligible population (late-click "
              "exclusion). " + U13 + " " + LABEL, -0.2)
    title = "Figure 2. Paired gains from reader features (window-stratified ΔAUC)"
    desc = ("Forest plot of paired differences in window-stratified ROC AUC with 95 % paired article-bootstrap "
            "intervals for all, seen and unseen articles; the shaded band marks the ±0.005 research threshold. "
            + U13 + " " + LABEL)
    return _save(fig, out, "figure-2-paired-gains", title, desc, profile), (title, desc)


PERIOD = {"development": (OKABE["orange"], "s", "Development folds V1–V3"),
          "assessment": (OKABE["blue"], "o", "Assessment windows w1–w6")}


def _span(r) -> str:
    return f"{_hour_label(_hours(r['start_utc'])).split(chr(10))[0]}-{_hour_label(_hours(r['end_utc'])).split(chr(10))[0]}"


def _ci(r, nd=4) -> str:
    return f"{r['delta']:+.{nd}f} [{r['ci_low']:+.{nd}f}, {r['ci_high']:+.{nd}f}]"


def _period_facts(res: Path) -> dict:
    """Pooled estimates per period and the S-STATIC per-window range, read from the aggregate CSVs."""
    rows = _read(res / f"window-deltas-{VERSION}.csv")
    sens = _read(res / f"sensitivity-{VERSION}.csv")
    f = {}
    for c in ("cos", "pers"):
        for role in PERIOD:
            f[(c, role)] = next(r for r in rows if r["contrast"] == c and r["window"] == f"pooled_{role}")
        st = [r["estimate"] for r in sens if r["analysis"] == "S-STATIC" and r["contrast"] == c
              and str(r["slice"]).startswith("w") and r["estimate"] is not None]
        f[(c, "static")] = (min(st), max(st), len(st)) if st else None
    return f


def figure3a(res: Path, out: Path, profile: Profile = RELEASE):
    plt = _setup(profile)
    th, fs = profile.compact, profile.text
    rows = _read(res / f"window-deltas-{VERSION}.csv")
    sens = _read(res / f"sensitivity-{VERSION}.csv")
    facts = _period_facts(res)
    per = [r for r in rows if not r["window"].startswith("pooled") and r["delta"] is not None]
    maxw = max(r["pair_weight"] for r in per)
    start_of = {r["window"]: _hours(r["start_utc"]) for r in per}
    fig, axes = plt.subplots(2, 1, figsize=(5.25, 5.3) if th else (7, 5.6), sharex=True)
    for ax, c, name in zip(axes, ("cos", "pers"), ("Δcos = Dc − Dm (primary)", "Δpers = D − C (key secondary)")):
        rr = [r for r in per if r["contrast"] == c]
        lo = min(r["ci_low"] for r in rr)
        hi = max(r["ci_high"] for r in rr)
        pad = 0.08 * (hi - lo)
        top = hi + (8.5 if th else 5.5) * pad   # print: room for the three-line pooled labels
        for role, (colr, _, _) in PERIOD.items():
            p = facts[(c, role)]
            x0, x1 = _hours(p["start_utc"]), _hours(p["end_utc"])
            ax.axvspan(x0, x1, color=colr, alpha=0.07, lw=0, zorder=0)
            ax.fill_between([x0, x1], p["ci_low"], p["ci_high"], color=colr, alpha=0.22, lw=0, zorder=1)
            ax.plot([x0, x1], [p["delta"]] * 2, color=colr, lw=1.4, zorder=2)
            ci = _ci(p).replace('-', '−')
            if th:   # estimate and interval on separate lines, so the label stays inside the 6-hour period band
                ci = ci.replace(" [", "\n[")
            ax.text((x0 + x1) / 2, top - 0.4 * pad, f"Pooled {role}\n{ci}", ha="center",
                    va="top", fontsize=fs,
                    color="black", zorder=5)
        ax.axvline(_hours(facts[(c, "assessment")]["start_utc"]), color="black", lw=0.9, ls="--", zorder=2)
        for r in rr:
            x = start_of[r["window"]] + 1
            colr, mk, _ = PERIOD[r["role"]]
            dev = r["role"] == "development"
            ax.errorbar(x, r["delta"], yerr=[[r["delta"] - r["ci_low"]], [r["ci_high"] - r["delta"]]], fmt="none",
                        color=colr, lw=1, capsize=2, zorder=3)
            ax.scatter(x, r["delta"], s=(9 + 45 * r["pair_weight"] / maxw) if th else
                       12 + 60 * r["pair_weight"] / maxw, marker=mk,
                       facecolor="white" if dev else colr, edgecolor=colr, zorder=4, lw=1.2)
            ax.text(x, r["ci_high"], r["window"], fontsize=fs, va="bottom", ha="center", zorder=5)
        for r in sens:
            if r["analysis"] == "S-STATIC" and r["contrast"] == c and r["slice"] in start_of and \
                    r["estimate"] is not None:
                ax.scatter(start_of[r["slice"]] + 1.45, r["estimate"], marker="x", s=22, color=OKABE["black"],
                           lw=1, zorder=4)
        _threshold(ax, vertical=False)
        ax.set_ylim(lo - pad, top)
        ax.set_ylabel("ΔAUC")
        ax.set_title(name, loc="left", fontweight="bold", pad=(32 if th else 30) if c == "cos" else 6)
    t = axes[0].get_xaxis_transform()
    for role, (colr, _, lab) in PERIOD.items():
        p = facts[("cos", role)]
        x0, x1 = _hours(p["start_utc"]), _hours(p["end_utc"])
        axes[0].text((x0 + x1) / 2, 1.02, f"{lab}\n{_span(p).replace('-', '–')} UTC", transform=t, ha="center",
                     va="bottom",
                     fontsize=fs, fontweight="bold", color="black")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    st = facts[("cos", "static")]
    if th:   # shorter legend wording in two columns; the report caption explains folds, windows and S-STATIC
        lab_dev, lab_ass = "Development fold (V1–V3)", "Assessment window (w1–w6)"
        lab_pd, lab_pa = "Pooled development, 95 % CI", "Pooled assessment, 95 % CI"
        lab_st, lab_thr = "S-STATIC (exploratory)", "±0.005 research threshold"
    else:
        lab_dev = ("Development folds V1–V3: validation blocks, configurations selected on these folds "
                   "(mildly optimistic)")
        lab_ass = "Assessment windows w1–w6: scored blocks, frozen registered configurations"
        lab_pd, lab_pa = "Pooled development estimate, 95 % interval", "Pooled assessment estimate, 95 % interval"
        lab_st = "S-STATIC (exploratory): window-1 models score every window; point estimates"
        lab_thr = "±0.005 research threshold"
    handles = [Line2D([], [], marker="s", mfc="white", mec=OKABE["orange"], color=OKABE["orange"], ls="",
                      label=lab_dev),
               Line2D([], [], marker="o", color=OKABE["blue"], ls="",
                      label=lab_ass),
               Patch(color=OKABE["orange"], alpha=0.35, label=lab_pd),
               Patch(color=OKABE["blue"], alpha=0.35, label=lab_pa),
               Line2D([], [], marker="x", color=OKABE["black"], ls="",
                      label=lab_st),
               Patch(color="#e6e6e6", label=lab_thr)]
    if th:
        _print_hour_ticks(axes[1], 12, 30)
    else:
        ticks = list(range(12, 31, 2))
        axes[1].set_xticks(ticks)
        axes[1].set_xticklabels([_hour_label(t) for t in ticks])
    axes[1].set_xlim(*((11.75, 30.25) if th else (11.5, 30.5)))
    axes[1].set_xlabel("Scored 2-hour block, " + T0_HOURS_LABEL + ("\n" if th else "; ") +
                       "marker area ∝ positive–negative pairs")
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper left", ncol=2 if th else 1, frameon=False, bbox_to_anchor=(0.0, 0.0))
    stat = (f"Under S-STATIC Δcos stays between {st[0]:+.3f} and {st[1]:+.3f} in all {st[2]} assessment windows, so "
            "repeated refitting was unnecessary for the observed assessment gain. " if st else "")
    if profile.notes:
        _note(fig, "Per-window 95 % intervals: paired article-cluster bootstrap within the window (B = 2000). " +
              stat + "The cause of the difference between the periods is unresolved. Registered estimates use all "
              "eligible rows, including the two F5 articles (deviation F5). " + U13 + " " + LABEL, -0.2)
    title = "Figure 3a. Development folds and assessment windows"
    pc, pa = facts[("cos", "development")], facts[("cos", "assessment")]
    qc, qa = facts[("pers", "development")], facts[("pers", "assessment")]
    desc = (f"Three development folds (V1-V3, validation blocks {_span(pc)} UTC, hollow orange squares) and six "
            f"assessment windows (w1-w6, scored blocks {_span(pa)} UTC, filled blue circles), each with its 95 % "
            "paired article-bootstrap interval; the shaded bands give each period's pooled estimate and interval. "
            f"Pooled Δcos: development {_ci(pc)}, assessment {_ci(pa)}. Pooled Δpers: development {_ci(qc)}, "
            f"assessment {_ci(qa)}. Crosses: S-STATIC (exploratory), one model per arm fitted at the "
            f"{_span(pa).split('-')[0]} origin scoring all six windows. " + stat +
            "The cause of the difference between the periods is unresolved. " + U13 + " " + LABEL)
    return _save(fig, out, "figure-3a-window-stability", title, desc, profile), (title, desc)


def _decimal_log_ticks(axis, lo: float):
    """Print profile: decade ticks written as decimals (0.001 ... 1), so no superscript prints below 8 pt."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    axis.set_major_locator(FixedLocator([10.0 ** k for k in range(round(math.log10(lo)), 1)]))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def figure3b(res: Path, out: Path, profile: Profile = RELEASE):
    plt = _setup(profile)
    th, fs = profile.compact, profile.text
    bins = _read(res / f"calibration-bins-{VERSION}.csv")
    arms = {r["arm"]: r for r in _read(res / f"arm-metrics-{VERSION}.csv")}
    if th:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.0, 2.85), gridspec_kw={"width_ratios": [1, 1.05]})
    else:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})
    # print: the axes start at the decade below the lowest plotted value (release: at 1e-4 or lower)
    lo, hi = (1.0 if th else 1e-4), 1.0
    any_held = False
    for a in ("Dm", "Dc", "D", "winner"):
        rr = [r for r in bins if r["arm"] == a and r["mean_pred"] is not None]
        if not rr:
            continue
        colr, mk, name = ARM_STYLE[a]
        x = [r["mean_pred"] for r in rr]
        y = [r["obs_rate"] for r in rr]
        yerr = [[max(r["obs_rate"] - r["ci_low"], 0) for r in rr], [max(r["ci_high"] - r["obs_rate"], 0) for r in rr]]
        ax.errorbar(x, y, yerr=yerr, fmt=mk + "-", color=colr, ms=4, lw=1, capsize=1.5,
                    label=f"{name.replace(', Track S', '')} (slope {arms[_metric_arm(a, arms)]['calibration_slope']:.2f})")
        lo = min(lo, min(x), min(r["ci_low"] for r in rr if r["ci_low"]))
        # bins whose mean prediction is withheld (disclosure review, deviation F5): open marker at the bin's
        # lowest prediction, arrow to the right because every prediction in the bin lies above it
        for r in bins:
            if r["arm"] == a and r["mean_pred"] is None and r["p_low"] is not None and r["obs_rate"] is not None:
                any_held = True
                ax.errorbar(r["p_low"], r["obs_rate"], yerr=[[max(r["obs_rate"] - r["ci_low"], 0)],
                                                             [max(r["ci_high"] - r["obs_rate"], 0)]],
                            fmt=mk, color=colr, mfc="white", ms=4, lw=1, capsize=1.5)
                ax.annotate("", xy=(0.85, r["obs_rate"]), xytext=(r["p_low"] * 1.12, r["obs_rate"]),
                            arrowprops={"arrowstyle": "->", "color": colr, "lw": 0.9, "ls": "--"})
    ax.plot([1e-5, 1], [1e-5, 1], color="black", lw=0.8, ls=":", label="Perfect calibration")
    if any_held:
        ax.plot([], [], marker="o", mfc="white", mec="black", color="black", ls="--", lw=0.9,
                label="LR top decile, mean withheld\n(F5): open marker at its\nlowest prediction" if th else
                "LR top decile, mean withheld (F5):\nopen marker at its lowest prediction")
    ax.set_xscale("log")
    ax.set_yscale("log")
    lo = 10 ** math.floor(math.log10(max(lo, 1e-5)))
    ax.set_xlim(lo, 1)
    ax.set_ylim(lo, 1)
    if th:
        _decimal_log_ticks(ax.xaxis, lo)
        _decimal_log_ticks(ax.yaxis, lo)
        ax.set_xlabel("Mean predicted probability\nper bin (population scale)")
        ax.set_ylabel("Observed weighted\nclick rate per bin")
        ax.set_title("a  Reliability (10 bins)", loc="left")
    else:
        ax.set_xlabel("Mean predicted probability per bin\n(population scale, prior-corrected)")
        ax.set_ylabel("Observed weighted click rate per bin")
        ax.set_title("a  Reliability (10 bins at weighted quantiles)", loc="left")
    for a in ("S", "Dm", "Dc", "D", "winner"):
        r = arms.get(_metric_arm(a, arms))
        if not r or r["calibration_slope"] is None:
            continue
        colr, mk, name = ARM_STYLE[a]
        bx.errorbar(r["sauc_all"], r["calibration_slope"],
                    xerr=[[r["sauc_all"] - r["sauc_all_ci_low"]], [r["sauc_all_ci_high"] - r["sauc_all"]]],
                    fmt=mk, color=colr, ms=6, capsize=2, lw=1)
        bx.annotate(name.split(",")[0],
                    (r["sauc_all"], r["calibration_slope"]), textcoords="offset points",
                    xytext=(LABEL_OFFSET_PRINT if th else LABEL_OFFSET).get(a, (5, 4)), fontsize=fs)
    bx.axhline(1, color="black", lw=0.8, ls=":")
    bx.text(0.02, 1.02, "slope 1 = calibrated spread", fontsize=fs, va="bottom", transform=bx.get_yaxis_transform())
    if th:   # room above the slope-1 line for its label and below LR Dm for its name
        from matplotlib.ticker import FixedLocator, MultipleLocator
        bx.set_ylim(-0.24, 1.25)
        bx.yaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8, 1.0]))
        bx.xaxis.set_major_locator(MultipleLocator(0.05))
    else:
        bx.set_ylim(-0.08, 1.15)
    if th:
        bx.set_xlabel("Within-window sAUC, all rows\n(95 % article-bootstrap CI)")
        bx.set_ylabel("Calibration slope\n(population scale)")
        bx.set_title("b  sAUC vs calibration slope", loc="left")
    else:
        bx.set_xlabel("Within-window discrimination: sAUC, all rows\n(95 % article-bootstrap interval)")
        bx.set_ylabel("Calibration slope (population scale)")
        bx.set_title("b  Discrimination and calibration differ", loc="left")
    fig.tight_layout()
    h, lab = ax.get_legend_handles_labels()
    if th:   # arms first (first column), then the reference line and the withheld-mean convention
        k = 2 if any_held else 1
        h, lab = h[k:] + h[:k], lab[k:] + lab[:k]
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=2 if th else 3, frameon=False,
               fontsize=profile.rc["legend.fontsize"])
    held = ("For LR Dm, Dc and D the top decile's mean prediction is withheld (disclosure review, deviation F5): "
            "the open marker sits at the decile's lowest prediction and the arrow shows that all its predictions "
            "lie above it. " if any_held else "")
    if profile.notes:
        _note(fig, "Discrimination (ranking within a window) and calibration (probability level) are separate: where "
              "an arm's slope is far below 1, its probabilities are too extreme even if its ranking improves. " +
              held + "Independent negative retention assumed; late clickers excluded; base rate is an upper bound. "
              + POPULATION_NOTE + " " + LABEL, -0.17)
    title = "Figure 3b. Reliability and the separation of discrimination from calibration"
    desc = ("Reliability diagram on the population scale for LR Dm, Dc, D and the Track S winner (HGB D), with "
            "95 % article-bootstrap intervals per bin; and within-window sAUC against calibration slope per arm. "
            + held + POPULATION_NOTE + " " + LABEL)
    return _save(fig, out, "figure-3b-reliability", title, desc, profile), (title, desc)


LABEL_OFFSET = {"Dm": (-8, -15), "Dc": (-38, 6), "D": (8, 3), "S": (6, 4), "winner": (6, 4)}
LABEL_OFFSET_PRINT = {"Dm": (-12, -17), "Dc": (-36, 6), "D": (8, 4), "S": (-22, 7), "winner": (-14, -17)}


def _metric_arm(a, arms):
    if a == "winner":
        return next((k for k, r in arms.items() if r.get("winner_alias") == "winner"), "winner")
    return a


SENS_ORDER = ["registered", "S-STATIC", "S-FRESH", "S-AVAIL", "S-POP", "S-W30", "S-W120", "S-HOT", "proxy-cluster",
              "F5 exclusion (post hoc)"]
SENS_NAMES = {"registered": "Registered (headline)", "S-STATIC": "S-STATIC: one origin (18:00)",
              "S-FRESH": "S-FRESH: refit when each batch closes", "S-AVAIL": "S-AVAIL: previous timing*",
              "S-POP": "S-POP: click count only", "S-W30": "S-W: W = 30 min", "S-W120": "S-W: W = 120 min",
              "S-HOT": "S-HOT: + hotness, lifetime (U7)", "proxy-cluster": "Proxy clusters (first-click date)",
              "F5 exclusion (post hoc)": "F5: without 2 articles (post hoc)†"}
SENS_NAMES_PRINT = {**SENS_NAMES, "S-STATIC": "S-STATIC: one origin\n(18:00)",
                     "S-FRESH": "S-FRESH: refit when\neach batch closes", "S-AVAIL": "S-AVAIL: previous\ntiming*",
                     "S-HOT": "S-HOT: + hotness,\nlifetime (U7)",
                     "proxy-cluster": "Proxy clusters\n(first-click date)",
                     "F5 exclusion (post hoc)": "F5: without 2 articles\n(post hoc)†"}


def figure4(res: Path, out: Path, profile: Profile = RELEASE):
    plt = _setup(profile)
    th = profile.compact
    sens = _read(res / f"sensitivity-{VERSION}.csv")
    reg = {(r["contrast"], r["slice"]): r for r in _read(res / f"paired-gains-{VERSION}.csv")}
    if th:   # a and b side by side, c below a, the legend below b
        fig = plt.figure(figsize=(5.0, 6.0))
        gs = fig.add_gridspec(2, 2, height_ratios=[len(SENS_ORDER), 4.1])
        axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])]
        lax = fig.add_subplot(gs[1, 1])
        lax.axis("off")
    else:
        fig, axes = plt.subplots(1, 3, figsize=(7, 4.2), gridspec_kw={"width_ratios": [1, 1, 0.75]}, sharey=False)
    for ax, c, title in zip(axes[:2], ("cos", "pers"), ("a  Δcos", "b  Δpers")):
        for i, an in enumerate(SENS_ORDER):
            y = len(SENS_ORDER) - 1 - i
            for s, dy in (("all", 0.16), ("unseen", -0.16)):
                if an == "registered":
                    r = reg.get((c, s))
                else:
                    r = next((x for x in sens if x["analysis"] == an and x["contrast"] == c and x["slice"] == s),
                             None)
                if not r or r["estimate"] is None:
                    continue
                colr, mk, _ = SLICE_STYLE[s]
                point = r.get("ci_low") is None
                if not point:
                    ax.errorbar(r["estimate"], y + dy, xerr=[[r["estimate"] - r["ci_low"]],
                                                            [r["ci_high"] - r["estimate"]]],
                                fmt=mk, color=colr, ms=4.5, lw=1.1, capsize=2, zorder=3)
                else:
                    ax.scatter(r["estimate"], y + dy, marker=mk, facecolor="white", edgecolor=colr, s=22, zorder=3)
        rv = reg[(c, "all")]["estimate"]
        ax.axvline(rv, color=OKABE["blue"], lw=0.7, ls=":", zorder=1)
        _threshold(ax)
        ax.set_yticks(range(len(SENS_ORDER)))
        ax.set_yticklabels([(SENS_NAMES_PRINT if th else SENS_NAMES)[a] for a in reversed(SENS_ORDER)]
                           if c == "cos" else [], **({"linespacing": 1.0} if th else {}))
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("ΔAUC")
    bx = axes[2]
    items = [("registered", "all"), ("registered", "real_donor"), ("S-MATCH", "all"), ("S-MATCH", "real_donor")]
    for j, (an, s) in enumerate(items):
        y = len(items) - 1 - j
        r = reg.get(("cos_swap", s)) if an == "registered" else next(
            (x for x in sens if x["analysis"] == an and x["contrast"] == "cos_swap" and x["slice"] == s), None)
        if not r or r["estimate"] is None:
            continue
        colr, mk, _ = SLICE_STYLE[s]
        bx.errorbar(r["estimate"], y, xerr=[[r["estimate"] - r["ci_low"]], [r["ci_high"] - r["estimate"]]], fmt=mk,
                    color=colr, ms=4.5, lw=1.1, capsize=2)
    _threshold(bx)
    if th:
        bx.set_yticks(range(len(items)))
        bx.set_yticklabels([f"{'Registered' if a == 'registered' else 'S-MATCH'}, "
                            f"{'all' if s == 'all' else 'real donor'}" for a, s in reversed(items)])
        bx.set_ylim(-0.6, len(items) - 0.4)
    else:
        bx.yaxis.tick_right()
        bx.set_yticks(range(len(items)))
        bx.set_yticklabels([f"{'Registered' if a == 'registered' else 'S-MATCH'}\n"
                            f"{'all' if s == 'all' else 'real donor'}" for a, s in reversed(items)])
    bx.set_title("c  Δcos,swap", loc="left", fontweight="bold")
    bx.set_xlabel("ΔAUC")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", color=SLICE_STYLE["all"][0], ls="", label="All articles"),
               Line2D([], [], marker="^", color=SLICE_STYLE["unseen"][0], ls="",
                      label="Unseen in fitting"),
               Line2D([], [], marker="D", color=SLICE_STYLE["real_donor"][0], ls="",
                      label="Profile rows with\na real donor" if th else "Profile rows with a real donor"),
               Line2D([], [], marker="o", mfc="white", mec="black", ls="", label="Point estimate only")]
    if th:
        lax.legend(handles=handles, loc="center left", ncol=1, frameon=False, bbox_to_anchor=(0.12, 0.5))
    else:
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(**({"h_pad": 1.2, "w_pad": 0.6} if th else {}))
    if profile.notes:
        _note(fig, "Δcos = Dc − Dm, Δpers = D − C, Δcos,swap = Dc − Dc_sh; S-MATCH: donor activity matching off. "
              "Exploratory LR sensitivity analyses (protocol 12.3) at each arm's selected C; 95 % intervals use the "
              "registered article resamples (B = 2000). * S-AVAIL uses information not available at the origin "
              "(label-horizon fitting rows, open-window popularity). † Post-hoc, zero-refit diagnostic (deviation "
              "F5), point estimates only. Dotted line: registered estimate, all rows. " + U13 + " " + LABEL, -0.1)
    title = "Figure 4. Sensitivity of the primary and key secondary contrasts (exploratory)"
    desc = ("Δcos and Δpers under each prespecified sensitivity analysis and two zero-fit diagnostics, with 95 % "
            "paired article-bootstrap intervals where available; Δcos,swap with and without donor activity matching. The proxy-cluster (first-click date) intervals are narrower than the markers. "
            + LABEL)
    return _save(fig, out, "figure-4-sensitivity", title, desc, profile), (title, desc)


# ---------------------------------------------------------------------------------------------------------------
# Vega-Lite specs (website component; same CSVs)
# ---------------------------------------------------------------------------------------------------------------

def _vl_base(title, desc, csv_name):
    return {"$schema": "https://vega.github.io/schema/vega-lite/v5.json", "title": title, "description": desc,
            "data": {"url": csv_name, "format": {"type": "csv"}}, "config": {"aria": True, "font": "sans-serif",
                                                                         "axis": {"labelFontSize": 12,
                                                                                  "titleFontSize": 12}}}


def vega_specs(res: Path, captions: dict) -> list:
    slice_scale = {"domain": ["all", "seen", "unseen"], "range": [OKABE["blue"], OKABE["orange"], OKABE["vermillion"]]}
    shape_scale = {"domain": ["all", "seen", "unseen"], "range": ["circle", "square", "triangle-up"]}
    order = ORDER_A + ORDER_B
    fig2 = _vl_base(*captions["figure-2-paired-gains"], f"paired-gains-{VERSION}.csv")
    fig2.update({
        "transform": [{"filter": {"field": "family", "equal": "lr"}},
                      {"filter": {"field": "slice", "oneOf": ["all", "seen", "unseen"]}},
                      {"filter": {"field": "contrast", "oneOf": order}}],
        "width": 420, "height": {"step": 14},
        "encoding": {"y": {"field": "contrast", "type": "nominal", "sort": order, "title": None},
                     "yOffset": {"field": "slice", "sort": ["all", "seen", "unseen"]}},
        "layer": [
            {"data": {"values": [{"lo": -DELTA_MIN, "hi": DELTA_MIN}]},
             "mark": {"type": "rect", "color": "#e6e6e6", "aria": False},
             "encoding": {"x": {"field": "lo", "type": "quantitative"}, "x2": {"field": "hi"}, "y": None,
                          "yOffset": None}},
            {"mark": {"type": "rule"}, "encoding": {
                "x": {"field": "ci_low", "type": "quantitative", "title": "ΔAUC, paired on the same impressions"},
                "x2": {"field": "ci_high"}, "color": {"field": "slice", "scale": slice_scale}}},
            {"mark": {"type": "point", "filled": True, "size": 60}, "encoding": {
                "x": {"field": "estimate", "type": "quantitative"},
                "color": {"field": "slice", "scale": slice_scale, "title": "Articles"},
                "shape": {"field": "slice", "scale": shape_scale, "title": "Articles"},
                "description": {"field": "contrast"},
                "tooltip": [{"field": "definition"}, {"field": "slice"}, {"field": "estimate", "format": "+.4f"},
                            {"field": "ci_low", "format": "+.4f"}, {"field": "ci_high", "format": "+.4f"},
                            {"field": "n_rows", "format": ","}, {"field": "n_articles"},
                            {"field": "interpretation"}]}}]})
    fig3a = _vl_base(*captions["figure-3a-window-stability"], f"window-deltas-{VERSION}.csv")
    role_col = {"domain": list(PERIOD), "range": [PERIOD[r][0] for r in PERIOD]}
    role_shape = {"domain": list(PERIOD), "range": ["square", "circle"]}
    mid = {"calculate": "(time(toDate(datum.start_utc)) + time(toDate(datum.end_utc))) / 2", "as": "mid"}
    x_mid = {"field": "mid", "type": "temporal", "title": "Scored 2-hour block (UTC)"}

    def panel(c, name):
        is_c = f"datum.contrast == '{c}'"
        pooled = f"{is_c} && indexof(datum.window, 'pooled_') == 0"
        single = f"{is_c} && indexof(datum.window, 'pooled_') != 0 && isValid(datum.delta)"
        return {"title": {"text": name, "anchor": "start"}, "width": 460, "height": 170, "layer": [
            {"data": {"values": [{"lo": -DELTA_MIN, "hi": DELTA_MIN}]},
             "mark": {"type": "rect", "color": "#e6e6e6", "aria": False},
             "encoding": {"y": {"field": "lo", "type": "quantitative"}, "y2": {"field": "hi"}}},
            {"transform": [{"filter": pooled}],
             "mark": {"type": "rect", "opacity": 0.25},
             "encoding": {"x": {"field": "start_utc", "type": "temporal"}, "x2": {"field": "end_utc"},
                          "y": {"field": "ci_low", "type": "quantitative", "title": "ΔAUC"}, "y2": {"field": "ci_high"},
                          "color": {"field": "role", "scale": role_col, "title": "Period"},
                          "tooltip": [{"field": "window"}, {"field": "delta", "format": "+.4f"},
                                      {"field": "ci_low", "format": "+.4f"}, {"field": "ci_high", "format": "+.4f"},
                                      {"field": "n_pos", "format": ","}, {"field": "n_neg", "format": ","}]}},
            {"transform": [{"filter": pooled}],
             "mark": {"type": "rule", "strokeWidth": 2},
             "encoding": {"x": {"field": "start_utc", "type": "temporal"}, "x2": {"field": "end_utc"},
                          "y": {"field": "delta", "type": "quantitative"},
                          "color": {"field": "role", "scale": role_col, "title": "Period"}}},
            {"transform": [{"filter": pooled}, mid,
                           {"calculate": "'Pooled ' + datum.role + ': ' + format(datum.delta, '+.4f') + ' [' + "
                                         "format(datum.ci_low, '+.4f') + ', ' + format(datum.ci_high, '+.4f') + ']'",
                            "as": "pooled_label"}],
             "mark": {"type": "text", "baseline": "top", "dy": 2, "fontSize": 11},
             "encoding": {"x": x_mid, "y": {"value": 0}, "text": {"field": "pooled_label"}}},
            {"transform": [{"filter": single}, mid],
             "mark": "rule",
             "encoding": {"x": x_mid, "y": {"field": "ci_low", "type": "quantitative"}, "y2": {"field": "ci_high"},
                          "color": {"field": "role", "scale": role_col, "title": "Period"}}},
            {"transform": [{"filter": single}, mid],
             "mark": {"type": "point", "strokeWidth": 1.5},
             "encoding": {"x": x_mid, "y": {"field": "delta", "type": "quantitative"},
                          "color": {"field": "role", "scale": role_col, "title": "Period"},
                          "shape": {"field": "role", "scale": role_shape, "title": "Period"},
                          "fill": {"condition": {"test": "datum.role == 'assessment'", "value": PERIOD["assessment"][0]},
                                   "value": "white"},
                          "size": {"field": "pair_weight", "type": "quantitative", "legend": None},
                          "description": {"field": "window"},
                          "tooltip": [{"field": "window"}, {"field": "role"}, {"field": "delta", "format": "+.4f"},
                                      {"field": "ci_low", "format": "+.4f"}, {"field": "ci_high", "format": "+.4f"},
                                      {"field": "n_pos", "format": ","}, {"field": "n_neg", "format": ","}]}},
            {"data": {"url": f"sensitivity-{VERSION}.csv", "format": {"type": "csv"}},
             "transform": [{"filter": f"datum.analysis == 'S-STATIC' && {is_c} && test(/^w[0-9]+$/, datum.slice)"},
                           {"lookup": "slice", "from": {"data": {"url": f"window-deltas-{VERSION}.csv",
                                                                 "format": {"type": "csv"}},
                                                        "key": "window", "fields": ["start_utc", "end_utc"]}},
                           mid],
             "mark": {"type": "point", "shape": "cross", "color": OKABE["black"], "size": 40, "xOffset": 10},
             "encoding": {"x": x_mid, "y": {"field": "estimate", "type": "quantitative"},
                          "tooltip": [{"field": "analysis"}, {"field": "slice", "title": "window"},
                                      {"field": "estimate", "format": "+.4f"}, {"field": "note"}]}}]}

    fig3a.update({"vconcat": [panel("cos", "Δcos = Dc − Dm (primary)"),
                              panel("pers", "Δpers = D − C (key secondary)")]})
    fig3b = _vl_base(*captions["figure-3b-reliability"], f"arm-metrics-{VERSION}.csv")
    fig3b.update({
        "transform": [{"filter": "datum.calibration_slope != null && datum.sauc_all_ci_low != null"}],
        "width": 360, "height": 260,
        "layer": [
            {"mark": "rule", "encoding": {"x": {"field": "sauc_all_ci_low", "type": "quantitative",
                                                "scale": {"zero": False},
                                                "title": "Within-window discrimination (sAUC, all rows)"},
                                          "x2": {"field": "sauc_all_ci_high"},
                                          "y": {"field": "calibration_slope", "type": "quantitative",
                                                "title": "Calibration slope (population scale)"}}},
            {"mark": {"type": "point", "filled": True, "size": 80}, "encoding": {
                "x": {"field": "sauc_all", "type": "quantitative"}, "y": {"field": "calibration_slope",
                                                                          "type": "quantitative"},
                "shape": {"field": "arm"}, "color": {"field": "arm", "scale": {"range": list(OKABE.values())}},
                "tooltip": [{"field": "arm"}, {"field": "sauc_all", "format": ".4f"},
                            {"field": "calibration_slope", "format": ".3f"}, {"field": "log_loss", "format": ".3f"}]}},
            {"mark": {"type": "text", "dx": 8, "align": "left"}, "encoding": {
                "x": {"field": "sauc_all", "type": "quantitative"}, "y": {"field": "calibration_slope",
                                                                          "type": "quantitative"},
                "text": {"field": "arm"}}}]})
    fig4 = _vl_base(*captions["figure-4-sensitivity"], f"sensitivity-{VERSION}.csv")
    fig4.update({
        "transform": [{"filter": {"field": "contrast", "oneOf": ["cos", "pers"]}},
                      {"filter": {"field": "slice", "oneOf": ["all", "unseen"]}},
                      {"filter": {"field": "analysis", "oneOf": SENS_ORDER}}],
        "facet": {"column": {"field": "contrast", "type": "nominal", "title": None}},
        "spec": {"width": 260, "height": {"step": 16},
                 "encoding": {"y": {"field": "analysis", "type": "nominal", "sort": SENS_ORDER, "title": None},
                              "yOffset": {"field": "slice"}},
                 "layer": [{"mark": "rule", "encoding": {"x": {"field": "ci_low", "type": "quantitative",
                                                               "title": "ΔAUC"}, "x2": {"field": "ci_high"},
                                                         "color": {"field": "slice", "scale": slice_scale}}},
                           {"mark": {"type": "point", "size": 50}, "encoding": {
                               "x": {"field": "estimate", "type": "quantitative"},
                               "color": {"field": "slice", "scale": slice_scale},
                               "shape": {"field": "slice", "scale": shape_scale},
                               "tooltip": [{"field": "analysis"}, {"field": "slice"},
                                           {"field": "estimate", "format": "+.4f"}, {"field": "interval"},
                                           {"field": "category"}, {"field": "reading"}]}}]}})
    files = []
    for name, spec in (("figure-2-paired-gains", fig2), ("figure-3a-window-stability", fig3a),
                       ("figure-3b-discrimination-calibration", fig3b), ("figure-4-sensitivity", fig4)):
        p = res / f"{name}-{VERSION}.vl.json"
        p.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
        files.append(p.name)
    return files


def render_all(res: Path) -> dict:
    out = res / "figures"
    files, captions = [], {}
    for fn in (figure1, figure2, figure3a, figure3b, figure4):
        f, cap = fn(res, out)
        files += f
        captions[f[0].rsplit(".", 1)[0]] = cap
    caps = ["# Figure captions (generated by `python -m apc figures`; do not edit)", ""]
    for stem, (title, desc) in captions.items():
        caps += [f"## {title}", "", f"Files: `figures/{stem}.pdf`, `figures/{stem}.svg`", "", desc, ""]
    (out / "captions.md").write_text("\n".join(caps))
    files += vega_specs(res, captions)
    return {"figures": files, "captions": "figures/captions.md"}


def render_print(res: Path, out: Path) -> dict:
    """Print variants (PDF only) of Figures 1-4 from the same CSV files, named print-<release stem>.pdf. Captions,
    SVG and Vega-Lite specs stay with the release (`render_all`)."""
    files = []
    for fn in (figure1, figure2, figure3a, figure3b, figure4):
        f, _ = fn(res, out, PRINT)
        files += f
    return {"figures": files, "out": str(out)}
