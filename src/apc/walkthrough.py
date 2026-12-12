"""Public walkthrough of the aggregate release: load, verify, tabulate and plot.

Everything here reads only the reviewed aggregate CSV files in `results/` (release v1.0) and their data manifest.
No row-level data, no model fitting, no private input. The functions back the notebook
`notebooks/walkthrough.ipynb`, the README figures and the data file of the website's case study.

Withheld cells are blank in the CSV files. They are returned as `None` and never filled in.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
MANIFEST = "data-manifest-v1.0.json"
LABEL = "protocol-locked re-analysis of previously explored data"

# Contrasts of the frozen protocol (section 1.4), in reading order. Each is a paired difference in
# window-stratified ROC AUC between two feature sets fitted with L2 logistic regression.
CONTRASTS = {
    "cos": ("Dc − Dm", "Two reader–article cosines (primary)"),
    "pers": ("D − C", "All reader features (key secondary)"),
    "cos_swap": ("Dc − Dc_sh", "Cosines with the reader's own profile vs. a donor's"),
    "swap": ("D − Dsh", "All reader features, own profile vs. a donor's"),
    "meta": ("Dm − C", "Reader activity and profile shape"),
    "prof": ("D − Dc", "Raw profile vectors beyond the cosines"),
    "cap": ("Dsh − Dm", "Donor-profile cosines (capacity diagnostic)"),
    "ctx": ("A − S", "Time of day and section beyond slot"),
    "pop": ("B − A", "Closed-batch popularity"),
    "content": ("C − B", "Article topic vector"),
}
HEADLINE = ("cos", "pers")
SLICES = ("all", "seen", "unseen")


def _num(value: str):
    """CSV cell to float, or None for a blank (withheld or not applicable) cell."""
    return float(value) if value not in ("", None) else None


def _int(value: str):
    return int(float(value)) if value not in ("", None) else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Release:
    """The aggregate release: the data manifest and the nine CSV tables, keyed by file stem without version."""

    directory: Path
    manifest: dict
    tables: dict = field(default_factory=dict)

    @property
    def threshold(self) -> float:
        """The prespecified research threshold for a paired sAUC gain (protocol: delta_min)."""
        return 0.005

    def table(self, name: str) -> list[dict]:
        return self.tables[name]


def load_release(directory: Path | str | None = None) -> Release:
    """Read the data manifest and every CSV file it lists."""
    d = Path(directory) if directory else RESULTS
    manifest = json.loads((d / MANIFEST).read_text(encoding="utf-8"))
    tables = {}
    for entry in manifest["files"]:
        name = entry["file_name"].replace("-v1.0.csv", "")
        with open(d / entry["file_name"], newline="", encoding="utf-8") as f:
            tables[name] = list(csv.DictReader(f))
    return Release(d, manifest, tables)


def verify_release(release: Release) -> list[dict]:
    """Check each file's size and SHA-256 against the manifest. Returns one record per file."""
    out = []
    for entry in release.manifest["files"]:
        p = release.directory / entry["file_name"]
        digest = sha256_file(p)
        out.append({"file": entry["file_name"], "bytes": p.stat().st_size, "sha256": digest,
                    "ok": digest == entry["sha256"] and p.stat().st_size == entry["bytes"]})
    return out


def _reading(row: dict) -> str:
    return row["interpretation"] or ("descriptive slice" if row["slice"] == "seen" else "")


def contrast_rows(release: Release, contrasts=tuple(CONTRASTS), slices=SLICES, family="lr") -> list[dict]:
    """Paired gains (estimate and 95 % paired article-bootstrap interval) for the given contrasts and slices."""
    rows = []
    index = {(r["contrast"], r["family"], r["slice"]): r for r in release.table("paired-gains")}
    for c in contrasts:
        for s in slices:
            r = index.get((c, family, s))
            if r is None:
                continue
            rows.append({
                "contrast": c, "definition": CONTRASTS[c][0], "description": CONTRASTS[c][1], "slice": s,
                "estimate": _num(r["estimate"]), "ci_low": _num(r["ci_low"]), "ci_high": _num(r["ci_high"]),
                "reading": _reading(r), "n_rows": _int(r["n_rows"]), "n_pos": _int(r["n_pos"]),
                "n_neg": _int(r["n_neg"]), "n_articles": _int(r["n_articles"]), "disclosure": r["disclosure"],
            })
    return rows


def headline_table(release: Release) -> list[dict]:
    """The registered result: Δcos and Δpers on the six assessment windows, all / seen / unseen articles."""
    return contrast_rows(release, HEADLINE, SLICES)


def period_table(release: Release, contrast: str = "cos") -> list[dict]:
    """Per development fold (V1–V3, 12–18 UTC) and assessment window (w1–w6, 18–06 UTC), plus both pools."""
    rows = []
    for r in release.table("window-deltas"):
        if r["contrast"] != contrast:
            continue
        rows.append({
            "id": r["window"], "role": r["role"], "pooled": r["window"].startswith("pooled"),
            "start_utc": r["start_utc"], "end_utc": r["end_utc"], "estimate": _num(r["delta"]),
            "ci_low": _num(r["ci_low"]), "ci_high": _num(r["ci_high"]), "n_pos": _int(r["n_pos"]),
            "n_neg": _int(r["n_neg"]), "n_articles": _int(r["n_articles"]),
        })
    return rows


def arm_table(release: Release, arms=("S", "A", "B", "C", "Dm", "Dc", "D", "hgb_D", "mlp_D")) -> list[dict]:
    """Absolute window-stratified AUC (discrimination) and calibration of each feature set."""
    index = {r["arm"]: r for r in release.table("arm-metrics")}
    out = []
    for a in arms:
        r = index[a]
        out.append({
            "arm": a, "family": r["family"], "selected": r["winner_alias"] == "winner",
            "sauc": _num(r["sauc_all"]), "ci_low": _num(r["sauc_all_ci_low"]), "ci_high": _num(r["sauc_all_ci_high"]),
            "calibration_slope": _num(r["calibration_slope"]),
            "calibration_intercept": _num(r["calibration_intercept"]), "log_loss": _num(r["log_loss"]),
            # Population-scale metrics exist only for the arms the protocol evaluates on that scale; a blank there
            # means "not computed", whereas a blank in an evaluated arm means "withheld" (disclosure review).
            "population_metrics": "computed" if r["metrics_disclosure"] else "not computed",
        })
    return out


def format_interval(row: dict, digits: int = 4, typographic: bool = False) -> str:
    text = f"{row['estimate']:+.{digits}f} [{row['ci_low']:+.{digits}f}, {row['ci_high']:+.{digits}f}]"
    return text.replace("-", "\u2212") if typographic else text


POPULATION_METRICS = ("calibration_slope", "calibration_intercept", "log_loss")


def markdown_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    """A small Markdown table; numbers keep four decimals with a sign.

    A blank cell reads "withheld" (disclosure review), except a population-scale metric of an arm whose
    population metrics the protocol does not compute, which reads "not computed"."""
    def cell(row, key):
        v = row[key]
        if v is None:
            if key in POPULATION_METRICS and row.get("population_metrics") == "not computed":
                return "not computed"
            return "withheld"
        if isinstance(v, float):
            return f"{v:+.4f}" if abs(v) < 0.2 else f"{v:.3f}"
        return str(v)
    head = "| " + " | ".join(t for _, t in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(cell(r, k) for k, _ in columns) + " |" for r in rows]
    return "\n".join([head, rule, *body])


class Table:
    """Rows shown as a Markdown table: rendered by Jupyter, printed as text elsewhere."""

    def __init__(self, rows: list[dict], columns: list[tuple[str, str]]):
        self.rows, self.columns = rows, columns

    def _repr_markdown_(self) -> str:
        return markdown_table(self.rows, self.columns)

    def __str__(self) -> str:
        return markdown_table(self.rows, self.columns)

    __repr__ = __str__


HEADLINE_COLUMNS = [("definition", "Contrast"), ("slice", "Articles"), ("estimate", "Estimate"),
                    ("ci_low", "2.5 %"), ("ci_high", "97.5 %"), ("reading", "Reading (protocol)")]
PERIOD_COLUMNS = [("id", "Fold or window"), ("role", "Period"), ("start_utc", "From (UTC)"),
                  ("estimate", "Estimate"), ("ci_low", "2.5 %"), ("ci_high", "97.5 %")]
ARM_COLUMNS = [("arm", "Feature set"), ("family", "Model"), ("sauc", "sAUC"), ("ci_low", "2.5 %"),
               ("ci_high", "97.5 %"), ("calibration_slope", "Calibration slope")]


def headline_from_latex(path: Path | None = None) -> list[dict]:
    """Numbers of the committed LaTeX headline table, for the cross-check in the walkthrough."""
    import re

    text = (path or RESULTS / "tables" / "headline-v1.0.tex").read_text(encoding="utf-8")
    out = []
    for m in re.finditer(r"&\s*(all|seen|unseen)\s*&\s*([+-]?\d\.\d{4})\s*&\s*\[([+-]?\d\.\d{4}),\s*([+-]?\d\.\d{4})\]",
                         text):
        out.append({"slice": m[1], "estimate": float(m[2]), "ci_low": float(m[3]), "ci_high": float(m[4])})
    return out


# --------------------------------------------------------------------------------------------- figures

THEMES = {
    "light": {"fg": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0", "band": "#e6e9ec",
              "series": ("#0b6bcb", "#c2410c", "#7c3aed")},
    "dark": {"fg": "#f0f6fc", "muted": "#9198a1", "grid": "#3d444d", "band": "#262c36",
             "series": ("#58a6ff", "#ff9e64", "#c4a5ff")},
}


SAVE_RC = {"svg.hashsalt": "apc-walkthrough", "svg.fonttype": "path"}


def _rc(theme: str) -> dict:
    """Matplotlib settings of one theme; applied only while a walkthrough figure is built (global state untouched)."""
    t = THEMES[theme]
    return {**SAVE_RC, "font.size": 11, "font.family": "DejaVu Sans",
            "axes.edgecolor": t["muted"], "axes.labelcolor": t["fg"], "xtick.color": t["fg"], "ytick.color": t["fg"],
            "text.color": t["fg"], "axes.facecolor": "none", "figure.facecolor": "none", "savefig.facecolor": "none",
            "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}


def _themed(build):
    """Run a figure builder inside its theme's rc context."""
    import functools

    @functools.wraps(build)
    def wrapper(release, *args, theme: str = "light", **kwargs):
        import matplotlib

        with matplotlib.rc_context(_rc(theme)):
            return build(release, *args, t=THEMES[theme], **kwargs)
    return wrapper


@_themed
def plot_headline(release: Release, t: dict):
    """Δcos and Δpers with 95 % intervals, zero and the ±0.005 research threshold (``theme="light"|"dark"``).
    Returns a matplotlib figure."""
    import matplotlib.pyplot as plt

    rows = headline_table(release)
    fig, ax = plt.subplots(figsize=(8.0, 3.9), layout="constrained")
    labels = {"cos": "Δcos = Dc − Dm\ntwo cosine features\n(primary)", "pers": "Δpers = D − C\nall reader features\n(key secondary)"}
    offsets = {"all": -0.22, "seen": 0.0, "unseen": 0.22}
    names = {"all": "all articles", "seen": "articles seen in fitting", "unseen": "articles unseen in fitting"}
    ax.axvspan(-release.threshold, release.threshold, color=t["band"], zorder=0, lw=0)
    ax.axvline(0, color=t["muted"], lw=1, zorder=1)
    for k, s in enumerate(SLICES):
        sel = [r for r in rows if r["slice"] == s]
        ys = [HEADLINE.index(r["contrast"]) + offsets[s] for r in sel]
        xs = [r["estimate"] for r in sel]
        err = [[r["estimate"] - r["ci_low"] for r in sel], [r["ci_high"] - r["estimate"] for r in sel]]
        ax.errorbar(xs, ys, xerr=err, fmt="o", ms=6, lw=1.8, capsize=3, color=t["series"][k], label=names[s],
                    mfc=t["series"][k] if s != "seen" else "none", zorder=3)
    ax.set_yticks(range(len(HEADLINE)), [labels[c] for c in HEADLINE])
    ax.set_ylim(1.4, -0.55)
    ax.set_xlabel("Paired gain in window-stratified ROC AUC (95 % article-bootstrap interval)")
    ax.grid(axis="x", color=t["grid"], lw=0.6)
    ax.set_xlim(-0.02, 0.13)
    ax.text(release.threshold + 0.0015, -0.45, "shaded: ±0.005 research threshold", color=t["muted"],
            fontsize=9, va="center")
    fig.legend(loc="outside upper center", ncol=3, fontsize=9.5, handletextpad=0.3, columnspacing=1.2)
    return fig


@_themed
def plot_periods(release: Release, contrast: str = "cos", *, t: dict):
    """Per-fold and per-window estimates for one contrast, development (12–18 UTC) vs assessment (18–06 UTC)
    (``theme="light"|"dark"``)."""
    import matplotlib.pyplot as plt

    rows = period_table(release, contrast)
    fig, ax = plt.subplots(figsize=(8.0, 3.8), layout="constrained")
    singles = [r for r in rows if not r["pooled"]]
    xs = list(range(len(singles)))
    ax.axhspan(-release.threshold, release.threshold, color=t["band"], lw=0, zorder=0)
    ax.axhline(0, color=t["muted"], lw=1)
    for x, r in zip(xs, singles):
        c = t["series"][0] if r["role"] == "assessment" else t["series"][1]
        ax.errorbar([x], [r["estimate"]], yerr=[[r["estimate"] - r["ci_low"]], [r["ci_high"] - r["estimate"]]],
                    fmt="o" if r["role"] == "assessment" else "s", color=c, capsize=3, lw=1.6,
                    mfc=c if r["role"] == "assessment" else "none", ms=6)
    n_dev = sum(1 for r in singles if r["role"] == "development")
    split = n_dev - 0.5
    ax.axvline(split, color=t["muted"], lw=0.8, ls="--")
    pools = {r["role"]: r for r in rows if r["pooled"]}
    spans = {"development": (-0.45, split - 0.15), "assessment": (split + 0.1, len(singles) - 0.6)}
    titles = {"development": "development folds, 12–18 UTC", "assessment": "assessment windows, 18–06 UTC"}
    for role, colour in (("development", t["series"][1]), ("assessment", t["series"][0])):
        lo, hi = spans[role]
        pool = pools[role]
        ax.fill_between([lo, hi], pool["ci_low"], pool["ci_high"], color=colour, alpha=0.12, lw=0, zorder=1)
        ax.plot([lo, hi], [pool["estimate"]] * 2, color=colour, lw=1.4, zorder=2)
        ax.text((lo + hi) / 2, 0.107, f"{titles[role]}\npooled {format_interval(pool, typographic=True)}",
                ha="center", va="center", fontsize=8.5, color=colour)
    ax.set_xticks(xs, [r["id"] for r in singles])
    ax.set_ylabel("Paired gain Δcos (ΔAUC)" if contrast == "cos" else "Paired gain Δpers (ΔAUC)")
    ax.set_ylim(-0.06, 0.125)
    ax.grid(axis="y", color=t["grid"], lw=0.6)
    return fig


def figure_svg(fig) -> bytes:
    """The deterministic SVG of a figure (no date, fixed hash salt, text as paths)."""
    import io

    import matplotlib

    buf = io.BytesIO()
    with matplotlib.rc_context(SAVE_RC):
        fig.savefig(buf, format="svg", metadata={"Date": None, "Creator": "apc walkthrough"}, transparent=True)
    return buf.getvalue()


def save_figure(fig, path: Path) -> Path:
    """Write a figure's deterministic SVG (see `figure_svg`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(figure_svg(fig))
    return path


class SvgFigure:
    """A figure shown by Jupyter as exactly the SVG that `save_figure` writes, so an executed notebook can be
    compared byte for byte with the README figures. The pyplot figure is closed, so it is not shown twice."""

    def __init__(self, fig):
        import matplotlib.pyplot as plt

        self.svg = figure_svg(fig).decode("utf-8")
        plt.close(fig)

    def _repr_svg_(self) -> str:
        return self.svg

    def __repr__(self) -> str:
        return f"<SVG figure, {len(self.svg.encode('utf-8'))} bytes>"


def readme_figures(release: Release, out_dir: Path) -> list[Path]:
    """The README's figures, light and dark variants, from the release CSV files."""
    import matplotlib.pyplot as plt

    written = []
    for theme in ("light", "dark"):
        for stem, make in (("headline", plot_headline), ("periods", plot_periods)):
            fig = make(release, theme=theme)
            written.append(save_figure(fig, out_dir / f"{stem}-{theme}.svg"))
            plt.close(fig)
    return written


# --------------------------------------------------------------------------------------------- website data

def web_payload(release: Release) -> dict:
    """The case study's data, from released cells only. Withheld cells stay None (null in JSON)."""
    timeline = [{
        "block": r["block"], "start_utc": r["start_utc"], "end_utc": r["end_utc"], "closes_utc": r["closes_utc"],
        "rows": _int(r["rows"]), "positives": _int(r["positives"]), "negatives": _int(r["negatives"]),
        "articles": _int(r["articles"]), "unseen_rows": _int(r["unseen_rows"]),
        "lanes": {k: r[k] for k in ("fold1", "fold2", "fold3", "window1", "window2", "window3", "window4",
                                     "window5", "window6") if r[k]},
    } for r in release.table("split-timeline")]
    origins = [{
        "id": r["id"], "role": r["role"], "origin_utc": r["origin_utc"], "fit_first_block": r["fit_first_block"],
        "fit_last_block": r["fit_last_block"], "gap_block": r["gap_block"], "scored_block": r["scored_block"],
        "fit_rows": _int(r["fit_rows"]), "scored_rows": _int(r["scored_rows"]),
        "scored_positives": _int(r["scored_positives"]), "unseen_rows": _int(r["unseen_rows"]),
    } for r in release.table("split-origins")]
    bins = [{
        "arm": r["arm"], "arm_resolved": r["arm_resolved"], "bin": _int(r["bin"]), "p_low": _num(r["p_low"]),
        "p_high": _num(r["p_high"]), "mean_pred": _num(r["mean_pred"]), "obs_rate": _num(r["obs_rate"]),
        "ci_low": _num(r["ci_low"]), "ci_high": _num(r["ci_high"]), "n_articles": _int(r["n_articles"]),
    } for r in release.table("calibration-bins")]
    sens = [{
        "analysis": r["analysis"], "contrast": r["contrast"], "slice": r["slice"], "estimate": _num(r["estimate"]),
        "ci_low": _num(r["ci_low"]), "ci_high": _num(r["ci_high"]), "reading": r["reading"],
    } for r in release.table("sensitivity") if r["contrast"] in ("cos", "pers") and r["slice"] in ("all", "unseen")]
    return {
        "schema": "aftenposten-click-prediction/web-data/1",
        "label": LABEL,
        "release": {
            "version": release.manifest["manifest_version"],
            "protocol_id": release.manifest["protocol_id"],
            "manifest_sha256": sha256_file(release.directory / MANIFEST),
            "files": {e["file_name"]: e["sha256"] for e in release.manifest["files"]},
        },
        "threshold": release.threshold,
        "bootstrap": {"B": 2000, "seed": 20181102, "cluster": "article"},
        "headline": headline_table(release),
        "contrasts": contrast_rows(release),
        "periods": {c: period_table(release, c) for c in HEADLINE},
        "arms": arm_table(release),
        "calibration_bins": bins,
        "timeline": timeline,
        "origins": origins,
        "sensitivity": sens,
    }


def write_web_payload(release: Release, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(web_payload(release), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
