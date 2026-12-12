"""Local disclosure and reproduction review of the aggregate release in `results/` (artifact contract 5-6).

Public checks (no private inputs): P1 cells and withheld values in the CSV files, timestamps and paths in every file,
chart specifications (data sources, fields, tooltips), the figures re-rendered from the CSV files (byte-identical
files, plotted coordinates and printed numbers equal to the CSV values) and the LaTeX table.

    PYTHONPATH=src .venv-figures/bin/python scripts/review_results.py [--print-figures [DIR]]

`--print-figures` also reviews the print variants (`python -m apc figures --profile print`, default DIR
report/figures): byte-identical to a fresh render, the same plotted-coordinate and printed-number
checks as the release figures, timestamps, embedded fonts, no creation dates, and the page size and the smallest
text size once the figure is included at min(natural width, 130 mm).

Private checks (`--private`, needs APC_DATA_DIR and the canonical runs under APC_OUTPUT_DIR; prints only booleans
and ratios, never counts, keys or rows): whether the released numbers let a reader estimate a P1-suppressed F5
count, and whether any view, creation or publication timestamp of the extract (the article key is built from the
last two) appears in `results/`, the docs or any blob reachable in Git history.

Exit status 1 if any check fails."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
VERSION = "v1.0"
MIN_POS, MIN_NEG, MIN_ART = 10, 10, 3
LR_TOPIC = ("C", "Dm", "Dc", "D")
FAIL: list = []


def check(ok: bool, what: str):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        FAIL.append(what)


def read_csv(p: Path) -> list:
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def num(v):
    return None if v in ("", None) else float(v)


# --------------------------------------------------------------------------------------------------------------
# 1. CSV files: P1 cells, withheld values, identifiers
# --------------------------------------------------------------------------------------------------------------

def check_csvs(res: Path):
    csvs = sorted(res.glob(f"*-{VERSION}.csv"))
    check(len(csvs) == 9, f"nine CSV files ({len(csvs)})")
    for p in csvs:
        rows = read_csv(p)
        cols = rows[0].keys() if rows else []
        trip = [("n_pos", "n_neg", "n_articles"), ("positives", "negatives", "articles")]
        for a, b, c in trip:
            if a in cols:
                bad = [r for r in rows if r[a] not in ("", None) and (int(r[a]) < MIN_POS or int(r[b]) < MIN_NEG
                                                                    or int(r[c]) < MIN_ART)]
                check(not bad, f"{p.name}: every published cell has >= 10 positives, >= 10 negatives, >= 3 articles")
        sup = [r for r in rows if r.get("disclosure", "").startswith("suppressed")]
        for r in sup:
            filled = [k for k in ("estimate", "ci_low", "ci_high", "n_rows", "n_pos", "n_neg", "delta", "mean_pred",
                                  "obs_rate") if r.get(k) not in ("", None)]
            check(not filled, f"{p.name}: suppressed row is blank ({r.get('contrast') or r.get('arm')})")
        banned = {"article", "article_key", "created", "published", "row_id", "user", "reader"}
        check(not (set(cols) & banned), f"{p.name}: no identifier columns")
    am = {r["arm"]: r for r in read_csv(res / f"arm-metrics-{VERSION}.csv")}
    pe = read_csv(res / f"prediction-extremes-{VERSION}.csv")
    for a in LR_TOPIC:
        for sc in ("assessment", "development"):
            r = next(x for x in pe if x["arm"] == a and x["scope"] == sc)
            check(r["n_above_0_99_sample_scale"] == "" and r["share_above_0_99_sample_scale"] == "",
                  f"prediction-extremes: {a} {sc} count and share suppressed")
        r = am[a]
        check(r["n_above_0_99_sample_scale"] == "" and r["share_above_0_99_sample_scale"] == "",
              f"arm-metrics: {a} extremes suppressed")
        check(r["brier"] == "", f"arm-metrics: {a} Brier withheld" + (" (no metric)" if not r["log_loss"] else ""))
    cb = read_csv(res / f"calibration-bins-{VERSION}.csv")
    for a in sorted({r["arm"] for r in cb}):
        rr = sorted((r for r in cb if r["arm"] == a), key=lambda r: int(r["bin"]))
        check(rr[0]["p_low"] == "" and rr[-1]["p_high"] == "", f"calibration-bins: {a} outer edges withheld")
        if a in LR_TOPIC:
            thr = float(next(x for x in pe if x["arm"] == a)["threshold_population_scale"])
            open_bins = [r for r in rr if r["mean_pred"] != ""]
            check(all(num(r["p_high"]) is not None and num(r["p_high"]) <= thr for r in open_bins),
                  f"calibration-bins: {a} mean prediction withheld in every bin reaching the 0.99 equivalent")
    f5 = [r for r in read_csv(res / f"sensitivity-{VERSION}.csv") if "F5" in r["analysis"]]
    check(f5 and all(r["ci_low"] == r["ci_high"] == r["n_rows"] == r["n_pos"] == r["n_neg"] == r["n_articles"] == ""
                     for r in f5), "sensitivity: F5 exclusion rows are point estimates without counts or intervals")


# --------------------------------------------------------------------------------------------------------------
# 2. Every file: timestamps, paths, secrets-like strings
# --------------------------------------------------------------------------------------------------------------

ISO = re.compile(r"\d{4}-\d{2}-\d{2}[T ](\d{2}):(\d{2})(?::(\d{2}))?")
EPOCH = re.compile(r"(?<![\d.])(1[0-9]{9}|1[0-9]{12})(?![\d.])")
PATHS = re.compile(r"/Users/|/home/|\\\\Users\\\\|/private/tmp|apc-data|@[A-Za-z0-9-]+\.[A-Za-z]{2,}")
SECRET = re.compile(r"(?i)(api[_-]?key|password|passwd|secret|token|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY)")


def text_of(p: Path) -> str:
    b = p.read_bytes()
    return b.decode("utf-8", "ignore") if p.suffix != ".pdf" else b.decode("latin-1")


def check_text_file(p: Path, rel):
    s = text_of(p)
    bad_iso = [m.group(0) for m in ISO.finditer(s) if m.group(0)[:3] == "201" and
               (int(m.group(2)) % 5 or (m.group(3) or "00") != "00")]
    check(not bad_iso, f"{rel}: data-period timestamps only at 5-minute design boundaries")
    ep = [m.group(0) for m in EPOCH.finditer(s) if 1514764800 <= int(m.group(0)[:10]) <= 1577836800]
    check(not ep, f"{rel}: no epoch timestamps from 2018-2019")
    check(not PATHS.search(s), f"{rel}: no local paths or e-mail addresses")
    hits = [m.group(0) for m in SECRET.finditer(s)]
    check(not hits, f"{rel}: no credential-like strings" + (f" ({len(hits)} hits)" if hits else ""))


def check_pdf(p: Path, rel):
    b = p.read_bytes()
    check(b"/FontFile" in b, f"{rel}: fonts embedded")
    check(b"/CreationDate" not in b and b"/ModDate" not in b, f"{rel}: no creation dates")


def check_files(res: Path):
    files = sorted(x for x in res.rglob("*") if x.is_file())
    for p in files:
        check_text_file(p, p.relative_to(res))
    for p in res.glob("figures/*.pdf"):
        check_pdf(p, f"figures/{p.name}")


# --------------------------------------------------------------------------------------------------------------
# 3. Chart specifications
# --------------------------------------------------------------------------------------------------------------

WITHHELD_FIELDS = {"brier", "mean_pred", "p_low", "p_high", "n_above_0_99_sample_scale", "share_above_0_99_sample_scale"}


def _walk(o, fn):
    if isinstance(o, dict):
        fn(o)
        for v in o.values():
            _walk(v, fn)
    elif isinstance(o, list):
        for v in o:
            _walk(v, fn)


def check_specs(res: Path):
    for p in sorted(res.glob(f"*-{VERSION}.vl.json")):
        spec = json.loads(p.read_text())
        urls, inline, fields, tips = set(), [], set(), set()

        def fn(d):
            if "url" in d:
                urls.add(d["url"])
            if "values" in d and isinstance(d["values"], list):
                inline.extend(d["values"])
            if "field" in d and isinstance(d["field"], str):
                fields.add(d["field"])
            if "tooltip" in d and isinstance(d["tooltip"], list):
                tips.update(t["field"] for t in d["tooltip"] if isinstance(t, dict) and "field" in t)
        _walk(spec, fn)
        check(all((res / u).exists() and u.endswith(".csv") for u in urls), f"{p.name}: data only from results CSVs")
        check(all(set(v) <= {"lo", "hi"} for v in inline), f"{p.name}: inline values only for the threshold band")
        cols = set()
        for u in urls:
            cols |= set(read_csv(res / u)[0].keys())
        derived = {"lo", "hi", "mid", "pooled_label"}
        check(fields <= cols | derived, f"{p.name}: every encoded field exists in its CSV {sorted(fields - cols - derived)}")
        check(not (tips & WITHHELD_FIELDS), f"{p.name}: tooltips show no withheld field")
        check("Protocol-locked re-analysis of previously explored data" in spec.get("description", ""),
              f"{p.name}: carries the study label")


# --------------------------------------------------------------------------------------------------------------
# 4. Figures re-rendered from the CSV files
# --------------------------------------------------------------------------------------------------------------

def _extract(fig, layout=False) -> dict:
    """Plotted coordinates and printed text of a figure, read before it is saved. `layout` also collects the tick
    labels and every plotted coordinate outside its axes' view limits (print checks; the release path stays as it
    was, so nothing here autoscales a release figure before it is saved)."""
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection
    pts, segs, polys, bars, texts, ticks, outside = set(), [], [], [], [], [], []

    def cut(ax, xy):
        if not layout:
            return []
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        return [(x, y) for x, y in xy if not (x0 <= x <= x1 and y0 <= y <= y1)]
    for ax in fig.axes:
        for ln in ax.lines:
            if ln.get_marker() not in (None, "None", "", " ", "|", "_"):     # errorbar caps are checked as segments
                xy = {(float(x), float(y)) for x, y in ln.get_xydata()}
                pts |= xy
                outside += cut(ax, xy)
        for c in ax.collections:
            if isinstance(c, PathCollection):
                xy = {(float(x), float(y)) for x, y in c.get_offsets()}
                pts |= xy
                outside += cut(ax, xy)
            elif isinstance(c, LineCollection):
                ss = [tuple(map(tuple, s)) for s in c.get_segments()]
                segs += ss
                outside += cut(ax, [p for s in ss for p in s])
            elif isinstance(c, PolyCollection):
                polys += [p.vertices for p in c.get_paths()]
        bars += [(p.get_x(), p.get_y(), p.get_width(), p.get_height()) for p in ax.patches
                 if hasattr(p, "get_width")]
        texts += [t.get_text() for t in ax.texts]
        if ax.get_legend():
            texts += [t.get_text() for t in ax.get_legend().get_texts()]
        if layout:
            ticks += [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels()]
    texts += [t.get_text() for t in fig.texts]
    for lg in fig.legends:
        texts += [t.get_text() for t in lg.get_texts()]
    return {"pts": pts, "segs": segs, "polys": polys, "bars": bars, "texts": texts, "ticks": ticks,
            "outside": outside}


def _has_seg(segs, a, b, fixed=None, axis="y"):
    """A vertical (axis='y') or horizontal (axis='x') segment spanning [a, b], optionally at a fixed coordinate."""
    for s in segs:
        (x0, y0), (x1, y1) = s[0], s[-1]
        if axis == "y" and {round(y0, 12), round(y1, 12)} == {round(a, 12), round(b, 12)} and \
                (fixed is None or abs(x0 - fixed) < 1e-9):
            return True
        if axis == "x" and {round(x0, 12), round(x1, 12)} == {round(a, 12), round(b, 12)}:
            return True
    return False


def _render_spied(render, layout=False) -> dict:
    """Run `render()` with apc.figures._save wrapped, so each figure's plotted data and printed text are read just
    before it is saved. Returns {file stem: extracted data}."""
    import apc.figures as F
    caught, orig = {}, F._save

    def spy(fig, out, stem, title, desc, profile=F.RELEASE):
        key = profile.prefix + stem
        caught[key] = _extract(fig, layout)
        caught[key]["desc"] = desc
        return orig(fig, out, stem, title, desc, profile)
    F._save = spy
    try:
        render()
    finally:
        F._save = orig
    return caught


def _csv_copy(res: Path, tmp: Path) -> Path:
    work = tmp / "results"
    work.mkdir()
    for p in res.glob(f"*-{VERSION}.csv"):
        shutil.copy(p, work / p.name)
    return work


def check_figures(res: Path):
    import apc.figures as F
    tmp = Path(tempfile.mkdtemp())
    try:
        work = _csv_copy(res, tmp)
        caught = _render_spied(lambda: F.render_all(work))
        produced = sorted(x.relative_to(work) for x in work.rglob("*") if x.is_file() and x.suffix != ".csv")
        for rel in produced:
            check((res / rel).exists() and (res / rel).read_bytes() == (work / rel).read_bytes(),
                  f"{rel}: identical to a fresh render from the CSV files")
        disk = sorted(x.relative_to(res) for x in res.rglob("*") if x.is_file() and x.suffix not in (".csv",)
                      and x.name not in ("data-manifest-v1.0.json",) and "tables" not in x.parts)
        check(disk == produced, "no figure, caption or spec file without a generator")
    finally:
        shutil.rmtree(tmp)
    check_plotted(caught, res)

    # captions and SVG text equivalents
    caps = (res / "figures" / "captions.md").read_text()
    for stem, d in caught.items():
        svg = (res / "figures" / f"{stem}.svg").read_text()
        esc = d["desc"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        check(d["desc"] in caps and f"<desc>{esc}</desc>" in svg, f"{stem}: caption equals the SVG description")
        check("Protocol-locked re-analysis of previously explored data" in d["desc"], f"{stem}: carries the label")


def check_plotted(caught: dict, res: Path, print: bool = False):
    """Plotted coordinates and printed numbers of Figures 1-4 against the CSV files. `print`: the print variants
    (file prefix, line breaks inside labels ignored, no footnotes, plus label and layout checks of their own)."""
    import apc.figures as F
    hours = F._hours
    tag = "print figure" if print else "figure"
    pre = F.PRINT.prefix if print else ""

    def texts(c, key="texts"):      # print labels may break a line where the release has a space
        return [" ".join(t.split()) for t in c[key]] if print else c[key]

    def layout(n, c):
        if print:
            check(not c["outside"], f"{tag} {n}: nothing plotted outside the axes ({len(c['outside'])} coordinates)")

    # Figure 1
    c = caught[pre + "figure-1-split-timeline"]
    tl = read_csv(res / f"split-timeline-{VERSION}.csv")
    heights = {round(b[3], 9) for b in c["bars"]}
    check(all(float(b["rows"]) in heights and float(b["positives"]) in heights for b in tl),
          f"{tag} 1: bar heights equal block rows and positives")
    if print:
        allowed = {float(b[k]) for b in tl for k in ("rows", "positives")} | {0.6}   # 0.6: lane bar thickness
        check(heights <= allowed, f"{tag} 1: no bar without a CSV value")
    for o in read_csv(res / f"split-origins-{VERSION}.csv"):
        want = f"{int(o['scored_rows']):,} rows" + (f", {int(o['unseen_rows']):,} unseen" if o["unseen_rows"] else "")
        check(want in texts(c), f"{tag} 1: lane text '{want}'")
    layout(1, c)

    # Figure 2
    c = caught[pre + "figure-2-paired-gains"]
    pg = [r for r in read_csv(res / f"paired-gains-{VERSION}.csv") if r["family"] == "lr"]
    xs = {x for x, _ in c["pts"]}
    sel = [r for r in pg if r["slice"] in ("all", "seen", "unseen") and r["contrast"] in F.ORDER_A + F.ORDER_B
           and r["estimate"]]
    check(all(float(r["estimate"]) in xs for r in sel), f"{tag} 2: {len(sel)} point estimates plotted exactly")
    check(all(_has_seg(c["segs"], float(r["ci_low"]), float(r["ci_high"]), axis="x") for r in sel),
          f"{tag} 2: every interval plotted exactly")
    check(len(c["pts"]) == len(sel), f"{tag} 2: no extra points ({len(c['pts'])} vs {len(sel)})")
    cnt = {r["slice"]: r for r in pg if r["contrast"] == "cos"}
    for s, lab in (("all", "All articles"), ("seen", "Seen in fitting"), ("unseen", "Unseen in fitting")):
        r = cnt[s]
        want = (f"{lab}: {int(r['n_rows']):,} rows, {int(r['n_pos']):,} pos., {int(r['n_neg']):,} neg., "
                f"{int(r['n_articles'])} articles")
        check(want in texts(c), f"{tag} 2: legend counts for {s}")
    if print:
        for cc in ("cos_swap", "swap"):
            r = next(x for x in pg if x["contrast"] == cc and x["slice"] == "all")
            want = f"{F.NAMES[cc]} (identity rows {100 * float(r['identity_fallback_rate']):.1f} %)"
            check(want in texts(c, "ticks"), f"{tag} 2: label '{want}'")
    layout(2, c)

    # Figure 3a
    c = caught[pre + "figure-3a-window-stability"]
    wd = read_csv(res / f"window-deltas-{VERSION}.csv")
    per = [r for r in wd if not r["window"].startswith("pooled")]
    start = {r["window"]: hours(r["start_utc"]) for r in per}
    exp = {(start[r["window"]] + 1, float(r["delta"])) for r in per}
    st = [r for r in read_csv(res / f"sensitivity-{VERSION}.csv") if r["analysis"] == "S-STATIC"
          and r["contrast"] in ("cos", "pers") and r["slice"] in start]
    exp_st = {(start[r["slice"]] + 1.45, float(r["estimate"])) for r in st}
    check(exp <= c["pts"], f"{tag} 3a: {len(exp)} fold and window estimates plotted exactly")
    check(exp_st <= c["pts"], f"{tag} 3a: {len(exp_st)} S-STATIC points plotted exactly")
    check(c["pts"] == exp | exp_st, f"{tag} 3a: no extra points")
    check(all(_has_seg(c["segs"], float(r["ci_low"]), float(r["ci_high"]), start[r["window"]] + 1) for r in per),
          f"{tag} 3a: every per-window interval plotted exactly")
    for r in (x for x in wd if x["window"].startswith("pooled")):
        lo, hi = float(r["ci_low"]), float(r["ci_high"])
        x0, x1 = hours(r["start_utc"]), hours(r["end_utc"])
        ok = any(abs(v[:, 1].min() - lo) < 1e-12 and abs(v[:, 1].max() - hi) < 1e-12 and
                 abs(v[:, 0].min() - x0) < 1e-9 and abs(v[:, 0].max() - x1) < 1e-9 for v in c["polys"])
        check(ok, f"{tag} 3a: {r['contrast']} {r['window']} band spans its interval and period")
        txt = f"{float(r['delta']):+.4f} [{lo:+.4f}, {hi:+.4f}]"
        check(any(txt.replace("-", "−") in t for t in texts(c)) and txt in c["desc"],
              f"{tag} 3a: {r['contrast']} {r['window']} printed as {txt}")
    if not print:      # printed only in the release footnote; the report caption carries it
        cos_st = [float(r["estimate"]) for r in st if r["contrast"] == "cos"]
        rng = f"between {min(cos_st):+.3f} and {max(cos_st):+.3f}"
        check(any(rng in t for t in c["texts"]) and rng in c["desc"], f"figure 3a: S-STATIC range '{rng}' printed")
    layout("3a", c)

    # Figure 3b
    c = caught[pre + "figure-3b-reliability"]
    cb = read_csv(res / f"calibration-bins-{VERSION}.csv")
    shown = {(float(r["mean_pred"]), float(r["obs_rate"])) for r in cb if r["arm"] in ("Dm", "Dc", "D", "winner")
             and r["mean_pred"]}
    held = {(float(r["p_low"]), float(r["obs_rate"])) for r in cb if r["arm"] in ("Dm", "Dc", "D", "winner")
            and not r["mean_pred"] and r["p_low"]}
    am = {r["arm"]: r for r in read_csv(res / f"arm-metrics-{VERSION}.csv")}
    winner = next(a for a, r in am.items() if r["winner_alias"] == "winner" and a != "winner")
    pb = {(float(am[a]["sauc_all"]), float(am[a]["calibration_slope"])) for a in ("S", "Dm", "Dc", "D", winner)}
    check(shown <= c["pts"], f"{tag} 3b: {len(shown)} reliability bins plotted exactly")
    check(held <= c["pts"] and len(held) == 3, f"{tag} 3b: {len(held)} withheld-mean bins at their lower edge")
    check(pb <= c["pts"], f"{tag} 3b: sAUC and calibration slope per arm plotted exactly")
    check(c["pts"] == shown | held | pb, f"{tag} 3b: no extra points (no withheld value plotted)")
    for a in ("S", "Dm", "Dc", "D", winner):
        check(_has_seg(c["segs"], float(am[a]["sauc_all_ci_low"]), float(am[a]["sauc_all_ci_high"]), axis="x"),
              f"{tag} 3b: sAUC interval of {a}")
    for a, nm in (("Dm", "LR Dm"), ("Dc", "LR Dc"), ("D", "LR D"), (winner, "HGB D winner")):
        want = f"{nm} (slope {float(am[a]['calibration_slope']):.2f})"
        check(want in texts(c), f"{tag} 3b: legend '{want}'")
    layout("3b", c)

    # Figure 4
    c = caught[pre + "figure-4-sensitivity"]
    sens = read_csv(res / f"sensitivity-{VERSION}.csv")
    pgi = {(r["contrast"], r["slice"]): r for r in read_csv(res / f"paired-gains-{VERSION}.csv")}
    want = []
    for an in F.SENS_ORDER:
        for cc in ("cos", "pers"):
            for s in ("all", "unseen"):
                r = pgi.get((cc, s)) if an == "registered" else next(
                    (x for x in sens if x["analysis"] == an and x["contrast"] == cc and x["slice"] == s), None)
                if r and r["estimate"]:
                    want.append(r)
    for an, s in (("registered", "all"), ("registered", "real_donor"), ("S-MATCH", "all"), ("S-MATCH", "real_donor")):
        r = pgi.get(("cos_swap", s)) if an == "registered" else next(
            (x for x in sens if x["analysis"] == an and x["contrast"] == "cos_swap" and x["slice"] == s), None)
        want.append(r)
    xs = {x for x, _ in c["pts"]}
    check(all(float(r["estimate"]) in xs for r in want), f"{tag} 4: {len(want)} estimates plotted exactly")
    check(all(_has_seg(c["segs"], float(r["ci_low"]), float(r["ci_high"]), axis="x") for r in want if r["ci_low"]),
          f"{tag} 4: every interval plotted exactly")
    check(len(c["pts"]) == len(want), f"{tag} 4: no extra points ({len(c['pts'])} vs {len(want)})")
    layout(4, c)


# --------------------------------------------------------------------------------------------------------------
# 4b. Print variants (report/figures): same data checks, plus size and printed font size
# --------------------------------------------------------------------------------------------------------------

def pdf_layout(p: Path) -> dict:
    """Natural page size (mm, the tight bounding box plus padding) of a one-page PDF and the size (pt) of all its
    text: every `Tf` font size in the content streams times the scale of the text matrix (`Tm`) in force."""
    import math
    import zlib
    b = p.read_bytes()
    box = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", b)
    x0, y0, x1, y1 = map(float, box.groups())
    sizes, unreadable = [], 0
    num = rb"(-?[\d.]+)"
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", b, re.S):
        try:
            s = zlib.decompress(m.group(1))
        except zlib.error:
            unreadable += 1
            continue
        for bt in re.findall(rb"\bBT\b(.*?)\bET\b", s, re.S):       # one text object: font size, then matrix
            tf = [float(x) for x in re.findall(rb"/F\d+\s+" + num + rb"\s+Tf", bt)]
            tm = re.findall(rb"\s+".join([num] * 6) + rb"\s+Tm", bt)
            scale = min([math.hypot(float(a), float(b_)) for a, b_, *_ in tm] or [1.0])
            sizes += [f * scale for f in tf]
    return {"width": (x1 - x0) * 25.4 / 72, "height": (y1 - y0) * 25.4 / 72, "sizes": sizes,
            "unreadable": unreadable}


def check_print_figures(res: Path, tdir: Path):
    import apc.figures as F
    tmp = Path(tempfile.mkdtemp())
    try:
        work = _csv_copy(res, tmp)
        out = tmp / "print"
        caught = _render_spied(lambda: F.render_print(work, out), layout=True)
        produced = sorted(x.name for x in out.iterdir() if x.is_file())
        check(len(produced) == 5 and all(n.startswith("print-figure-") and n.endswith(".pdf") for n in produced),
              f"print: five print-figure-*.pdf files rendered ({len(produced)})")
        for n in produced:
            check((tdir / n).exists() and (tdir / n).read_bytes() == (out / n).read_bytes(),
                  f"{n}: identical to a fresh render from the CSV files")
        disk = sorted(x.name for x in tdir.glob("print-figure-*") if x.is_file())
        check(disk == produced, "print: no print-figure file without a generator")
    finally:
        shutil.rmtree(tmp)
    check_plotted(caught, res, print=True)
    for stem, d in caught.items():
        check("Protocol-locked re-analysis of previously explored data" in d["desc"],
              f"{stem}: PDF subject carries the label")
    w_max = F.PRINT_TEXT_WIDTH_MM
    for n in (x for x in produced if (tdir / x).exists()):
        p = tdir / n
        check_text_file(p, n)
        check_pdf(p, n)
        m = pdf_layout(p)
        read = m["unreadable"] == 0 and bool(m["sizes"])
        check(read, f"{n}: every content stream read for the font sizes")
        if not read:
            continue
        printed = min(m["width"], w_max)        # included at its natural width, or scaled down to the text block
        scale = printed / m["width"]
        lo, hi = min(m["sizes"]) * scale, max(m["sizes"]) * scale
        check(m["width"] <= w_max and m["height"] <= 190,
              f"{n}: {m['width']:.1f} x {m['height']:.1f} mm, fits the {w_max} mm text block")
        check(lo >= 8, f"{n}: printed at {printed:.1f} mm wide, text {lo:.2f}-{hi:.2f} pt (>= 8 pt)")


# --------------------------------------------------------------------------------------------------------------
# 5. LaTeX table
# --------------------------------------------------------------------------------------------------------------

def check_tex(res: Path):
    tex = (res / "tables" / f"headline-{VERSION}.tex").read_text()
    pg = {(r["contrast"], r["slice"]): r for r in read_csv(res / f"paired-gains-{VERSION}.csv")}
    lines = [ln for ln in tex.splitlines() if "&" in ln and "Contrast" not in ln]
    check(len(lines) == 6, f"LaTeX table: six rows ({len(lines)})")
    i = 0
    for c in ("cos", "pers"):
        for s in ("all", "seen", "unseen"):
            r = pg[(c, s)]
            cells = [x.strip() for x in lines[i].rstrip("\\ ").split("&")]
            reading = r["interpretation"] if s != "seen" else "(descriptive slice)"
            ok = (cells[1] == s and cells[2] == f"{float(r['estimate']):+.4f}" and
                  cells[3] == f"[{float(r['ci_low']):+.4f}, {float(r['ci_high']):+.4f}]" and cells[4] == reading)
            check(ok, f"LaTeX table: {c} {s} equals paired-gains to four decimals")
            i += 1
    check("protocol-locked re-analysis of previously explored data" in tex.lower(), "LaTeX table: carries the label")


# --------------------------------------------------------------------------------------------------------------
# 6. Private checks: recoverability of suppressed F5 counts; extract timestamps anywhere in the release or history
# --------------------------------------------------------------------------------------------------------------

def check_private(res: Path):
    import numpy as np
    from apc.config import load_config
    from apc.data import load_dataset
    out = Path(os.environ["APC_OUTPUT_DIR"])
    se = json.loads((out / "20261209T005733Z-4f19dc5-sensitivity" / "sensitivity.json").read_text())
    ext = {(e["arm"], e["scope"]): e for e in se["prediction_extremes"]}
    am = {r["arm"]: r for r in read_csv(res / f"arm-metrics-{VERSION}.csv")}
    cb = read_csv(res / f"calibration-bins-{VERSION}.csv")
    W = sum(float(r["weight_sum"]) for r in cb if r["arm"] == "S")
    refs = [a for a in ("S", "hgb_D") if am[a]["brier"]]
    for a in ("Dm", "Dc", "D"):
        e = ext[(a, "assessment")]
        if am[a]["brier"]:
            ratios = [(float(am[a]["brier"]) - float(am[r]["brier"])) * W * 0.05 / e["n_neg_above"] for r in refs]
            check(False, f"recoverability: {a} Brier gap estimates extreme negatives (ratios {ratios})")
        else:
            check(True, f"recoverability: {a} Brier withheld, gap route closed")
        top = max((r for r in cb if r["arm"] == a), key=lambda r: int(r["bin"]))
        check(top["mean_pred"] == "", f"recoverability: {a} top-bin mean withheld, bin-mass route closed")
    # extract timestamps (view time t; created and published form the article key)
    cfg = load_config(str(REPO / "configs" / "protocol_v1.yaml"))
    tab = load_dataset(cfg).table
    stamps = set()
    for k in ("t", "created", "published", "updated", "first_click", "last_click"):
        v = np.unique(np.asarray(tab[k], dtype=np.int64))
        v = v[(v > 1_000_000_000) & (v < 2_000_000_000)]
        stamps |= {str(int(x)) for x in v}
    from datetime import datetime, timezone
    iso = {datetime.fromtimestamp(int(s), timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") for s in stamps
           if int(s) % 300}
    tok = re.compile(r"(?<!\d)\d{10}(?!\d)")
    isore = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")

    def leaks(s: str) -> bool:
        return any(m.group(0) in stamps for m in tok.finditer(s)) or \
            any(m.group(0).replace(" ", "T") in iso for m in isore.finditer(s))
    files = [p for p in res.rglob("*") if p.is_file()] + list((REPO / "docs").glob("*.md")) + [REPO / "README.md"]
    check(not any(leaks(text_of(p)) for p in files), "timestamps: no extract timestamp in results/, docs or README")
    blobs = subprocess.run(["git", "-C", str(REPO), "rev-list", "--objects", "--all"], capture_output=True,
                           text=True, check=True).stdout.split("\n")
    n = bad = 0
    for line in blobs:
        if not line.strip():
            continue
        sha = line.split()[0]
        if subprocess.run(["git", "-C", str(REPO), "cat-file", "-t", sha], capture_output=True,
                          text=True).stdout.strip() != "blob":
            continue
        n += 1
        b = subprocess.run(["git", "-C", str(REPO), "cat-file", "-p", sha], capture_output=True).stdout
        bad += leaks(b.decode("utf-8", "ignore"))
    msgs = subprocess.run(["git", "-C", str(REPO), "log", "--all", "--format=%B"], capture_output=True,
                          text=True, check=True).stdout
    check(bad == 0 and not leaks(msgs), f"timestamps: none in {n} reachable blobs or in commit messages")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--skip-figures", action="store_true", help="for an environment without matplotlib")
    ap.add_argument("--print-figures", nargs="?", const=str(REPO / "report" / "figures"),
                    metavar="DIR", help="also review the print variants in DIR (default: report/figures), "
                                        "rendered by `python -m apc figures --profile print`")
    a = ap.parse_args()
    res = Path(a.results)
    check_csvs(res)
    check_files(res)
    check_specs(res)
    if not a.skip_figures:
        check_figures(res)
    check_tex(res)
    if a.print_figures:
        check_print_figures(res, Path(a.print_figures))
    if a.private:
        check_private(res)
    print(f"\n{'FAILED: ' + str(len(FAIL)) if FAIL else 'all checks passed'}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
