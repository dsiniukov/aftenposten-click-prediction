"""Public walkthrough, README figures, website data and download manifest (aggregate release only)."""
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from apc import walkthrough as w

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def release():
    return w.load_release(ROOT / "results")


def test_release_matches_manifest(release):
    checks = w.verify_release(release)
    assert len(checks) == 9 and all(c["ok"] for c in checks)


def test_threshold_matches_frozen_config(release):
    import yaml

    cfg = yaml.safe_load((ROOT / "configs" / "protocol_v1.yaml").read_text())
    found = []

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "delta_min":
                    found.append(v)
                walk(v)

    walk(cfg)
    assert found == [release.threshold]


def test_headline_reproduces_latex_table_and_expected_values(release):
    head = w.headline_table(release)
    tex = w.headline_from_latex(ROOT / "results" / "tables" / "headline-v1.0.tex")
    assert [(r["contrast"], r["slice"]) for r in head] == [
        ("cos", "all"), ("cos", "seen"), ("cos", "unseen"), ("pers", "all"), ("pers", "seen"), ("pers", "unseen")]
    for row, t in zip(head, tex):
        assert row["slice"] == t["slice"]
        assert [round(row[k], 4) for k in ("estimate", "ci_low", "ci_high")] == [t["estimate"], t["ci_low"], t["ci_high"]]
    cos_all = head[0]
    assert w.format_interval(cos_all) == "+0.0225 [+0.0114, +0.0398]"
    assert cos_all["reading"] == "gain above the research threshold"
    pooled = {r["role"]: r for r in w.period_table(release, "cos") if r["pooled"]}
    assert w.format_interval(pooled["development"]) == "-0.0027 [-0.0247, +0.0206]"
    assert w.format_interval(pooled["assessment"]) == w.format_interval(cos_all)
    assert round(head[3]["estimate"], 4) == 0.0446
    arms = {a["arm"]: a for a in w.arm_table(release)}
    assert arms["hgb_D"]["selected"] and round(arms["hgb_D"]["sauc"], 3) == 0.718
    computed = {a for a, r in arms.items() if r["population_metrics"] == "computed"}
    assert computed == {"S", "Dm", "Dc", "D", "hgb_D"}
    assert all(arms[a]["calibration_slope"] is None for a in arms if a not in computed)


def test_arm_table_labels_blank_cells_by_reason(release):
    rows = {r.split(" | ")[0].strip("| "): r for r in str(w.Table(w.arm_table(release), w.ARM_COLUMNS)).splitlines()[2:]}
    assert {a for a, r in rows.items() if r.endswith("| not computed |")} == {"A", "B", "C", "mlp_D"}
    assert not any("withheld" in r for r in rows.values())
    # A blank cell of an arm whose population metrics are computed still reads "withheld".
    blank = {**w.arm_table(release)[0], "calibration_slope": None}
    assert w.markdown_table([blank], w.ARM_COLUMNS).endswith("| withheld |")


def test_notebook_figures_are_the_readme_svgs(release):
    """The notebook shows each figure as exactly the SVG committed under docs/assets/ (light theme)."""
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for stem, fig in (("headline", w.plot_headline(release)), ("periods", w.plot_periods(release, "cos"))):
        shown = w.SvgFigure(fig)
        assert not plt.fignum_exists(fig.number)
        assert shown._repr_svg_().encode("utf-8") == (ROOT / "docs" / "assets" / f"{stem}-light.svg").read_bytes()
        assert repr(shown).startswith("<SVG figure, ")


def _csv_numbers():
    nums = set()
    for p in (ROOT / "results").glob("*-v1.0.csv"):
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                for v in row.values():
                    try:
                        nums.add(float(v))
                    except (TypeError, ValueError):
                        pass
    return nums


def test_web_payload_only_released_values(release):
    payload = w.web_payload(release)
    committed = json.loads((ROOT / "derived" / "web-data-v1.0.json").read_text())
    assert committed == json.loads(json.dumps(payload)), "derived/web-data-v1.0.json is stale"
    assert payload["label"] == "protocol-locked re-analysis of previously explored data"
    released = _csv_numbers()
    constants = {payload["threshold"], 2000, 20181102}

    def walk(node, path=""):
        if isinstance(node, dict):
            for k, v in node.items():
                if k in ("files", "manifest_sha256"):
                    continue
                walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            assert not math.isnan(node), path
            assert node in released or node in constants, f"{path} = {node} is not a released CSV value"

    walk(payload)
    # withheld cells stay null: the LR topic arms' top-decile mean prediction and every outermost bin edge
    bins = [b for b in payload["calibration_bins"] if b["arm"] in ("Dm", "Dc", "D") and b["bin"] == 9]
    assert bins and all(b["mean_pred"] is None and b["p_high"] is None for b in bins)
    text = json.dumps(payload)
    assert "brier" not in text and "n_above_0_99" not in text


def test_download_manifest_is_reproducible():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_download_manifest.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    m = json.loads((ROOT / "release" / "download-manifest-v1.0.4.json").read_text())
    v10 = json.loads((ROOT / "results" / "data-manifest-v1.0.json").read_text())
    by_name = {f["file_name"]: f for f in m["files"]}
    for e in v10["files"]:
        assert by_name[e["file_name"]]["sha256"] == e["sha256"] and by_name[e["file_name"]]["bytes"] == e["bytes"]
    for f in m["files"]:
        assert f["url"] == "https://www.siniukov.com/aftenposten-click-prediction/" + f["file_name"]
        assert f["object_key"] == "aftenposten-click-prediction/" + f["file_name"]
        assert "v1.0" in f["file_name"] and f["release_status"].startswith("candidate")
        assert f["access_tier"] == 0 and f["license"] == "CC-BY-4.0"
    assert m["license"]["uri"] == "https://creativecommons.org/licenses/by/4.0/" and m["license"]["version"] == "4.0"
    assert m["availability"].startswith("not online")
    text = json.dumps(m)
    assert "cloudfront.net" not in text and "amazonaws.com" not in text
    report = by_name["aftenposten-click-prediction-report-v1.0.pdf"]
    assert report["sha256"] == hashlib.sha256((ROOT / "release" / report["file_name"]).read_bytes()).hexdigest()


def test_readme_figures_are_reproducible(release, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    written = w.readme_figures(release, tmp_path)
    for p in written:
        assert p.read_bytes() == (ROOT / "docs" / "assets" / p.name).read_bytes(), f"docs/assets/{p.name} is stale"


def test_notebook_code_cells_run(tmp_path, monkeypatch):
    """Run the notebook's code cells in order in one namespace (no Jupyter kernel needed)."""
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    nb = json.loads((ROOT / "notebooks" / "walkthrough.ipynb").read_text())
    assert nb["nbformat"] == 4
    monkeypatch.chdir(ROOT)
    ns: dict = {}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), "<walkthrough cell>", "exec"), ns)
    assert "headline" in ns and len(ns["headline"]) == 6


def test_release_figures_and_specs_are_reproducible(tmp_path):
    """`python -m apc figures` regenerates results/figures/* and the Vega-Lite specs byte for byte."""
    pytest.importorskip("matplotlib")
    import shutil

    import matplotlib

    matplotlib.use("Agg")
    from apc.figures import render_all

    res = tmp_path / "results"
    shutil.copytree(ROOT / "results", res, ignore=shutil.ignore_patterns("figures", "*.vl.json"))
    (res / "figures").mkdir()
    shutil.copy(ROOT / "results" / "figures" / "captions.md", res / "figures" / "captions.md")
    render_all(res)
    committed = sorted((ROOT / "results").glob("figures/*")) + sorted((ROOT / "results").glob("*.vl.json"))
    assert len(committed) == 15
    for p in committed:
        new = res / p.relative_to(ROOT / "results")
        assert new.read_bytes() == p.read_bytes(), f"{p.relative_to(ROOT)} differs when regenerated"
