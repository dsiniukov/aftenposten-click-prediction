"""Check an executed copy of notebooks/walkthrough.ipynb against the reviewed aggregate release.

Usage (from the repository root, after executing the notebook through Jupyter):

    jupyter nbconvert --to notebook --execute --output-dir <dir> notebooks/walkthrough.ipynb
    python scripts/check_notebook_run.py <dir>/walkthrough.ipynb

Standard library only, and independent of `apc`: the expected values are read directly from
results/paired-gains-v1.0.csv, results/tables/headline-v1.0.tex, results/data-manifest-v1.0.json and the
committed README figures in docs/assets/. Exits 1 if any check fails.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # leave the checkout untouched
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_public_release import LOCAL_PATH  # noqa: E402  (one definition of a local path)

ROOT = Path.cwd()
CONTRAST = {"Dc − Dm": "cos", "D − C": "pers"}
SLICES = ("all", "seen", "unseen")
FIGURES = ("docs/assets/headline-light.svg", "docs/assets/periods-light.svg")
NOT_COMPUTED_ARMS = {"A", "B", "C", "mlp_D"}
REGISTERED = ("+0.0225", "+0.0114", "+0.0398")  # Δcos, all articles: estimate, 2.5 %, 97.5 %

failures: list[str] = []


def check(ok: bool, message: str) -> None:
    print(("PASS  " if ok else "FAIL  ") + message)
    if not ok:
        failures.append(message)


def text(value) -> str:
    return "".join(value) if isinstance(value, list) else value


def markdown_rows(table: str) -> list[list[str]]:
    lines = [ln for ln in table.strip().splitlines() if ln.startswith("|")]
    return [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]


def main(executed: Path) -> int:
    nb = json.loads(executed.read_text(encoding="utf-8"))
    committed = json.loads((ROOT / "notebooks" / "walkthrough.ipynb").read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    check(nb.get("nbformat") == 4, "executed notebook is nbformat 4")
    check([text(c["source"]) for c in nb["cells"]] == [text(c["source"]) for c in committed["cells"]],
          "executed cells are the committed notebook's cells, unchanged")
    check([c.get("execution_count") for c in code] == list(range(1, len(code) + 1)),
          f"all {len(code)} code cells ran once, in order, in one fresh kernel")
    outputs = [o for c in code for o in c.get("outputs", [])]
    check(not [o for o in outputs if o["output_type"] == "error"], "no cell raised an error")
    stderr = [text(o["text"]) for o in outputs if o["output_type"] == "stream" and o.get("name") == "stderr"]
    check(not stderr, "nothing was written to stderr" + (f" (got: {stderr[0][:120]!r})" if stderr else ""))
    stdout = "".join(text(o["text"]) for o in outputs if o["output_type"] == "stream" and o.get("name") == "stdout")
    blob = json.dumps(outputs, ensure_ascii=False)
    check(not LOCAL_PATH.search(blob), "outputs contain no machine-specific absolute paths")

    # The release files are the reviewed ones (size and SHA-256 from the data manifest).
    manifest = json.loads((ROOT / "results" / "data-manifest-v1.0.json").read_text(encoding="utf-8"))
    bad = [e["file_name"] for e in manifest["files"]
           if hashlib.sha256((ROOT / "results" / e["file_name"]).read_bytes()).hexdigest() != e["sha256"]
           or (ROOT / "results" / e["file_name"]).stat().st_size != e["bytes"]]
    check(not bad, f"{len(manifest['files'])} release files match the data manifest" + (f" (mismatch: {bad})" if bad else ""))
    check(f"{len(manifest['files'])} files match the data manifest" in stdout, "the notebook verified the same files")
    check("headline table reproduced from the CSV files" in stdout, "the notebook's LaTeX cross-check passed")

    # Headline table: every printed number equals the CSV value at four decimals and the LaTeX table.
    markdown = [text(o["data"]["text/markdown"]) for o in outputs if "text/markdown" in o.get("data", {})]
    head = [t for t in markdown if t.startswith("| Contrast | Articles | Estimate | 2.5 % | 97.5 % |")]
    check(len(head) == 1, "the headline table is shown once")
    with open(ROOT / "results" / "paired-gains-v1.0.csv", newline="", encoding="utf-8") as f:
        index = {(r["contrast"], r["slice"]): r for r in csv.DictReader(f) if r["family"] == "lr"}
    latex = re.findall(r"&\s*(all|seen|unseen)\s*&\s*([+-]?\d\.\d{4})\s*&\s*\[([+-]?\d\.\d{4}),\s*([+-]?\d\.\d{4})\]",
                       (ROOT / "results" / "tables" / "headline-v1.0.tex").read_text(encoding="utf-8"))
    rows = markdown_rows(head[0]) if head else []
    expected = []
    for contrast in ("cos", "pers"):
        for s in SLICES:
            r = index[(contrast, s)]
            vals = [float(r[k]) for k in ("estimate", "ci_low", "ci_high")]
            assert all(abs(v) < 0.2 for v in vals)
            expected.append([contrast, s, *(f"{v:+.4f}" for v in vals)])
    shown = [[CONTRAST.get(r[0], r[0]), r[1], r[2], r[3], r[4]] for r in rows]
    check(shown == expected, "headline table: 6 rows × estimate and 95 % interval equal results/paired-gains-v1.0.csv")
    check([[s, *(f"{float(x):+.4f}" for x in v)] for s, *v in latex] == [e[1:] for e in expected],
          "headline table equals results/tables/headline-v1.0.tex")
    check(bool(shown) and tuple(shown[0][2:]) == REGISTERED and shown[0][:2] == ["cos", "all"],
          "registered result: Δcos (all articles) +0.0225 [0.0114, 0.0398]")

    # Arm table: blanks are labelled by their reason.
    arms = [t for t in markdown if t.startswith("| Feature set |")]
    check(len(arms) == 1, "the arm table is shown once")
    arm_rows = {r[0]: r for r in markdown_rows(arms[0])} if arms else {}
    check({a for a, r in arm_rows.items() if r[-1] == "not computed"} == NOT_COMPUTED_ARMS
          and not any("withheld" in c for r in arm_rows.values() for c in r),
          "arm table: A, B, C and mlp_D read 'not computed'; nothing reads 'withheld'")
    check(arm_rows.get("hgb_D", [None, None, None])[2] == "0.718", "selected pipeline hgb_D: sAUC 0.718")

    # Figures: exactly the reviewed README figures, byte for byte, and no other image output.
    svgs = [text(o["data"]["image/svg+xml"]) for o in outputs if "image/svg+xml" in o.get("data", {})]
    pngs = [o for o in outputs if "image/png" in o.get("data", {})]
    check(len(svgs) == len(FIGURES) and not pngs, f"{len(FIGURES)} figures shown, as SVG only (got {len(svgs)} SVG, {len(pngs)} PNG)")
    for svg, ref in zip(svgs, FIGURES):
        same = svg.encode("utf-8") == (ROOT / ref).read_bytes()
        check(same, f"figure equals {ref} byte for byte (SHA-256 {hashlib.sha256(svg.encode('utf-8')).hexdigest()[:12]})")

    print(f"\n{'all checks passed' if not failures else f'{len(failures)} check(s) failed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
