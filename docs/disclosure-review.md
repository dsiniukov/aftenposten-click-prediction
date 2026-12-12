# Disclosure review of the aggregate release v1.0 (local, 2026-12-09)

*Protocol-locked re-analysis of previously explored data.* This is the local disclosure and reproduction review that
the owner requested on 2026-12-09, before a local commit of `results/`. Nothing has been published, uploaded or
pushed. The data manifest keeps the publication review *pending*; publication, uploads, pushes and any history
rewrite each need a separate owner decision.

*Update 2026-12-11:* the author approved the public GitHub release, and this repository was published on that date.
The data manifest's `status` ("local; not published") and per-file `review` (*pending*) fields were left as frozen in
data release v1.0, because changing them would change the released files and checksums. The planned download
addresses are not live yet; uploads remain a separate decision.

## Scope

All 26 files of `results/` were reviewed together. They are the nine CSV files, the data manifest, the four Vega-Lite
specifications, the PDF and SVG of Figures 1, 2, 3a, 3b and 4, the captions and the LaTeX headline table. The hashes
of the reviewed versions are listed at the end. The review also covered the documents and every blob, commit message
and tag reachable in the Git history of the private research repository. This repository has a separate history
(see "This repository" below).

## Method

* `scripts/review_results.py` runs the checks that need no private input; 253 checks pass. It checks:
  * every published cell has at least 10 positives, 10 negatives and 3 articles, and suppressed rows are blank;
  * the withheld values below are blank, and there are no identifier columns;
  * every file is free of data-period timestamps off the 5-minute design grid, 2018–2019 epoch values, local paths,
    e-mail addresses and credential-like strings, and the PDFs embed their fonts and carry no creation dates;
  * the chart specifications read only the results CSV files, inline only the threshold band, encode only fields
    that exist, and show no withheld field in a tooltip.
* The same script re-renders every figure from the nine CSV files into a temporary directory and compares:
  * the PDF, SVG, captions and Vega-Lite files, which are byte-identical to the reviewed ones;
  * every plotted point and interval, which equals its CSV value exactly, with no point that has no CSV source;
  * the numbers printed in legends, lane labels and the Figure 3a pooled labels, which equal the CSV values;
  * each caption, which equals the SVG description.

  The LaTeX table equals `paired-gains` to four decimals, with the same readings.
* `scripts/review_results.py --private` reads the private run outputs and the extract. It prints only booleans and
  ratios. It tests whether released values let a reader estimate a P1-suppressed F5 count. It also scans `results/`,
  the docs and every reachable blob and commit message for any view, creation, publication, update or click
  timestamp of the extract; the article key is built from the creation and publication times. All private checks
  pass except the history scan, which finds the item recorded below.
* Figures 3a and 3b were inspected visually after the revision. The Vega-Lite specifications were checked
  structurally and were not rendered in a browser.

## Findings on the release and what was done

| Route to a suppressed F5 quantity | Test (ratio of estimate to the true withheld value) | Action |
|---|---|---|
| Brier gap between `Dm`, `Dc` or `D` and `S` or HGB `D`, times the published total weight and the 5 % retention | estimates the extreme negatives to 0.97–1.08 (within 8 %); with the sample positive share it also gives the extreme rows to about a tenth | Brier withheld for the arms whose extremes cell is suppressed (`metrics_disclosure` says so) |
| Top calibration decile of `Dm`, `Dc`, `D`: mean prediction times bin weight | estimates the extreme rows to 0.60–1.20 if the rest of the bin is assumed to average 0.15–0.25 (0.77–1.12 at 0.18–0.20) | Mean prediction withheld in every bin of those arms that reaches 0.83 on the population scale; Figure 3b plots these bins as an open marker at the bin's lowest prediction with an arrow |
| Outermost bin edges (lowest and highest prediction) | each is a single prediction; the LR maxima belong to the two articles | Withheld for every arm |
| Log loss | depends on how extreme the withheld predictions are (unknown); gives only an upper bound, more than four times the true value | Kept |
| Calibration intercept and slope | maximum-likelihood fit; inverting it needs row-level logits | Kept |
| F5 exclusion rows in `sensitivity` | point estimates of AUC differences, no counts or intervals | Kept |
| MLP `D` extremes in `prediction-extremes` | publishable cells (6–13 articles); MLP `D`'s extremes are not confined to the two articles, so they do not bound the LR count | Kept; F5 text corrected (below) |
| Calibration-bin counts | the top bins hold 26–28 articles; counts are of the whole bin | Kept |
| Chart tooltips and embedded values | the specifications read the CSV files; the SVG and PDF hold only plotted coordinates, which equal published CSV values | No change needed |
| Interpretation draft | its rounded value of the LR top-decile mean, combined with the published bin weight, gave a rough estimate | Replaced by the published lower edge (every prediction above 0.11–0.14) |

Two statements in deviation F5 were also corrected. MLP `D`'s extreme rows are spread over 5–12 articles per seed,
not confined to the two LR articles. The development-fold share had counted logits beyond ±5 in both directions;
it is now a bound for logits above +5, fewer than 0.1 % of rows from one article. The registered estimates and every
published contrast are unchanged.

**Result.** After these changes all release checks pass, and no reviewed file is left untracked. The withheld values
are blank cells in the CSV files, never placeholders that could be filled from another export.

## Correction after the review (2026-12-09, found while writing up the results)

The `winner` row of `arm-metrics-v1.0.csv` carried `family = lr`, although it is the HGB `D` pipeline (its values
equal the `hgb_D` row). `apc.report` gave every arm that did not start with `hgb` or `mlp` the family `lr`, and the
alias `winner` fell through. The family is now taken from the arm the alias resolves to (`arm_family`, with a test).
`report-tables` was re-run on the same three canonical runs. Only that cell changed, and with it the file's hash and
size in the data manifest; every other release file is byte-identical, and every estimate, interval and withheld cell
is unchanged. The figures re-render byte-identical. `scripts/review_results.py` passes all 253 public checks. With
`--private`, every check passes except the scan of the private repository's history, which finds the same item as
before (an early protocol draft with exact data times; it is not part of this repository). The table of reviewed files
below lists the new hashes of the two changed files. Deviation F5 was also corrected: it had
attributed the negative `C − B` to the two articles, which the F5 exclusion rows rule out.

## This repository

This repository has its own history, which starts with the public release candidate
([`provenance.md`](provenance.md)). The private repository's history held a few items that must not be published: an
early protocol draft with exact data times, superseded F5 texts with suppressed shares, and an organisation e-mail
address. None of these is reachable here.

Every file of this repository and every blob, commit message and tag reachable in its history are checked with the
same rules before each local commit:

* `scripts/check_public_release.py` checks the P1 cells and withheld values, data-period timestamps, local paths,
  e-mail addresses other than the public contact, internal identifiers, credential formats and assignments, and
  forbidden file types (data, model, pickle and key files);
* a credential scan with redacted output runs over the staged blobs and the reachable history;
* the text of every PDF (figures and report) is extracted and passes the same text checks.

Results for the first commit (`0412774`, 2026-12-09):

* `scripts/check_public_release.py`: all checks passed.
* Credential scan of the 117 reachable blobs, the commit message and the author and committer fields, with redacted
  output: no credential. Long tokens were run IDs (474), paths or URLs (79), the public contact and the trailer's
  noreply address (6) and identifiers (2); the 9 remaining tokens were reviewed by shape and line and are a font
  licence path, run IDs with stage suffixes and two variable assignments. The 12 binary files are covered by the
  release checker and the PDF text scan.
* PDF text (the report, the five figure PDFs and the five print figures, with metadata): no e-mail address, credential
  format, internal identifier or data-period timestamp. None of "thesis", "checkpoint", "Snowflake", "SELECT " or
  "invalid" occurs.

The same scans were repeated on the staged files and the extended history before the second commit.

### Considered, no action proposed

* The public methods document names no internal system, host or credential. It keeps the extract's calendar at the
  resolution of the design (whole hours and block boundaries), not the exact first and last view times.
* The methods document notes that block 14 includes the rows at its closing instant, with their count. That instant
  is a design boundary, and no article, label or reader information is attached.
* Deviation F1 tabulates maxima of standardized topic inputs per fold and window. These are single-row values of
  model inputs, with no count, key or label. They are kept because they document the F1 decision; withholding them
  would need an edit to that finding.
* Run IDs carry the run start time (2026), not data times. The `Co-Authored-By` trailer uses a noreply address.

## Reviewed files

| File | Bytes | SHA-256 (first 16) |
|---|---:|---|
| `results/arm-metrics-v1.0.csv` | 6227 | `7ea183cb4d845387` |
| `results/calibration-bins-v1.0.csv` | 12024 | `7d2a42d0eb00400f` |
| `results/data-manifest-v1.0.json` | 31486 | `e94bf78ba1355df7` |
| `results/figure-2-paired-gains-v1.0.vl.json` | 3553 | `35a4c2fa305973cd` |
| `results/figure-3a-window-stability-v1.0.vl.json` | 15758 | `aabdb8954bc87c85` |
| `results/figure-3b-discrimination-calibration-v1.0.vl.json` | 2744 | `4281870d1d8fc373` |
| `results/figure-4-sensitivity-v1.0.vl.json` | 3090 | `b17dfdf02ef614e9` |
| `results/figures/captions.md` | 3685 | `68f3c585f52fafc6` |
| `results/figures/figure-1-split-timeline.pdf` | 27095 | `9ded47353fd4e3a6` |
| `results/figures/figure-1-split-timeline.svg` | 40063 | `5f61b2458df85fa6` |
| `results/figures/figure-2-paired-gains.pdf` | 39497 | `b325e427d86fcdfa` |
| `results/figures/figure-2-paired-gains.svg` | 39917 | `28120312f8d6e53a` |
| `results/figures/figure-3a-window-stability.pdf` | 46782 | `352a7a52ba5fa4a7` |
| `results/figures/figure-3a-window-stability.svg` | 50106 | `43620a825e0d7874` |
| `results/figures/figure-3b-reliability.pdf` | 35123 | `dee3f6a94970f60e` |
| `results/figures/figure-3b-reliability.svg` | 69021 | `825ed53b67a90246` |
| `results/figures/figure-4-sensitivity.pdf` | 42637 | `ae240790dfc9502d` |
| `results/figures/figure-4-sensitivity.svg` | 52843 | `eaf790e10e559148` |
| `results/paired-gains-v1.0.csv` | 68869 | `2590afe3971c1f67` |
| `results/prediction-extremes-v1.0.csv` | 1802 | `722ef6ef587a3d05` |
| `results/sensitivity-fits-v1.0.csv` | 764 | `f510c626f30e3942` |
| `results/sensitivity-v1.0.csv` | 43591 | `ce43df4276d5b399` |
| `results/split-origins-v1.0.csv` | 865 | `0478b985f990da65` |
| `results/split-timeline-v1.0.csv` | 1899 | `47b03e75543cf1af` |
| `results/tables/headline-v1.0.tex` | 765 | `07260240e50ce0e4` |
| `results/window-deltas-v1.0.csv` | 5418 | `3f2d30b63c94a353` |
