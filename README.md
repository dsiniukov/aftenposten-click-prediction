# Does reader–article topical alignment add click signal?

*Protocol-locked re-analysis of previously explored data.*

**Question.** When a logged-in reader is shown an Aftenposten front-page teaser, does comparing the article with the
reader's recent and older interests improve five-minute click prediction beyond editorial context, recent popularity,
article content and reader activity?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/headline-dark.svg">
  <img alt="Paired gains in window-stratified AUC with 95 % intervals. Adding the two reader–article cosine features
  gives +0.0225 [+0.0114, +0.0398] for all articles and +0.0392 [+0.0149, +0.0802] for articles unseen in fitting;
  adding all reader features gives +0.0446 [+0.0264, +0.0722]. Every interval lies above the shaded ±0.005 research
  threshold." src="docs/assets/headline-light.svg" width="100%">
</picture>

**Short answer: yes, on the one evening and night that could be tested, by a small but clear margin.**

| Contrast (L2 logistic regression, same impressions) | Articles | Gain in window-stratified AUC | 95 % interval |
|---|---|---:|---|
| **Δcos**: add the two cosine features (primary) | all | **+0.0225** | [+0.0114, +0.0398] |
| | unseen in fitting | +0.0392 | [+0.0149, +0.0802] |
| **Δpers**: add all reader features (key secondary) | all | +0.0446 | [+0.0264, +0.0722] |
| | unseen in fitting | +0.0669 | [+0.0511, +0.1229] |

The protocol fixed a research threshold of ±0.005 AUC and the reading rules before any new model was fitted; all four
intervals lie above it. Intervals are 95 % paired article-cluster bootstrap intervals (B = 2,000). The gains are
positive in each of the six assessment windows (18:00–06:00 UTC) but **not** on the three earlier development folds
used for model selection (pooled Δcos −0.0027 [−0.0247, +0.0206]); the study cannot resolve why.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/periods-dark.svg">
  <img alt="Δcos per development fold (V1 +0.0126, V2 −0.0059, V3 −0.0121; pooled −0.0027 [−0.0247, +0.0206]) and per
  assessment window (all six positive; pooled +0.0225 [+0.0114, +0.0398]), with 95 % intervals and the shaded ±0.005
  research threshold." src="docs/assets/periods-light.svg" width="100%">
</picture>

A paired gain compares two feature sets on the same impressions. It is not the model's absolute accuracy: the
logistic models reach a window-stratified AUC of 0.653 without and 0.675 with the cosines, and the selected
predictive pipeline (gradient boosting on all features) reaches 0.718 [0.691, 0.747]. The logistic models with topic
inputs rank well but are badly calibrated (calibration slope 0.07–0.11), so their outputs are not click
probabilities.

The [public research report](release/aftenposten-click-prediction-report-v1.0.pdf) (PDF, built from `report/`)
gives the question, data, methods, results and limitations in about ten pages.

## What this study is, and is not

* **One evening and night of one newspaper.** The only surviving labelled extract covers 30 hours (1–2 November
  2018) of Aftenposten front-page teaser impressions by logged-in readers, collected for a 2018–2019 KTH degree
  project hosted by Schibsted. The registered result comes from the 12 hours of 18:00–06:00 UTC.
* **Previously explored data.** The extract had been explored descriptively before the 2026 protocol was written.
  The analysis plan, features, model families, splits, metrics and reading rules were frozen (tag `protocol-v1`)
  before any new model was fitted; the data were not new.
* **Sampled negatives and an eligibility filter.** Unclicked impressions were retained at random (5 %); views
  followed by a late click (after five minutes, before the batch closed) were excluded by the collector. AUC is
  unaffected by the random draw, but base rates and probabilities refer to this sampled, eligible population.
* **Reconstructed reader profiles (U13).** Profiles are rebuilt from article topic vectors in a later article cache,
  not from what the 2018 system stored.
* **Calibration finding F5.** Logistic models with topic inputs give extreme predictions on two articles unseen in
  fitting. The registered estimates include them; excluding them is a post-hoc analysis (`docs/deviations.md`).
* **No production claim.** The study measures predictive value under one protocol; it says nothing about
  click-through uplift in a deployed recommender, and nothing causal.

## Quick start (aggregate release, about one minute)

Requires Python 3.13. The aggregate release in `results/` is enough to regenerate the headline table and every figure.

```bash
git clone https://github.com/dsiniukov/aftenposten-click-prediction.git
cd aftenposten-click-prediction
python3.13 -m venv .venv && . .venv/bin/activate
pip install --require-hashes --no-deps -r requirements-figures.lock
python scripts/review_results.py                      # checksums, disclosure rules and internal consistency
PYTHONPATH=src python -m apc figures                  # rewrites results/figures/* and the Vega-Lite specs
git status --short                                    # empty: the regenerated files are byte-identical
```

The walkthrough notebook [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) rebuilds the headline table,
checks it against `results/tables/headline-v1.0.tex` and redraws the README figures from the same files. To execute
it through Jupyter, add the hash-locked notebook dependencies, run it with a fresh kernel and check the executed copy
against the release (headline table vs the CSV and LaTeX files, figures byte for byte vs `docs/assets/`):

```bash
pip install --require-hashes --no-deps --only-binary=:all: -r requirements-notebook.lock
jupyter nbconvert --to notebook --execute --output-dir /tmp/apc-notebook notebooks/walkthrough.ipynb
python scripts/check_notebook_run.py /tmp/apc-notebook/walkthrough.ipynb
```

### Synthetic end-to-end run (Docker)

The full pipeline (selection on development folds, assessment refits, evaluation with the paired bootstrap) runs on
a deterministic synthetic dataset with a planted effect. **Synthetic scores are not results.**

```bash
docker build -f docker/Dockerfile -t apc:protocol-v1 .   # build context is requirements.lock only
mkdir -p runs
scripts/docker-run.sh smoke                              # --network none; code mounted read-only; outputs in runs/
```

`smoke` writes a run directory with a manifest (commit, clean-tree flag, image id, lock hash, data checksums) and
`smoke-summary.json`, then runs the test suite inside the container (about 35 minutes on 8 CPUs). Its output
digests are deterministic across clean runs. The image pins the base image by digest and installs every wheel from
`requirements.lock` with `--require-hashes` (linux/arm64; on x86-64 hosts Docker needs arm64 emulation). The synthetic
inputs are written in the same documented layout as the real ones ([`docs/input-schema.md`](docs/input-schema.md)); no
private file or module is needed.

### Report

```bash
make -C report                          # compile report/build/*.pdf from the committed sources (TeX only)
make -C report check PYTHON=python3     # regenerate numbers and figures from results/, compare them with the
                                        # committed ones, and compare the PDF with release/…-report-v1.0.pdf
```

The numbers in the report come from `report/generated/numbers.tex` (`report/make_numbers.py`) and its figures from
`report/figures/` (`python -m apc figures --profile print`), both generated from the release CSV files. The PDF is
byte-reproducible with TeX Live 2026 (no dates, fixed document ID).

### Tests without Docker

```bash
pip install --require-hashes --no-deps --only-binary=:all: \
  --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock    # linux/arm64 lock
pip install --require-hashes --no-deps -r requirements-figures.lock
python -m pytest -q                       # real-data tests are skipped unless APC_DATA_DIR is set
python scripts/check_public_release.py   # disclosure and hygiene checks over every published file
python scripts/build_download_manifest.py --check
```

What was run for this release candidate, where and with which result is listed in
[`docs/reproducibility.md`](docs/reproducibility.md). Hosted CI (`.github/workflows/ci.yml`) runs the tests, the release
checks, the Docker synthetic workflow and the notebook on every push.

## Data availability

| Tier | What | Where | Status |
|---|---|---|---|
| Aggregates v1.0 | Nine disclosure-reviewed CSV tables (metrics, paired gains, windows, calibration bins, sensitivity analyses, split timeline), their data manifest with SHA-256, figures and Vega-Lite specs | `results/` in this repository; ZIP bundle, report PDF and download manifest in `release/` | In the repository, CC BY 4.0. The download addresses in `release/download-manifest-v1.0.4.json` are planned and **not live yet** |
| Synthetic data | Generated on the fly by `apc.synthetic` (seed 7) | Code in this repository | Available |
| Row-level analysis inputs | The labelled extract, article snapshot and topic model | Not in this repository | Private; not part of this release ([`docs/data-availability.md`](docs/data-availability.md)) |

Every published cell meets the disclosure rule of the protocol (at least 10 clicked and 10 unclicked impressions and
3 articles); cells that fail it are blank, never estimated. See [`docs/disclosure-review.md`](docs/disclosure-review.md).
[`docs/reproducibility.md`](docs/reproducibility.md) lists, for each workflow, the inputs, command, outputs, checks
and what a third party can rerun.

## Repository structure

```
results/            aggregate release v1.0: CSV tables, data manifest, figures (SVG/PDF), Vega-Lite specs, LaTeX table
src/apc/            the analysis package (python -m apc <command>); walkthrough.py drives the notebook and web data
configs/            frozen protocol, arm and split configuration (protocol-v1)
docs/               methods (public derivative of the frozen protocol), input schema, deviations, verification
                    record, disclosure review, interpretation, data availability, provenance, rights
report/             sources of the public research report (LaTeX; numbers and figures generated from results/)
notebooks/          executable walkthrough over the aggregate release
derived/            website data generated from results/ (released values only)
release/            versioned download bundle, report PDF and download manifest (derivative of results/data-manifest-v1.0.json)
LICENSES/           licence texts of third-party material embedded in figures
scripts/            release review, public-file checks, download manifest builder, Docker runner
tests/              unit, synthetic end-to-end and release tests
docker/             CPU image definition (hash-locked dependencies, no code or data inside)
```

## Provenance

This repository was assembled on 2026-12-09 from reviewed files, with a new, independent history. The analysis code
and protocol were developed first in the author's private research repository. There the protocol was frozen at
commit `4f19dc5` (tag `protocol-v1`) before any model of this study was fitted, and the canonical runs used that
commit. [`docs/methods-v1.md`](docs/methods-v1.md) is an abridged public derivative of the frozen text: it is not
byte-identical, and every run here checks its own SHA-256. The configuration hash recorded by the canonical runs equals
that of `configs/` here. The private commit ids do not resolve in this repository. See
[`docs/provenance.md`](docs/provenance.md).

## How to cite

Use the metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button). Please cite the
data release version (`v1.0`) and, for the method, the report or `docs/methods-v1.md` (public derivative of
`protocol-v1`). An attribution example for the CC BY 4.0 material is in [`docs/rights.md`](docs/rights.md).

## License and rights

This repository uses two licences, one for code and one for everything else written for the study:

* **Code: MIT** ([`LICENSE`](LICENSE)). The analysis code written in 2026: `src/`, `scripts/`, `tests/`, `docker/`,
  `.github/`, `configs/`, the report build scripts (`report/Makefile`, `report/make_numbers.py`), the code cells of
  the notebook, and the build and configuration files.
* **Aggregate results, figures, documentation and report: CC BY 4.0**
  (<https://creativecommons.org/licenses/by/4.0/>). The CSV tables and data manifest in `results/`, the figures, the
  download package and its manifest in `release/`, `derived/`, this README, `docs/`, the report (sources and PDF)
  and the notebook's text and outputs. See [`docs/rights.md`](docs/rights.md) for the files covered and how to
  attribute.
* **Third-party material**: fonts embedded in figures and the report keep their own licences
  ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
* **Not included**: the row-level extract, the article snapshot, the topic model, the 2018–2019 code, data and model
  files, and publisher material. KTH, Schibsted and Aftenposten are named factually, to describe the data source and
  the project's origin. This implies no endorsement by them, no approval of a degree and no publication of the
  original research.

## GitHub About

*Description*: Protocol-locked re-analysis of an Aftenposten click extract: does reader–article topical alignment add
click signal beyond context, popularity and activity? Aggregate data, code, synthetic pipeline.

*Topics*: `recommender-systems`, `click-prediction`, `news-recommendation`, `reproducible-research`,
`preregistration`, `topic-modeling`, `personalization`, `evaluation`, `bootstrap`, `python`
