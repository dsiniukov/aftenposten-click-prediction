# Reproducibility matrix

*Protocol-locked re-analysis of previously explored data.* For each workflow, this matrix gives the inputs (with
source and version), the command, the outputs, the checks that decide success, and who can run it. "Verified" lists
what was actually run for this release candidate and where. No third party has run anything here yet.

## Summary: three classes

| Class | Inputs needed | Who can run it | Reproduces | Verified |
|---|---|---|---|---|
| (a) **Regenerated from the aggregate tables** | `results/` (in this repository) | Anyone | Every number in the README and the report, the headline table, all figures, Vega-Lite specs, the website data and the download bundle, byte for byte. Nothing is recomputed from impression data | See (a) |
| (b) **Exercised synthetically** | Code and lock files only; synthetic inputs are generated during the run | Anyone (Docker for the pinned environment) | The full pipeline (input checks, audit, selection, assessment, evaluation, paired bootstrap, sensitivity code paths) on synthetic data with a planted effect. **Synthetic scores are not results** | See (b) |
| (c) **Rerun from approved real inputs** | The labelled extract and the article snapshot, converted to the input layout [`apc-input/1`](input-schema.md) | Only holders of the private inputs | The registered estimates and sensitivity analyses (`results/*.csv`) | Canonical runs of 2026-12-08/09 (`docs/verification-record.md`); input conversion re-checked on 2026-12-09; no model refitted for this release |

No row-level data is part of this repository or its release (see [`data-availability.md`](data-availability.md)).

## (a) Aggregate tables → headline table, figures, website data, download bundle

| Item | Value |
|---|---|
| Inputs | `results/*-v1.0.csv` (nine tables) and `results/data-manifest-v1.0.json` (SHA-256 and size of each); data release v1.0; produced by `python -m apc report-tables` from the canonical runs |
| Environment | Python 3.13; `requirements-figures.lock` (Matplotlib 3.11.2, NumPy 2.5.5, PyYAML 6.0.4; universal lock with hashes); for the notebook also `requirements-notebook.lock` (nbconvert 7.17.2, nbclient 0.11.0, ipykernel 7.4.0 and their dependencies; universal lock with hashes); for the report a TeX distribution with `latexmk` and `pdflatex` |
| Commands | `python scripts/review_results.py` · `PYTHONPATH=src python -m apc figures` · `python scripts/build_download_manifest.py --check` · `jupyter nbconvert --to notebook --execute --output-dir <dir> notebooks/walkthrough.ipynb`, then `python scripts/check_notebook_run.py <dir>/walkthrough.ipynb` · `python -m pytest tests/test_walkthrough.py` · `make -C report check` (public research report: regenerates its numbers and figures and compares them, then compares the PDF) |
| Outputs | `results/figures/*.svg|pdf`, `results/*.vl.json`, `docs/assets/*.svg`, `derived/web-data-v1.0.json`, `release/*`, `report/generated/numbers.tex`, `report/figures/*.pdf`, `report/build/*.pdf` |
| Checks | CSV hashes equal the manifest; disclosure rule P1 on every cell; withheld cells blank; regenerated files byte-identical (`git status` empty); headline table equals `results/tables/headline-v1.0.tex`; website data contains only values that occur in the CSV files; every number in the report is generated from the CSV files (`report/generated/`) |
| Availability | Public once the repository is published (all inputs are in it) |
| Verified | See "Verification of this candidate" below |

## (b) Synthetic end-to-end run

| Item | Value |
|---|---|
| Inputs | None outside the repository. `apc.synthetic` generates a 30-hour event stream on the extract's calendar (seed 7), collects it with the reference collector (`apc.collector`, written from the protocol's description of the original collection) and writes it in the public input layout [`apc-input/1`](input-schema.md). It plants a reader–article similarity effect |
| Environment | `docker/Dockerfile`: `python:3.13-slim` pinned by digest, `requirements.lock` installed with `--require-hashes` (linux/arm64), build context = the lock file only; run with `--network none`, code mounted read-only, no data mount. Without Docker: the same lock in a virtual environment |
| Command | `docker build -f docker/Dockerfile -t apc:protocol-v1 .`, then `scripts/docker-run.sh smoke` |
| Outputs | `runs/<run id>/` with `manifest.json` (commit, clean tree, protocol identity, config hash, image id, lock hash, input identity, thread settings), selection, assessment and evaluation outputs, `smoke-summary.json` |
| Checks | Every stage completes; the planted effect is recovered with the expected sign; the test suite inside the container passes (`pytest_returncode` 0); the manifest records a clean tree and `protocol_source` |
| Availability | Public |
| Verified | See "Verification of this candidate" below |

The synthetic path imports nothing private and reads no private file. The input reader refuses any directory that
does not follow `apc-input/1`.

## (c) Rerun from approved real inputs

The real inputs are the labelled extract (one file of logged teaser views) and the later article snapshot ("cache
B"). Their original formats are read only by the author's private adapter, which converts them to `apc-input/1`
([`input-schema.md`](input-schema.md)). That adapter contains code derived from the 2018–2019 code base whose licence
is not confirmed for public release, so it is not part of this repository. The public code reads only the converted
directory.

### What each stage reads

| Stage (command) | Reads | Writes |
|---|---|---|
| Input checks, deduplication, identity (every command) | `apc-input/1`: 13 integer fields, 7 tag ids and three 100-float vectors per impression (view time, label, slot, three click-time fields, article created/published/updated, section, history length, hotness, lifetime, article vector, older and recent profile); the file hashes in `input.json`; the source checksums recorded by the converter, which define `data_id` | `data_id`, input identity and file hashes in every run manifest |
| `audit --dataset real` (test 12, U13) | Every impression field; for U13 only `published`/`updated` of the snapshot's article records (`articles.npz`) and the number of section labels | Audit report and split timeline (private; aggregates published in `results/`) |
| Feature building (inside `select`) | 17 impression fields; frozen constants (weighted click rate, activity terciles) from fold-1 fitting rows; donor maps for the swap arms hash the row's own raw fields | In-memory feature store |
| `select --track P --stage tuning`, `budget`, `select --track all --resume-from …` | Features, labels, blocks, article groups; development folds V1–V3 | Selection run: chosen hyperparameters, development predictions, fit cache |
| `assess --selection-run …` | As above; refits at each assessment origin on closed batches | One prediction per assessment row (private) |
| `evaluate --assessment-run …` | Predictions, labels, windows, article groups (cluster bootstrap, B = 2,000, seed 20181102), `first_click` for the proxy-cluster sensitivity | Evaluation JSON (private) |
| `sensitivity …` | As above plus variant feature stores (popularity windows, open-window counts, hotness/lifetime, matching-off donors) | Sensitivity JSON (private) |
| `report-tables …`, `figures` | Run JSON and manifests only | `results/*.csv`, figures, specs |

No stage reads the topic model or its dictionary (the extract already holds the topic vectors), or the body, title,
tags and ids of the snapshot's article records.

### Commands (input holders only)

Selection, assessment, evaluation and the sensitivity analyses refuse real data without `--owner-approved`, and
every run refuses a dirty working tree.

```bash
export APC_DATA_DIR=/path/to/private/apc-input APC_OUTPUT_DIR=$PWD/runs
scripts/docker-run.sh audit --dataset real
scripts/docker-run.sh select --dataset real --track P --stage tuning --owner-approved
scripts/docker-run.sh select --dataset real --track all --resume-from <tuning run> --owner-approved
scripts/docker-run.sh assess --dataset real --selection-run <selection run> --owner-approved
scripts/docker-run.sh evaluate --dataset real --assessment-run <assessment run> --owner-approved
scripts/docker-run.sh sensitivity --dataset real --assessment-run <a> --selection-run <s> --evaluation-run <e> --owner-approved
python -m apc report-tables --evaluation-run <e> --assessment-run <a> --sensitivity-run <s> --out <dir>
```

| Item | Value |
|---|---|
| Checks | `manifest verify` on every run (input checksums, config hash, image id, lock hash); protocol tests on real data (`pytest` with `APC_DATA_DIR`); numeric comparison of the new tables with `results/*.csv` (run ids differ, so bytes differ) |
| Verified | The canonical runs of 2026-12-08/09 read the original formats directly, before the input layout existed (`docs/verification-record.md`). On 2026-12-09 the original files were converted to `apc-input/1` and loaded with this repository's reader: input checksums, canonical table SHA-256, row counts (187,314 raw) and `data_id` equal the canonical runs' values. No model was refitted and no assessment label was scored again for this release |

### What cannot be recovered

Reconstructing the 2018 collection is not possible, and this repository does not claim it. These no longer exist:
raw view and click logs; reader and visit ids; click timestamps; the views excluded for a late click; the unseeded draw
of retained negatives; view-time editorial settings and article states; per-reader history lists; the topic model's
training corpus. The 2026 analysis is defined on the extract as it is, so only holders of the extract can reproduce
it. The population-level limitations (U7, U8, U13) stay disclosed, and nobody can re-verify them.

## Verification of this candidate

The first commit of this repository (`0412774`) was checked on 2026-12-09 on the author's machine (Apple M1 Pro, macOS;
Docker Desktop 29.10.1, linux/aarch64). Hosted CI has not run yet; it runs after the first authorised push.

| Check | How | Result |
|---|---|---|
| Clean clone | Fresh `git clone` of `0412774` | 117 tracked files; clean status |
| Python environment | Fresh virtual environment from the hash-locked files (PyPI only) | 60 packages; `pip check` clean |
| Notebook, offline | `notebooks/walkthrough.ipynb` in a fresh kernel; no network except loopback; the private workspace unreadable; `APC_DATA_DIR` unset | All 7 code cells ran once, in order, without errors or stderr output; the 9 release files match the data manifest; the headline table equals `results/paired-gains-v1.0.csv` and `results/tables/headline-v1.0.tex` (registered result Δcos, all articles, +0.0225 [0.0114, 0.0398]); both figures equal `docs/assets/` byte for byte |
| Report | `make -C report check` with TeX Live 2026, offline | Regenerated numbers and print figures equal the committed ones; the rebuilt PDF equals `release/aftenposten-click-prediction-report-v1.0.pdf` byte for byte (9 pages, 424,225 bytes) |
| Download package and manifest | `python scripts/build_download_manifest.py --check` | Byte-reproducible |
| Docker image | `docker build --no-cache --pull -f docker/Dockerfile` from the pinned base image digest | Image `sha256:76e82a0573b2…`; Python 3.13.18; `requirements.lock` SHA-256 `0df1ccb9cbead317…` and the `pip freeze --all` list (24 packages, SHA-256 `e32cf623b09fd1c2…`) identical to the image of the private repository |
| Synthetic end-to-end run | Rebuilt image, `--network none`, checkout read-only: `scripts/docker-run.sh smoke` | Status ok in 40 min; 121 tests passed, 8 skipped (4 need `APC_DATA_DIR`, 4 need Matplotlib, which the image does not install). The digests of all five outputs (`audit_synthetic` `ef43a672…`, `selection` `4546778d…`, `dev_predictions` `390c071f…`, `predictions` `be7b42f6…`, `evaluation` `278bfdcc…`), the config hash, the split id and the package versions equal those of the smoke run of the private repository at the protocol commit on the same day. Synthetic Δcos +0.178 [0.146, 0.217] (planted effect; not a result). Only the synthetic input checksums and the data id differ, because this repository writes synthetic inputs in the public loader's format |
| Font notices | A standard-library script in the rebuilt image over the read-only checkout | 27 files (18 PDF, 9 SVG, ZIP members included): the only embedded fonts are DejaVu Sans (figures) and Latin Modern (report), both listed in `THIRD_PARTY_NOTICES.md`; `LICENSES/DejaVu-fonts.txt` equals Matplotlib 3.11.2's copy |
| Disclosure checks | [`disclosure-review.md`](disclosure-review.md) | Passed |

The second commit adds this record and replaces download manifest v1.0.2 by v1.0.3: the planned-routing text now names
both redirects (`301` from `www` to the apex, then `302` to the download host). Files, sizes and SHA-256 values are
unchanged. The clean-clone notebook, report and manifest checks were repeated on that commit.

The third commit replaces download manifest v1.0.3 by v1.0.4, whose routing text no longer cites a design record of
the website's private repository. Files, sizes and SHA-256 values are unchanged.

The fourth commit records the author's confirmation of the MIT licence for the 2026 analysis code (2026-12-11) and
states its scope in the same terms in `LICENSE`, `README.md` and [`rights.md`](rights.md). No released file, manifest
or checksum changed.

The fifth commit reduces `LICENSE` to the standard MIT text, so that the scope is stated only in `README.md` and
[`rights.md`](rights.md). The sixth commit adds the publication metadata: the public clone URL in `README.md`,
`repository-code` and `date-released` in `CITATION.cff`, and the publication date in the documents that described the
release as unpublished. No released file, manifest or checksum changed.
