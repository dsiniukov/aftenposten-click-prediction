# Verification record (protocol-v1 implementation)

*2026-12-08. Covers protocol section 14, steps 1–8 and 10. No model selection, assessment or evaluation has been run on
real labels; the only real-label model scores are from the permuted-label smoke folds and the negative control.
Everything here is an aggregate; the full audit table (which has sub-block counts) and all row-level outputs stay in the
git-ignored `runs/`.*

## Commits

| Commit | Content |
|---|---|
| `4f19dc5` | `protocol-v1` (annotated tag; specification and artifact contract, unchanged) |
| `616db6f` | Readers for the original file formats (derived from the 2018–2019 code; kept in the author's private input adapter, not in the public repository) |
| `efb357a` | Pipeline (data, collector reference, features, splits, models, selection, metrics, bootstrap, audit, CLI) |
| `4040877` | Protocol tests 1–14 and the metric cross-checks |
| `ad14d64` | Docker environment, reproduction docs, deviations log |
| `9b5b72e` | One data record per dataset in run manifests; donor-map timing in the pilot |
| `0b8e64d` | Thread cap applied to SciPy's OpenBLAS and the OpenMP runtime |

## Environment

| Item | Value |
|---|---|
| Image | `apc:protocol-v1`, id `sha256:5914c48c766cc0252ca8f3efe3718eb9fbc4410cdadba09862f971d5c6ef7fe8` |
| Base | `python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7` |
| Lock | `requirements.lock` SHA-256 `0df1ccb9cbead317824cf7f1e489e276c601aad0d1f00afe11ac09ff52bb5f76` (installed with `--require-hashes`) |
| Packages | Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, PyTorch 2.15.0+cpu, threadpoolctl 3.8.0, PyYAML 6.0.4 |
| Config | `configs/protocol_v1.yaml` hash `c556e618828467dbbe012d90a90bc6c2b72c4af11f68ba1179a4131180e5df75`; split id `splits-v1@c267383551c3b0d41721917b22860ba3a74b4075e895ba7d59b11bfe5f1aeb64` |
| Seeds | synthetic 7; donor swap 20181101; bootstrap 20181102; negative-control permutation 20181105; HGB `random_state` 0; MLP 101, 202, 303 |
| Real input checksums (SHA-256, first 16 hex) | extract `0db68db806373be3`; article snapshot: record table `dea17c89c5c326c8` and three metadata files `1b572e9087c4182b`, `0a9e647aec002eb1`, `e8f759c8f8a7bc7d`; deduplicated table `1491b94ddef69e1e` |
| Host | Apple M1 Pro (8 performance + 2 efficiency cores), 16 GB |
| Container | Docker Desktop 29.10.1, VM linux/aarch64 with 10 vCPUs and 7.9 GB; `--cpus 8 --network none`; code mounted read-only at `/work`, data read-only at `/data` |
| Threads | BLAS and OpenMP pools 8 (all three pools from `0b8e64d`), PyTorch 4 intra-op |
| Other load | Thirteen unrelated, idle containers in the same VM: together under 0.1 CPU and about 0.9 GB (one reading) |

## Reproduction in Docker

Two smoke runs per code commit, each from an empty output directory (synthetic data regenerated, extract read
again): `ad14d64` runs a and b, `0b8e64d` runs c and d. All four have identical digests of every output
(`audit_synthetic`, `audit_real`, `selection`, `dev_predictions`, `predictions`, `evaluation`), identical config hash,
split id, image id, lock hash, seeds, package versions, input checksums and table hashes. The thread-cap change of
`0b8e64d` left every digest unchanged. Each smoke takes 28–31 min. `manifest verify` passes on the smoke, pilot and
negative-control manifests, including the real input checksums.

Synthetic end-to-end result (planted data, B = 2,000): Δ_cos 0.178 (95 % CI 0.146–0.217), unseen 0.256 (0.179–0.333),
Δ_pers 0.175 (0.142–0.216). The generator plants a strong cosine effect, so this only shows that the pipeline recovers
it.

```bash
docker build -f docker/Dockerfile -t apc:protocol-v1 .
```

```bash
APC_DATA_DIR=/path/to/extract APC_OUTPUT_DIR=$PWD/runs/fresh scripts/docker-run.sh smoke
```

```bash
APC_DATA_DIR=/path/to/extract APC_OUTPUT_DIR=$PWD/runs/fresh scripts/docker-run.sh negative-control --dataset real
```

```bash
APC_DATA_DIR=/path/to/extract APC_OUTPUT_DIR=$PWD/runs/fresh scripts/docker-run.sh pilot --dataset real
```

```bash
APC_DATA_DIR=/path/to/extract APC_OUTPUT_DIR=$PWD/runs/fresh scripts/docker-run.sh manifest verify --run-id <run id>
```

## Real-data audit (test 12)

125 checks against the protocol's [M] values (measured before deduplication, so compared on the raw table):
123 match exactly, 2 are explained by a named variant that reproduces the [M] value exactly (F2: design-time scripts
used non-strict batch closing), 0 unexplained: **PASS**.

| Quantity | Expected [M] | Observed (raw) | Deduplicated (used) |
|---|---:|---:|---:|
| Rows | 187,314 | 187,314 | 187,229 |
| Exact duplicate rows removed | 85 | 85 | — |
| Positives | 78,208 | 78,208 | 78,124 |
| Fitting rows, folds 1 / 2 / 3 | 52,913 / 70,284 / 87,678 | same | 52,887 / 70,247 / 87,637 |
| Fitting rows, windows 1–6 | 109,527 / 127,470 / 144,299 / 162,138 / 172,914 / 175,250 | same | 109,480 / 127,415 / 144,236 / 162,063 / 172,834 / 175,170 |
| Assessment rows / positives / articles | 57,738 / 24,009 / 261 | same | 57,708 / 23,980 / 261 |
| Unseen assessment rows / articles | 23,532 / 68 | same | 23,518 / 68 |
| Seen rows, closed batch non-empty / empty | 34,024 / 182 | same | 34,008 / 182 |
| Unseen rows, closed batch non-empty / empty | 12,345 / 11,187 | same | 12,340 / 11,178 |
| Assessment rows with `pop_clk` = 0 (popularity cold start) | 2,234 | same | 2,233 |
| Assessment rows with an empty closed batch | 11,369 | same | 11,360 |
| Donor fallback: identity rows / assessment profile rows | 11,109 / 56,919 (19.5 %) | same | 11,100 / 56,889 |
| Identity rate, profile rows from 02:05 | 0.21 | 0.21 | 0.21 |
| Development rows with an empty closed batch (02:05–18:00) | 27,434 | 27,442 (27,434 non-strict) | 27,420 |
| Identity profile rows from 02:05 | 38,302 | 38,310 (38,302 non-strict) | 38,279 |
| Median eligible donor pool, last closed batch | 148 | 148 | 148 |

## U13 check (history-article vectors from the later cache)

Run as specified, read-only and aggregate: among cache-B articles published in the 30 days before 2018-11-02
06:00 UTC, 87 of 3,396 (2.6 %) have `updated` after that time; lag quartiles 0.5, 18.2 and 69.4 days. For the last 10
days: 55 of 1,209. 155 articles in the window have `published` after `updated`. The cache-miss bound is the 793 rows
with history clicks but no profile, which the audit reproduces exactly.

*What it establishes:* if `updated` records every edit, at most about 2.6 % of recently published cached articles
changed after the extract, and at most 793 rows lost their whole profile to cache misses.
*What stays unknowable:* whether any reader's history articles are among the edited ones; partial cache misses
(deleted history articles dropped from a profile that still exists); edits that did not move `updated` (the 155
published-after-updated articles show that the field is not a clean edit log); how much the edits changed topic
vectors and in which direction; and whether any of this correlates with clicks. U13 therefore stays a disclosed
limitation of every profile-derived input, as the protocol states.

## Tests

* All 87 tests pass inside Docker with the real extract mounted (19 min) and locally (2 min): protocol tests 1–14,
  test 5 on synthetic data, the `Dc`/`Dm` identity check, the stratified AUC and paired-bootstrap cross-checks
  against independent implementations and known answers, and the manifest and thread-cap checks. Each smoke also
  runs the 85 non-slow tests (pass).
* Test 5 (negative control), real extract, Docker: labels permuted within blocks and every label-derived feature
  rebuilt; development fold 3, every LR arm at every `C_lr` and HGB `D`; 45 candidates, maximum |`sAUC` − 0.5| =
  0.0103 (tolerance 0.02): **PASS**, identical at `ad14d64` and `0b8e64d`.

## Timing pilots (12.2)

See F4 in `docs/deviations.md` for the measurements and the projection of the remaining 589 fits (decided by the
owner as option (c), deviation D1).
In brief: LR `D` at `C_lr` = 10 161 s, HGB `D` 1,500 iterations 71 s, MLP 26 s; peak RSS 1.5 GB; projection 12.1 h
(scaled estimate) to 26.8 h (upper bound) against the 20 h budget.

## Development selection, real extract (owner-approved 2026-12-08; deviation D1)

Staged path checked first on synthetic data in Docker: tuning stage 99 new fits; resumed Track P 24 new + 99 reused;
resumed all tracks 192 new + 99 reused, with selection and development-prediction digests identical to the one-shot
smoke run (`4546778d…`, `390c071f…`); `tests/test_resume.py` (10 tests).

| Run | Commit | Development fits | Wall-clock |
|---|---|---|---:|
| `20261208T191518Z-4f19dc5-select-P-tuning` | `61e7678` | 99 new (96 tuning, 3 slot-only) | 1.80 h |
| Budget checkpoint (`apc budget`, timing only) | `61e7678` | — | 10.18 h projected of 20 h; no fallback |
| `20261208T210443Z-4f19dc5-select-all` | `c7575fe` | 291 = 99 reused + 192 new (24 LR, 96 HGB, 72 MLP) | 0.97 h |

Both runs: canonical (clean tree), image `sha256:5914c48c…`, `manifest verify` OK including input checksums.
Failures 0; LR retries 0 and convergence warnings 0 (largest lbfgs iteration count 1,512 of 2,000); no collapsed
predictions; no HGB checkpoint at its cap. New-fit time in the second run: LR 883 s, HGB 1,593 s (pilot upper bound
5,436 s), MLP 972 s (upper bound 1,512 s). Development selection used 2.77 h of wall-clock; with the pilots, 2.95 h
of the 20 h budget is spent.

Selected configurations (rule: cheapest candidate within `eps_cfg` = 0.002 of the best development `sAUC`):

| Family | Arms | Selected | Note |
|---|---|---|---|
| LR | `A`, `B`, `C`, `Dm`, `Dc`, `D`, `Dc_sh`, `Dsh` | `C_lr` = 0.01 | best in every arm; lowest value of the frozen grid |
| LR | `S` | `C_lr` = 1 (fixed) | slot-only reference |
| LR | `Dc_sh`, `Dsh` | 5 replicates each | replicates 2–5 at the selected `C_lr` |
| HGB | `C`, `Dm`, `Dc`, `D` | lr 0.1, 7 leaves, `min_samples_leaf` 200; 50, 200, 100, 350 iterations | cheapest configuration, within `eps_cfg` of the best; not cap-bound |
| MLP | `D` | hidden (64), lr 1e-3, dropout 0.2; 5 epochs | best candidate |
| Track S | — | **HGB** | family development `sAUC`: HGB 0.7212, MLP 0.7013, LR 0.6821; `eps_fam` = 0.005 |

These are development-fold quantities only. No assessment row has been scored. The run's own `selection.json` also
holds the Track P precision note (development-fold width of the Δ_cos interval, not used for any decision).

## Assessment and evaluation, real extract (protocol 14 steps 12–13; owner decision 2026-12-09)

| Run | Commit | Content | Wall-clock |
|---|---|---|---:|
| `20261208T222215Z-4f19dc5-assess` | `66da595` | 144 refits (LR 102, HGB 24, MLP 18); predictions digest `f12294f76ab8…` | 1.40 h |
| `20261208T234625Z-4f19dc5-evaluate` | `66da595` | article bootstrap B = 2,000, seed 20181102; result tables; digest `62e46a38c68a…` | 0.17 h |

Checks: canonical runs; 0 failures, retries or convergence warnings (largest lbfgs iteration count 443); 57,708
assessment rows, each predicted exactly once, from 6 window origins; 30 prediction vectors, all finite; every arm
fitted on identical window fitting rows. Unseen support: 68 articles, 11,506 positives (thresholds 30 and 500): met.
Budget spent so far: 4.5 h of 20 h.

Label: *protocol-locked re-analysis of previously explored data.* Interpretation (section 10, `delta_min` = 0.005):

| Contrast | Slice | Estimate | 95 % interval (article bootstrap) | Interpretation |
|---|---|---:|---|---|
| Δ_cos = `Dc` − `Dm` (primary) | all | +0.0225 | [+0.0114, +0.0398] | gain above the research threshold |
| Δ_cos | unseen articles | +0.0392 | [+0.0149, +0.0802] | gain above the research threshold |
| Δ_pers = `D` − `C` (key secondary) | all | +0.0446 | [+0.0264, +0.0722] | gain above the research threshold |
| Δ_pers | unseen articles | +0.0669 | [+0.0511, +0.1229] | gain above the research threshold |

Robustness prescribed by the protocol: leave-one-window-out Δ_cos 0.021–0.024 and Δ_pers 0.042–0.047; proxy-cluster
(`first_click_date`) intervals Δ_cos [+0.0205, +0.0244], Δ_pers [+0.0414, +0.0478]; swap replicates of `Dc_sh` and
`Dsh` within 0.0007 of each other. Track S winner (HGB `D`) `sAUC` 0.718 [0.691, 0.747]. Finding F5 in
`docs/deviations.md` concerns extreme LR predictions on two unseen articles; the registered results above are
unchanged by it. All other contrasts, slices and population metrics are in the run's `evaluation.json` and
the aggregate tables in `results/` (committed after the disclosure review below and published in this repository on 2026-12-11).

## Sensitivity analyses, real extract (protocol 12.3; owner decision 2026-12-09)

| Run | Commit | Content | Wall-clock |
|---|---|---|---:|
| `20261209T005733Z-4f19dc5-sensitivity` | `3a06c7c` | 154 new LR fits as planned, 37 reproductions of registered window models (D2); bootstrap B = 2,000 on the registered resamples | 2.43 h |

Checks: canonical run in Docker on a clean tree; 0 failures, retries or convergence warnings (largest lbfgs iteration
count 541); 0 hash mismatches among the 37 reproductions; new fits per analysis equal the plan; registered contrasts
recomputed in the run equal the evaluation run's (max |difference| 0.0); reliability bins equal the evaluation's
population metrics (0.0); S-STATIC window-1 predictions equal the registered ones (0.0); S-MATCH keeps every real
donor; S-AVAIL's open-window denominator is empty for 1,103 evaluated rows, the audit's post-deduplication count.
Budget spent so far: about 6.9 h of 20 h.

Every analysis keeps Δ_cos and Δ_pers in the registered category, *gain above the research threshold*, in all four
slices (all, seen, unseen, real donor); S-MATCH keeps Δ_cos,swap there too. Readings, the zero-refit diagnostics
and the F5 exclusion (post hoc, point estimates only) are in
[`results-interpretation.md`](results-interpretation.md).

Aggregate tables and figures: `python -m apc report-tables --evaluation-run 20261208T234625Z-4f19dc5-evaluate
--assessment-run 20261208T222215Z-4f19dc5-assess --sensitivity-run 20261209T005733Z-4f19dc5-sensitivity`, then
`python -m apc figures` in the figures environment (`requirements-figures.lock`). Fast tests: 106 passed, 6 skipped
(the skipped ones need `APC_DATA_DIR`); with `APC_DATA_DIR` set, the 20 real-data tests pass.

## Disclosure review of the aggregate release and Figure 3a revision (owner request 2026-12-09)

`python scripts/review_results.py` re-renders every figure from the nine CSV files and checks the release. It
checks the P1 cells and withheld values, timestamps, paths and credential-like strings in every file, and the chart
specifications' data sources, fields and tooltips. It checks that every plotted coordinate and printed number equals
its CSV value, that the PDF, SVG, captions and Vega-Lite files are byte-identical to a fresh render, and that the
LaTeX table equals `paired-gains` to four decimals. With `--private` it also tests whether released values let a
reader estimate a P1-suppressed F5 count (printing ratios only). It also scans `results/`, the docs and every
reachable Git blob for any view, creation or publication timestamp of the extract. The review withheld the Brier
score and top-decile mean prediction of the LR topic arms and the outermost calibration bin edges, and corrected two
statements in F5. Figure 3a now separates the three development folds from the six assessment windows, prints each
period's pooled estimate and shows the S-STATIC points. Record, file hashes and the pre-push history list:
[`disclosure-review.md`](disclosure-review.md).

## Corrections found while writing up the results (2026-12-09)

Two discrepancies found while writing up the results were checked and corrected at their source; no model was
refitted and no estimate changed.

* `results/arm-metrics-v1.0.csv`: the `winner` row (HGB `D`) was labelled `family = lr`. Fixed in `apc.report`
  (`arm_family`, test `test_winner_row_takes_the_family_of_its_arm`), tables regenerated with the `report-tables`
  command above. One cell and the data manifest's hash entry changed; figures re-render byte-identical; the public
  review passes (253 checks) and the private review gives the same single known history finding. Details:
  [`disclosure-review.md`](disclosure-review.md).
* `docs/deviations.md`, F5: the negative `C − B` (−0.028) had been listed as a consequence of the two extreme
  articles. Without them its post-hoc point estimate is −0.027, so the text now says the articles do not explain it.

