# Implementation notes (protocol-v1)

How the code reads points that the frozen protocol leaves to implementation. None of these changes a rule; rule
changes and findings for the owner are in `docs/deviations.md`.

## Code map

| Protocol | Module | Tests |
|---|---|---|
| 2.2, 3.1 read, deduplicate, blocks, `A_j`, checksums | `apc.inputs` (input layout `apc-input/1`; the original formats are converted by a private adapter, D-I1), `apc.data` | 11, 12 |
| 1.2, 2.2 collector rule (synthetic streams only) | `apc.collector`, `apc.synthetic` | 13 |
| 4.2–4.5 features, popularity, history correction, donors | `apc.features` | 1, 2, 6, 7, 8, 14 |
| 3.2 R1, 5 splits | `apc.splits` | 3, 4, 13 |
| 6 models | `apc.models` | 10 |
| 7 selection, assessment | `apc.selection`, `apc.pipeline` | 9, 14, Dc/Dm identity |
| 8 metrics, 9 bootstrap, 10 interpretation | `apc.metrics`, `apc.bootstrap`, `apc.pipeline.evaluate` | `test_metrics.py` |
| 2.4, 2.2, 4.3, 4.5, 5, 8.3 audit and U13 | `apc.audit` | 12 |
| Artifact contract 4 run manifests | `apc.manifest`, `apc.cli` | — |
| 11.2 test 5 | `python -m apc negative-control` | 5 (synthetic in `test_selection.py`) |
| 12.2 timing pilots | `python -m apc pilot` | — |
| 12.2 budget checkpoint (D1), staged selection and fit reuse | `apc.budget`, `apc.selection.FitCache`, `python -m apc budget` | `test_resume.py` |
| 12.3 sensitivity analyses, zero-fit aggregates (D2) | `apc.sensitivity`, `python -m apc sensitivity` | `test_sensitivity.py` |
| Artifact contract 5–6 tables, figures, data manifest | `apc.report` (`report-tables`), `apc.figures` (`figures`) | `test_report.py` |
| Disclosure and reproduction review of `results/` | `scripts/review_results.py` | the script itself (exit status) |

## Readings of the specification

* **L2 penalty in scikit-learn 1.9.** `penalty` is deprecated there; `LogisticRegression(l1_ratio=0.0, solver="lbfgs")`
  is the L2 penalty. All other settings are as in section 6.
* **Untransformed inputs.** Field table 4.2 lists `pop_clk`, `pop_cb_imp` (`log1p`), `pop_cb_ctr` (`logit`),
  `pop_cb_empty` and the three flags without "standardized"; they enter LR and MLP as transformed but not
  standardized.
* **Profile shape (14b).** L2 norm, normalized entropy and maximum weight of the row's own raw profile vector; missing
  when the profile is absent (standardized to 0 for LR/MLP, NaN for HGB).
* **Section pooling for HGB.** The same pooling rule as LR (≥ 5 distinct fitting articles and ≥ 500 fitting rows);
  pooled and unseen sections share the `other` code.
* **Daypart.** Levels are those present in the fitting rows; a level absent from fitting is all-zero (LR/MLP) or an
  unknown (missing) category (HGB), as field 4 states. Windows 1–2 fit on rows before 18:00, so their 18–24 h level
  is unknown for the scored rows.
* **Closed batch `c(i)`.** `max{c : start(c + 1) + 300 < t}` in integer seconds (strict, as R2 and test 13 require);
  `-1` before the first closing.
* **Donor draw.** Exactly as 4.5; a row without an eligible donor (or without a profile) keeps its own profile and has
  no donor weight. One donor map per replicate serves `Dc_sh` and `Dsh`.
* **Negative control (test 5).** The protocol fixes no permutation seed; `negative_control.permutation_seed: 20181105`
  in `configs/protocol_v1.yaml`. Labels are permuted within blocks; `ω`, `p̄`, popularity and donor weights are rebuilt
  from the permuted labels; fold 3; every LR arm at every `C_lr` (S at 1) and HGB `D` at the largest leaves and
  smallest `min_samples_leaf` for both learning rates, all checkpoints.
* **Bootstrap.** A replicate in which a slice has no within-stratum pair is dropped for that slice only and counted.
* **Audit.** [M] values were measured before deduplication, so the comparison uses the raw table (as read, before deduplication); deduplicated
  values are reported beside them. A mismatch is "explained" only when a named variant (documented in
  `docs/deviations.md` F2) reproduces the [M] value exactly.
* **Real-data guard.** In this phase `select`, `assess` and `evaluate` refuse the real extract unless
  `--owner-approved` is given; `smoke` touches real labels only after permuting them within blocks, and `pilot`
  discards its predictions and computes no metric.
* **Timing projection.** `project_budget` scales every remaining 12.1 fit by its fitting rows relative to fold 3 and
  reports an upper bound (every fit of a family at its pilot's cost) and a scaled estimate (also by model-matrix width
  and HGB iterations), adding feature-store and donor-map builds (four, one per remaining command) from measured
  times. `fallback_needed` is computed from the upper bound. It informed F4; the fallback decision itself is taken by
  `apc budget` after the Track P tuning stage (D1 in `docs/deviations.md`).
* **Re-projection (`apc budget`).** Reads the tuning run's fit records (seconds, fitting rows, arm, `C_lr`, fold), its
  wall-clock and load/context times, the selected `C_lr` of each LR arm, and the pilot run; it reads no score. Rule
  in the module docstring of `src/apc/budget.py`. LR refits at window scale use log t = α(arm, `C_lr`) + β log n,
  fitted over all tuning fits with one common β ≥ 1 (a per-arm fit over three folds proved unstable on synthetic
  data); fitting rows come from the tuning run, and a pilot run from other data is refused. HGB and MLP keep the
  pilot upper bound. The ladder applies 12.2 steps
  1..k cumulatively; a slowest-`C_lr` variant is reported as a cross-check only.

* **Sensitivity analyses (12.3).** All refits are LR at each arm's selected `C_lr` and score the registered assessment
  rows once. Every analysis keeps the registered evaluation frame: the same strata, the registered `seen_in_fit`
  slices (from the registered fitting sets, also under S-AVAIL), the real-donor slice, the article clusters, `B` and
  seed. Each bootstrap replicate therefore draws the same articles as the registered evaluation, and the registered
  contrasts recomputed in the sensitivity run must equal the evaluation run's (checked). Readings:
  * *S-AVAIL.* Fitting rows: `t ≥ 02:00` and `t < τ − 300` (the previous design; the audit reproduces its row counts).
    Open-window popularity: exposure, click count and empty flag over the same window as the click count,
    `[t − 300 − W, t − 300)`, over all retained rows of the article, including negatives whose batch has not closed;
    `pop_cb_ctr` keeps the smoothing of 4.3. This is the denominator whose empty count the audit reproduces (1,104
    assessment rows before deduplication, 1,103 of the 57,708 evaluated rows; the sensitivity run gives 1,103). The real-time click count is unchanged.
  * *S-POP.* The popularity group keeps only `pop_clk` (fields 6–8 dropped) in `C`, `Dm`, `Dc`, `D`.
  * *S-W.* `W` = 1,800 and 7,200 s in the real-time count only; closed-batch fields unchanged.
  * *S-HOT.* `hotness` and `lifetime` (no missing values in the extract; 8 and 3 levels) enter `C`, `Dm`, `Dc`, `D` as
    numeric inputs, standardized on each origin's fitting rows like the other numeric LR inputs.
  * *S-MATCH.* Donor maps rebuilt with activity matching off (whole eligible pool); eligibility, identity fallback,
    weights and seeds unchanged, so the real-donor slice is identical (checked).
  * *S-FRESH.* Rows of block `b` with `t > s_b + 300` (strict, so a row in the closing second keeps the earlier model)
    get the model fitted at origin `s_{b+1}`, whose fitting rows are blocks 1 … `b − 1`; earlier rows keep the
    registered prediction. Only the b14 model (origin 11-02 06:00) is new; the others are reproductions (D2).
  * *S-STATIC.* The window-1 models (reproduced, D2) score all six windows.
  * Each variant fit gets its own `config_id`: the feature-list version carries the analysis name
    (`features-v1+S-POP`, ...), and `S-W` also changes the popularity window in the identifier.
* **Reading of a sensitivity result.** Exploratory; reported with its paired interval (or as a point estimate where
  the protocol gives none). For the summary, each result's section-10 category is compared with the registered one:
  "same category"; "weaker gain" or "stronger gain" when both are gains (lower bound above 0); "no longer a
  demonstrated gain" when the registered result was a gain and the variant's is not. This is a reporting
  convention for the robustness summary, not a test, and it changes no registered category.
* **Zero-fit aggregates for the figures.** Development-fold deltas use the selected configurations' development
  predictions (fold = one block, so sAUC is the block's AUC), with the same bootstrap. Reliability bins with 95 %
  intervals: the bins of `population_metrics` (weighted quantiles of the prior-corrected prediction, fixed across
  replicates), the observed weighted rate re-estimated in each article resample. The F5 exclusion recomputes point
  estimates without the articles that hold every row with sample-scale logit above +5 under an LR arm with topic
  inputs; it reports the number of such articles, never their keys or row counts.
* **Disclosure rule in the exported tables.** Contract 6 (P1): a cell with fewer than 10 positives, 10 negatives or 3
  articles is blanked and marked `suppressed`; counts are never finer than a 2-hour block. The share of sample-scale
  predictions above 0.99 is therefore suppressed where those rows come from fewer than 3 articles.
* **Figures.** Rendered only from the CSV files in `results/`, which also feed the Vega-Lite specs for a website
  component. Plotting needs matplotlib, which the analysis image does not contain: `requirements-figures.lock`
  (hash-locked, versions shared with `requirements.lock` constrained to it) installs it in a separate environment;
  the figures read no row-level data, so they need neither the image nor `APC_DATA_DIR`.

## Reproducibility mechanics

* **Run ids and manifests.** `<UTC>-<protocol short hash>-<stage>`; the manifest records the commit, clean-tree flag,
  protocol commit, config hash, split id, dataset checksums and table hash, package versions, thread settings, the
  image id (`APC_IMAGE_ID`, set by `scripts/docker-run.sh`), the lock-file hash, per-fit records and digests of every
  output. A run from a dirty tree needs `--allow-dirty` and is marked `canonical: false`.
* **Determinism.** LR and HGB are deterministic; MLP uses `torch.use_deterministic_algorithms(True)`, 4 threads and
  seeds 101/202/303. BLAS/OpenMP pools are limited to `threads.cpu` (8) with threadpoolctl, after SciPy and
  scikit-learn are imported so that SciPy's bundled OpenBLAS and the OpenMP runtime are included (before commit
  `0b8e64d` they ran at the VM's 10 threads; all output digests are unchanged). Predicting a subset of rows
  can differ from predicting the whole block in the last bit (BLAS summation order); the regression tests compare
  model hashes exactly and such predictions to 1e-12 relative.
* **Staged selection and fit reuse.** A stand-alone `select` run stores every development fit as it finishes
  (`fits/<config id>-f<fold>.npz`: the scored predictions at every checkpoint, the fit record or the failure).
  `--resume-from <run>` reuses the fits of an earlier run only if the package source hash, configuration, split id,
  lock hash and input data id are identical and the fitting and scored row hashes match; otherwise it refuses.
  Reused fits appear in the manifest with `reused_from` and their original seconds. `--stage tuning` (Track P only)
  runs the 96 tuning fits and 3 slot-only fits and marks the swap replicates as pending; `assess` refuses such a
  selection. A tuning stage followed by a resumed full run gives the same selection and development predictions as
  one uninterrupted run (`tests/test_resume.py`).
* **Synthetic data.** Generated by `apc.synthetic` on the extract's calendar and passed through the reference
  collector; the dataset directory name hashes the generator version and every configuration value it depends on.
  The collector's 5 % negative retention is an independent keyed draw per (seed, batch, view id), so test scenarios
  that differ by one event keep every other draw (the original collector's draw was an unseeded per-row Bernoulli; independence is
  what U2 assumes). `keep_ids` forces chosen test views to be retained.
* **Test-only identity.** Tests attach a `uid` column (the synthetic view id) so rows can be matched across extracts
  that differ by inserted or deleted rows; production code never reads it.

## Not implemented in this phase

Publication (uploads, the website component, the scrubbed P1 run manifests) belongs to a later phase and needs
separate owner decisions.
