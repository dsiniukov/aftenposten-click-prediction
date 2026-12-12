# Deviations log (protocol-v1)

Protocol section 7.1: any change after the freeze is recorded here with date, reason and affected results before the
affected runs. Implementation readings of points the protocol leaves open are listed separately in
`docs/implementation-notes.md`; they change no rule. "The owner" is the study's author. Protocol section numbers refer
to the frozen text and to its public derivative [`methods-v1.md`](methods-v1.md), which keeps them.

## Deviations taken

### D1 — The fallback decision of 12.2 is taken at a measured checkpoint after Track P tuning (owner-approved, F4 (c))

*Decided by the owner 2026-12-08, before any real-data selection fit.*

**Protocol.** 12.2: fit three timing pilots, "extrapolate with the counts above; if the projection exceeds 20 h,
apply the fallback order", before selection.

**Change.** The pilot projection straddled the budget (12.1 h to 26.8 h, F4), so the fallback decision moves to one
timing-only checkpoint. Development selection starts with the Track P tuning stage: exactly the 96 tuning fits
(8 arms × 4 `C_lr` × 3 folds) and the 3 slot-only fits; no fallback step touches them. Then the whole plan (core plus
sensitivity) is re-projected as elapsed wall-clock plus estimated remaining work, from the measured LR fit times, the
pilots for HGB and MLP, and no score (rule fixed in `src/apc/budget.py` before the tuning run). If the projection
exceeds 20 h, the fallback order is applied in its prescribed sequence, and the calculation and steps are recorded
below before any remaining fit starts. If the prescribed steps still leave it over budget, selection pauses for the
owner. The remaining development fits reuse the 99 tuning fits (`--resume-from`), which equal refits bit for bit.

**What it does not change.** Estimand, arms, grids, folds, windows, timing rules, data eligibility, selection rules,
evaluation and the fallback order itself. The only difference from the frozen procedure is when the projection is
made and which measurements feed it.

**Checkpoint result (2026-12-08, recorded before any remaining fit started).**

Tuning run `20261208T191518Z-4f19dc5-select-P-tuning` (commit `61e7678`, clean tree, image `sha256:5914c48c…`, real
extract): 99 new development fits (96 tuning, 3 slot-only), 0 failures, 0 retries, 0 convergence warnings, largest
lbfgs iteration count 1,512 of 2,000. Wall-clock 6,480 s (1.80 h), of which fits 6,416 s, data load 29 s, features
and donor maps 28 s. Fit times on the same arm and `C_lr` vary up to twofold between folds without a trend in
fitting rows (VM timing noise); the common growth exponent fitted over the 33 arm × `C_lr` groups is below 1 and is
floored at 1 (linear in fitting rows), as the rule prescribes.

Command (timing and workload only; reads no score):
`python -m apc budget --tuning-run runs/selection/20261208T191518Z-4f19dc5-select-P-tuning
--pilot-run runs/docker-c/20261208T152813Z-4f19dc5-pilot --elapsed-run runs/docker-a/20261208T151806Z-4f19dc5-pilot`.
Workload input: the selected `C_lr` is 0.01 for every tuned LR arm (`S` fixed at 1).

| Component | Fits | Hours |
|---|---:|---:|
| Elapsed: timing pilots (two runs) and the tuning run | 3 + 99 | 1.97 |
| LR swap replicates 2–5, development | 24 | 0.21 |
| LR assessment refits | 42 | 0.55 |
| LR swap replicates, assessment | 60 | 1.14 |
| LR sensitivity refits (12.3) | 154 | 3.05 |
| HGB selection (pilot upper bound) | 96 | 1.51 |
| HGB assessment refits (pilot upper bound) | 24 | 0.80 |
| MLP selection (pilot upper bound) | 72 | 0.42 |
| MLP assessment refits (pilot upper bound) | 18 | 0.22 |
| Preprocessing; load and context for 4 commands; evaluation and bootstrap (0.2 h estimate) | — | 0.31 |
| **Projected total** | **592** | **10.18** |

Budget 20 h: **within budget with no fallback step**; no step of 12.2 is applied. (Ladder, for the record: after step
1, 8.67 h; after all seven, 6.32 h.) Cross-check that does not decide: charging every LR fit at its arm's slowest
`C_lr` gives 23.44 h, which step 1 alone would bring to 17.79 h. Development selection continues with
`select --track all --resume-from 20261208T191518Z-4f19dc5-select-P-tuning --fallback-steps 0`, which reuses the 99
fits and runs the remaining 192 development fits (24 LR swap replicates, 96 HGB, 72 MLP).

*Outcome.* That run (`20261208T210443Z-4f19dc5-select-all`, commit `c7575fe`) took 0.97 h against 2.2 h projected
for those fits; no fallback was applied. Wall-clock spent so far: 2.95 h of 20 h.

### D2 — S-STATIC and S-FRESH refit registered window models instead of reusing stored ones (compute only)

*Recorded 2026-12-09, before the sensitivity run.*

**Protocol.** 12.3: S-STATIC "reuses the window-1 models to score windows 2–6" (0 fits); S-FRESH scores block `b`
after its first 300 s "by the model fitted on blocks 1 … `b − 1` (the window model of block `b + 1`)", so "only
block b14 needs a new model" (4 fits).

**Change.** The assessment run stored predictions and model hashes, not fitted models. The sensitivity run therefore
refits those registered models from the same fitting rows, preprocessing and `C_lr`: the 17 window-1 LR models for
S-STATIC (`S`, `A`, `B`, `C`, `Dm`, `Dc`, `D`, `Dc_sh` and `Dsh` replicates 1–5) and the window-2 to window-6 models
of `C`, `Dm`, `Dc` and `D` for S-FRESH (20). Each reproduction is checked against the model hash recorded at
assessment (`assessment.json`), and S-STATIC's window-1 predictions must equal the registered ones exactly. LR fits
are deterministic in the canonical image, so a matching hash is the same model.

**What it does not change.** No new model, no new choice: the 154 sensitivity fits of 12.1 are unchanged, and
the 37 reproductions only cost wall-clock (counted against the 20 h budget). A hash mismatch or failed reproduction
is reported, not hidden (the command exits non-zero).

The implementation otherwise follows the tagged protocol (`protocol-v1`, commit `4f19dc5`) and artifact contract.
F1 was decided as the frozen specification (no change).

## Implementation changes for the public release (no analysis rule changed)

### D-I1 — Inputs are read from the public layout `apc-input/1` (2026-12-09, after all canonical runs)

*Reason.* The original file formats are read by code derived from the 2018–2019 code base, whose licence is not
confirmed for public release. The public code therefore reads a documented, NumPy-only layout
([`input-schema.md`](input-schema.md)). The author's private adapter converts the original files to it.

*What changed.* Protocol 3.1 rule 1 ("decode the extract with a dependency-free reader") is now done in two steps:
the private adapter decodes and converts, and `apc.inputs` reads and validates. Deduplication, block ids, closing
times and every later stage are unchanged. Run manifests record the converted files' hashes (`input_files`) in addition
to the source checksums (`checksums`). The synthetic generator writes the same layout directly
(`GENERATOR_VERSION` "synthetic-v3"); its stream, collector and seeds are unchanged. The frozen configuration keeps
its `data.extract`, `data.cache_dir` and `data.payload_crc_every` entries, so its hash is unchanged; only the private
adapter reads them now.

*Effect on results.* None. On 2026-12-09 the original files were converted and loaded with the public reader. The
input checksums, the canonical table SHA-256, the raw and deduplicated row counts and `data_id` all equal the
canonical runs' values. A test in the private adapter converts synthetic data written in the original formats and
compares it with the public synthetic writer: every column, the article records, the table hash and the U13 check are
identical. No model was refitted.

### D-I2 — Public methods document is an abridged derivative of the frozen text (2026-12-09)

*Reason.* The frozen protocol text describes material outside this release: file locations in a private workspace,
internals of the original collection query, results of earlier models, a file this study does not use, and
administrative planning. [`methods-v1.md`](methods-v1.md) keeps every rule, constant, test and section number, and
omits or rewords only that material. Its header lists the changes.

*Effect.* None on the analysis. Runs in this repository identify the protocol by the recorded freeze commit and check
the derivative's SHA-256 ([`provenance.md`](provenance.md)). The frozen text and its fingerprint stay in the private
research repository.

## Findings recorded for the owner

### F1 — Heavy-tailed standardized topic inputs in LR and MLP (owner decision before selection)

*Recorded 2026-12-08. Status: decided by the owner 2026-12-08, option (a): keep the frozen specification. No change made.*

**Finding.** Field table 4.2 standardizes `art_topic`, `older_topic` and `recent_topic` (100 LDA weights each)
with fitting-row mean and standard deviation for LR and MLP. The LDA weights are sparse: most values are near zero
and a few are large, so the smallest fitting-row standard deviation is about 3·10⁻⁴. Standardized values are therefore
heavy-tailed on fitting rows as well as scored rows, and articles first seen after an origin often lie outside the
fitting range. Label-free measurements on the real extract (arm D preprocessing, frozen spec):

| Origin | Scored rows | Scored rows with any \|z\| > 20 | Max \|z\| scored | Max \|z\| fitting | Fitting rows with any \|z\| > 20 | Scored rows outside fitting range | Largest excess beyond fitting range |
|---|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 17,390 | 539 | 110 | 123 | 3.0 % | 952 (5.5 %) | 71 |
| fold 2 | 21,843 | 1,201 | 99 | 135 | 3.2 % | 5,437 (24.9 %) | 90 |
| fold 3 | 17,935 | 3,512 | 84 | 145 | 3.1 % | 5,156 (28.7 %) | 38 |
| window 1 | 16,821 | 2,397 | 173 | 156 | 3.2 % | 1,055 (6.3 %) | 164 |
| window 2 | 17,827 | 1,520 | 183 | 144 | 3.1 % | 1,107 (6.2 %) | 167 |
| window 3 | 10,771 | 670 | 151 | 147 | 3.1 % | 604 (5.6 %) | 138 |
| window 4 | 2,336 | 114 | 98 | 158 | 3.1 % | 41 (1.8 %) | 62 |
| window 5 | 1,716 | 194 | 59 | 161 | 3.1 % | 203 (11.8 %) | 10 |
| window 6 | 8,237 | 614 | 72 | 162 | 3.1 % | 853 (10.4 %) | 17 |

These are feature values only; no label of the real extract was used.

**Why it may matter.** LR and MLP extrapolate linearly in these inputs, so an article whose topic weight exceeds
everything in the fitting rows can receive a large article-level offset. That changes ranking across articles within a
window, which is what `sAUC` measures. HGB is unaffected (trees are invariant to monotone transformations). The
inputs enter `C`, `Dm`, `Dc` and `D` identically, so Δ_cos remains a like-for-like contrast. `D` adds the two profile
topic vectors, so Δ_pers (`D − C`) may be affected more than Δ_cos.

**Synthetic-only illustration** (planted data; not evidence about the real extract). LR development `sAUC` (best C
over {0.01, 0.1, 1}) under the frozen spec vs a hypothetical clip of every standardized input to ±5:
B 0.6469 vs 0.6465; C 0.6166 vs 0.6223; Dm 0.6139 vs 0.6202; Dc 0.7870 vs 0.7902; D 0.7762 vs 0.7796; Δ_cos 0.1730 vs
0.1701; Δ_pers 0.1596 vs 0.1573. On these data the clip changes contrasts by about 0.003. The size on the real
extract is unknown and cannot be measured in this phase without real development scores.

**What a change would affect.** The estimand is defined "under L2 logistic regression and this protocol", so any
change to the preprocessing redefines the LR pipeline of every arm with topic inputs (`C`, `Dm`, `Dc`, `D`, `Dc_sh`,
`Dsh`) and MLP `D`. It would have to be decided before full selection and applied to all of them.

**Options.** (a) Keep the frozen specification (default; recommended, because the synthetic illustration shows a
small effect and a change motivated by an implementation observation weakens the pre-registration);
(b) record a deviation that clips standardized LR/MLP inputs to ±5 for all arms, decided before any real selection.

### F2 — Design-time [M] values used non-strict batch closing at `start(b) + 300`

*Recorded 2026-12-08. Status: explained; no change.*

Two audit values differ from the protocol's [M] numbers by 8 rows under the protocol rule `A_j < t`:

| Check | Expected [M] | Observed (protocol rule) | Observed with `A_j ≤ t` |
|---|---:|---:|---:|
| Development rows with an empty closed batch (02:05–18:00) | 27,434 | 27,442 | 27,434 |
| Identity (no-donor) profile rows from 02:05 | 38,302 | 38,310 | 38,302 |

The design-time scripts counted a batch closing in the same second as `t` as closed. That affects only rows at
exactly `start(b) + 300` (24 rows in the extract). No assessment-row count changes (the assessment empty count is
11,369 under both rules). The protocol rule (strict, section 3.2 and test 13) is kept; the audit marks these two checks
"explained" only because the named variant reproduces the [M] value exactly.

### F3 — Reading of "median pool in the last closed batch holds 148 eligible rows" (section 4.5)

*Recorded 2026-12-08. Status: resolved by reproduction; descriptive only.*

The sentence does not state the population. The median over assessment profile rows, identity rows counted with a
pool of 0, reproduces 148 exactly. Other readings give 267 (non-empty pools only) and 135 (profile rows from 02:05).
The audit uses the reproducing reading and reports the others as diagnostics. No computation depends on this number.

### F4 — Timing pilot: the projection straddles the 20 h budget, and LR, not HGB or MLP, dominates (owner decision before selection)

*Recorded 2026-12-08. Status: decided by the owner 2026-12-08, option (c); executed as deviation D1 above.*

**Measurements.** The three prescribed pilots (12.2) ran on development fold 3 (87,637 fitting rows, 17,935 scored
rows) inside the Docker image. Predictions were checked for finiteness and discarded; no metric was computed. They
ran twice: run 2 after commit `0b8e64d`, which extended the 8-thread cap to SciPy's OpenBLAS and the OpenMP runtime
(run 1 had those at 10 threads under the 8-CPU quota). The timings agree to about 8 %.

| Pilot | Fit wall-clock, run 1 / run 2 | Iterations | Peak RSS, run 2 | Protocol estimate per fit |
|---|---:|---:|---:|---:|
| LR `D`, `C_lr` = 10, lbfgs (341 columns) | 162 s / 161 s | 1,345 (converged; cap 2,000) | 1.49 GB | 10–40 s |
| HGB `D`, lr 0.03, 31 leaves, `min_samples_leaf` 50, 1,500 iterations, staged scoring | 65 s / 71 s | 1,500 | 1.50 GB | 40–250 s |
| MLP `D` (128, 32), dropout 0.2, lr 3·10⁻⁴, 30 epochs, 4 threads | 26 s / 26 s | 30 epochs | 1.53 GB | 30–120 s |

Also measured: one donor-map build (5 replicates) 21 s; feature store 2–3 s; decoding the cached extract 3–19 s. The
synthetic smoke's B = 2,000 bootstrap took 40 s for 3,505 assessment rows, which scales to about 0.2 h for the real
57,708 rows (an estimate, linear in rows). Hardware: Apple M1 Pro (8 performance + 2 efficiency cores, 16 GB); Docker
Desktop VM linux/aarch64 with 10 vCPUs and 7.9 GB; container `--cpus 8`; BLAS and OpenMP pools at 8 threads;
PyTorch at 4 intra-op threads. Thirteen unrelated, idle containers shared the VM (together under 0.1 CPU and about
0.9 GB, measured once afterwards). Peak memory stays below the 4 GB the protocol expected.

**Projection of the remaining 589 fits** (12.1 counts; fits scaled by fitting rows relative to fold 3: the three
development folds sum to 2.41 × fold 3, the six windows to 10.17 ×):

| Reading of "extrapolate with the counts above" | Hours | Fallback steps to reach ≤ 20 h | With the 0.2 h evaluation estimate |
|---|---:|---|---|
| Literal: per-family pilot time × fit count, no scaling | 19.95 | none | step 1 |
| Upper bound (implemented): every LR fit costs the LR-`D`, `C_lr` = 10 pilot, every HGB fit the 1,500-iteration pilot, row-scaled | 26.84 | 1–4 (19.98 h) | 1–5 (19.8 h) |
| Scaled estimate: also by model-matrix width and HGB iterations | 12.06 | none | none |

Upper-bound breakdown: LR 23.9 h (89 %; the 154 sensitivity refits alone 11.7 h), HGB 2.3 h, MLP 0.6 h. Fallback
ladder on the upper bound: step 1 (drop S-W, S-HOT) 21.37 h; step 2 (MLP (64) only) 21.16 h; step 3 (drop MLP)
20.73 h; step 4 (HGB lr 0.1 only) 19.98 h; step 5 (drop HGB `C`) 19.59 h; step 6 (`Dsh` replicates 5 → 3) 18.46 h.

**Why it matters.** The fallback order was written when HGB and MLP were expected to dominate. Measured, the LR pilot
is four times its estimate and dominates the projection, while steps 2–4 remove the MLP family and half the HGB grid to
save 1.4 h. The uncertainty in the LR projection is several hours: the upper bound charges every LR fit (including `S`
with 8 columns and `C_lr` = 0.01) at the cost of the widest, least-regularized one. The protocol does not say which
projection decides; choosing the upper bound was an implementation reading. A slow lbfgs at `C_lr` = 10 is consistent
with the heavy-tailed inputs of F1, but that is untested.

**Options.**
(a) Apply the fallback to the upper bound now: steps 1–4, or 1–5 if the evaluation estimate counts. Track S becomes LR
vs HGB with half the grid; the primary comparison is untouched.
(b) Use the literal reading: no step, or step 1 (drop S-W and S-HOT) if the evaluation estimate counts.
(c) Recommended: decide on measured LR times. Track P (LR) selection runs first (section 14, step 11), and no
fallback step changes it. Before swap replicates and HGB selection, re-project the remaining stages from the logged
wall-clock of its 99 fits, without looking at any metric. Apply the fallback order in its prescribed sequence if the
projection still exceeds 20 h. This adds one timing-only decision point.
(d) Raise the budget. Wall-clock is local and cloud spend stays USD 0; the upper bound is about 27 h, or two
overnight runs.

### F5 — Assessment: extreme LR predictions on two unseen articles (the F1 risk, observed)

*Recorded 2026-12-09, after evaluation. Status: decided by the owner 2026-12-09, options (a) and (c): the registered
results on all eligible rows stay the headline; F5 is disclosed; the exclusion below is reported as a post-hoc,
zero-refit diagnostic with point estimates only. Option (b), the clipping experiment, is not run in this study.*

**Finding.** A small share of the assessment rows receives a logit above +5 (predicted probability above 0.99 on the
sampled-data scale) from every LR arm with topic inputs (`C`, `Dm`, `Dc`, `D`). These rows all belong to two unseen
articles, so their exact count is withheld here under the P1 cell rule (fewer than 3 articles; artifact contract 6).
On the development folds the same LR arms give logits above +5 to fewer than 0.1 % of rows, all from one article
(count withheld under the same rule); arms without topic inputs (`S`, `A`, `B`) and HGB give none. MLP `D` also
produces extreme predictions, but they are not confined to the two articles: in each of its three seeds 2–3 % of the
assessment rows get a logit above +5, spread over 5–12 articles (2.3–2.9 % above 0.99 on the sampled-data scale, over
6–13 articles; `results/prediction-extremes-v1.0.csv`). This is the extrapolation that F1 described: standardized
topic weights of new articles far outside the fitting range, extrapolated linearly.

*Corrections of 2026-12-09 (disclosure review).* The first version of this finding said that MLP `D`'s extreme rows
also belonged to the two articles; a check by article shows they do not. Its development-fold share counted logits
beyond ±5 in both directions; the share above +5 is the one now given, as a bound. The two articles' click rate is not
correspondingly extreme. Consequence: the population calibration of those LR arms is poor (calibration slope 0.07–0.11
against 0.81 for `S` and 0.91 for the HGB winner; log loss 0.35–0.39 against 0.14–0.15). `C − B` is also negative
(−0.028), but these articles do not explain it: without them its post-hoc point estimate is −0.027 (unseen −0.028
against the registered −0.033; F5 exclusion rows of `results/sensitivity-v1.0.csv`).

*Correction of 2026-12-09 (found while writing up the results).* The text above had listed the negative `C − B` among the
consequences of F5. The F5 exclusion rows, computed in the sensitivity run, show that the two articles move `C − B` by
less than 0.001 on all rows, so the attribution was wrong. No estimate changes.

**Effect on the registered contrasts (exploratory, decides nothing).** The extreme rows of `D` and `Dm` largely
coincide, so Δ_cos and Δ_pers compare like with like on them. Recomputed without the two articles' rows (point estimates, no
interval): Δ_cos +0.0243 (registered +0.0225), unseen +0.0474 (+0.0392); Δ_pers +0.0474 (+0.0446), unseen +0.0792
(+0.0669). The headline does not depend on these articles; they lower the contrasts slightly. The sensitivity run
(`20261209T005733Z-4f19dc5-sensitivity`) reproduces these point estimates. The articles excluded are those holding a
logit above +5 under an LR arm with topic inputs (MLP `D` plays no part in the selection).

**Disclosure review (2026-12-09).** Two exported values would have let a reader estimate the withheld count of
extreme rows. With the published total weight and the 5 % retention, the Brier gap between `Dm`, `Dc` or `D` and an arm
without extremes estimates the number of extreme negatives to within about 8 %. With its weight, the mean prediction of
those arms' top calibration decile estimates the extreme rows to within about a fifth. Both are withheld in the
aggregate tables: the Brier score of the arms whose extremes cell is suppressed, and the mean prediction of every
calibration bin of those arms that reaches 0.83 on the population scale. The outermost bin edges are withheld
for every arm, because each is a single prediction (the LR maxima belong to the two articles). Log loss, calibration
slope and intercept stay, because none of them can be inverted to a count without row-level predictions. Details and
the routes tested: [`disclosure-review.md`](disclosure-review.md).

**Options considered** (decided as above). (a) Report the registered results with this finding disclosed (default; nothing reruns). (b) Add the F1
clip (±5 on standardized LR/MLP inputs) as a labeled exploratory sensitivity analysis beside, never replacing, the
registered result (window refits only, about 1.5 h). (c) Report the zero-fit exclusion above as an exploratory
diagnostic. Any of these after seeing assessment results is post hoc and must be labeled so.

