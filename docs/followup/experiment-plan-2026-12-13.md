# Exploratory follow-up plan: popularity horizons, topical interactions and an interaction-aware network

*Written 2026-12-13, before any follow-up model was scored. Working document, published with the code. Exploratory, on previously
explored development data only. Not part of protocol-v1, not a new independent test and not a retrospective
preregistration.* Machine-readable configuration: [`configs/followup_2026-12.yaml`](../../configs/followup_2026-12.yaml).
Changes after this date go into the change log at the end, with date and reason, before re-running.

## 1. Question

Can time-aware popularity features, explicit reader–article topical interactions or an interaction-aware
feed-forward network improve within-window click ranking over competitive gradient-boosting (HGB) and plain network
(MLP) baselines on these data? What do results across time, random seeds and training sizes say about the value of
more network capacity?

The registered study (protocol-v1, tag `protocol-v1`) is unchanged. Its locked estimates, outputs and run directories
are not touched. Its assessment windows (b9–b14, 18:00–06:00 UTC) are not used in any way.

## 2. Data boundary

| Rule | Implementation |
|---|---|
| Development rows only | `apc.followup.devdata.load_development` streams the time-sorted extract, decodes only the view time of each record first, and stops at the first record with view time ≥ 2018-11-01T18:00:00Z (start of b9). That record's other fields are never decoded and later records are never read. The decoded cache holds only rows before the cutoff. In this repository the same rule reads the public input layout apc-input/1: view times are read in chunks up to the first view at or after the cutoff, and every other column only for the rows before it (see the change log). |
| No full-label path | The follow-up package never calls `apc.data.load_dataset` or `decode_extract` and never reads the protocol's decoded cache (test `test_followup_package_never_calls_the_full_loader`). |
| Block and boundary second | Every follow-up table passes `assert_development_only` (no view time ≥ cutoff, no block ≥ 9). A view at exactly 18:00:00 belongs to b9 and is excluded together with its exact duplicate fetched by b8. |
| Feature aggregation | Every follow-up feature is computed on the development table only. Synthetic tests show that development-row features are identical whether computed on the full or the restricted table, and unchanged when assessment labels are flipped. |
| V3 lock | V3 (b8) can be scored only by the `evaluate` stage, after `frozen.json` exists; a marker file refuses a second V3 scoring of the same frozen selection. |
| Remaining lookahead | b8 labels and the collector's eligibility of b8 rows were settled with clicks up to 18:05:00 (batch closing time). This is part of the original data and of the original V3 and is not removed. Article vectors and reader profiles come from a cache built months later (U13). No isolation from all later events is claimed. |

## 3. Audit of the extract and of earlier claims

From the restricted decode (audit stage; development rows only) and the protocol's measured facts:

| Claim | Evidence | Status |
|---|---|---|
| No reader, article or visit identifiers | The records store 17 fields: view time, label, slot, last/first click time, mean click age, created, published, updated, lifetime, hotness, section, history length, 7 tag ids, article vector and two profile vectors | Confirmed for the extract. The article key used for clustering, popularity and slicing is **reconstructed** from (created, published); it is not a stored identifier. Cache B holds a 10-character article id per record, which the study never joins or uses |
| No candidate lists or click timestamps of the labelled click | Not among the stored fields; one row is one impression | Confirmed |
| No ordered click history | Two 100-dimensional profile vectors (older, recent) and three click-time summaries per row | Confirmed |
| "Articles appear only as LDA vectors" (earlier chat answer) | Articles also carry section, 7 tag ids, created/published/updated and cache-time hotness/lifetime | **Imprecise.** Tags are excluded by the protocol (quasi-identifiers); hotness/lifetime are excluded (U7). Within the protocol's feature sets, article content is the 100-topic LDA vector plus section and publication age |
| No article text | Neither the extract nor cache B stores text; cache B stores body and title LDA vectors (100 each). The author's earlier research workspace has the LDA model and dictionary, but no article corpus | Confirmed. Pretrained text features are **deferred**: no permitted, time-valid local text exists |
| "No gain from 0.2 M to 36.5 M parameters; most networks peaked within 1–3 epochs" (earlier chat answer) | Re-run report [H]: m5 (212 k parameters) and m9 (36.5 M) differ by −0.013 to +0.024 AUC (article intervals); best epochs 1–3 for most networks; different split (row-index 70/10/20), class weights, test rows inside the later assessment region | **Overstated.** Correct reading: no resolved difference in a different, older setup; not evidence that capacity cannot help |
| "Effective sample size closer to 383 articles and 30 hours" (earlier chat answer) | 383 reconstructed article keys in the whole extract, 321 in the development rows; 30 hours | **Not a calculated effective sample size.** Article count and duration limit generalization and interval width; no effective sample size was computed |
| Development scores of protocol-v1 | Pooled V1–V3 sAUC: HGB D 0.7212, MLP D 0.7013, LR D 0.6821 | Context only. They include V3, so no hyperparameter selected with them is imported (section 5) |
| Development rows | 129,576 records before the cutoff, 129,521 after removing 55 exact duplicates; blocks b0–b8 | Measured by the restricted decoder |
| Sampling | Unclicked impressions retained at 5 %; late clicks (after 5 min, before the batch closed) excluded by the collector | Unchanged: AUC is unaffected by the random draw; probability metrics use the protocol's prior correction |

## 4. Folds

Protocol-v1 fold specifications and fitting rule R1 (closed-batch admission, one gap block) at every origin:

| Role | Origin | Fitting blocks | Gap | Scored block |
|---|---|---|---|---|
| Tuning V1 | 12:00 | b1–b4 | b5 | b6 |
| Tuning V2 | 14:00 | b1–b5 | b6 | b7 |
| Evaluation V3 | 16:00 | b1–b6 | b7 | b8, scored once |

V3 is kept out of early stopping, calibration, preprocessing, feature choices and debugging. It is a previously
explored later development window: the protocol-v1 selection used it, and the earlier analyses fitted on it.

## 5. Features, families and grids

Feature sets (protocol groups unchanged; arm D is byte-identical to the registered D inputs):

| Set | Content |
|---|---|
| `D` | Registered full set: slot, context, popularity, article topic, reader activity, profile shape, two cosines, two profile vectors |
| `DP` | D + `pop_clk10`, `pop_clk30` (log1p of resolved clicks of the article in the last 10 and 30 min, lagged 300 s as R5) + `pop_trend` = n10/10 − (n30 − n10)/20 clicks per minute. Simultaneous with the registered 60-min count (the earlier S-W30 check replaced it). Positives only: no denominator from impressions of an open batch |
| `DI` | D + element-wise products article × older profile and article × recent profile (2 × 100), missing when the profile is missing |
| `DPI` | D + both |

Families (all unweighted, log loss on the sample scale, deterministic):

| Family | Feature sets | Grid (selection on V1 + V2) |
|---|---|---|
| LR (L2) | D | C ∈ {0.01, 0.1, 1, 10} (protocol) |
| HGB | D, DP, DI, DPI | Protocol grid: 8 configurations × iteration checkpoints |
| MLP (plain) | D, DPI | Protocol grid: hidden {(64), (128, 32)} × lr {3e-4, 1e-3} × dropout {0, 0.2}, 30 epochs, checkpoints {1, 2, 3, 5, 8, 12, 20, 30}, seeds {101, 202, 303} |
| Interaction network (IANet) | DP | Separate bias-free projections of the article vector and each profile into a shared k-dimensional space; products article × profile (masked by availability); head on [context, projections, products]. k ∈ {16, 32} × head {(64), (64, 32)} × lr {1e-3, 3e-4}; dropout 0.2, weight decay 1e-5, Adam, batch 512, 20 epochs, checkpoints {1, 2, 3, 5, 8, 12, 20}, seeds {101, 202, 303} |

IANet sees the same raw inputs as `DP`; its learned products are functions of those inputs, so it is matched in
information to `DPI`. Preprocessing (standardization, section pooling, category maps) is fitted on each origin's
fitting rows only. Epoch and iteration checkpoints are hyperparameters chosen on V1 + V2, as in the protocol; no
separate early-stopping block exists.

Fixed variants, defined now and frozen with the selection, never used to choose anything:

* `ianet_wide`: the selected IANet with k and every head width × 4 (controlled capacity comparison).
* `ianet_clip`: the selected IANet with standardized inputs clipped to [−5, 5] after fold-local scaling (motivated by
  F5, the extreme predictions of topic-input models on unseen articles).

## 6. Selection, comparisons and uncertainty

* **Objective:** pooled pair-weighted sAUC over V1 and V2 (strata b6, b7); networks use the mean over the three seeds
  of the per-seed pooled sAUC.
* **Rule:** cheapest candidate within 0.002 of the best, separately per family and feature set (protocol complexity
  order; IANet: smaller k, fewer head layers, lr 1e-3 before 3e-4, fewer epochs). Exact ties go to the earlier
  candidate. Hyperparameters selected by protocol-v1 (which used V3) are not imported.
* **Freeze:** `frozen.json` with a SHA-256, written before any variant or V3 fit.
* **Primary exploratory comparison on V3:** selected IANet (mean of per-seed sAUC) minus selected HGB D.
* **Fixed secondary contrasts on V3:** HGB DP − HGB D, HGB DI − HGB D, HGB DPI − HGB D (feature gains under HGB);
  IANet − HGB DPI and IANet − MLP DPI (architecture at matched information); MLP D − HGB D; MLP DPI − MLP D;
  IANet wide − IANet (capacity); IANet clip − IANet (F5 variant); LR D − HGB D.
* **Uncertainty:** paired article-cluster bootstrap on V3, B = 2,000, seed 20261213, one common resample for all
  models; networks enter as the mean of per-seed sAUC. Per-seed contrasts are reported separately (seed variation);
  the bootstrap interval is sampling uncertainty over articles. Cluster support and invalid draws are reported.
  V3 is one 2-hour window: its sAUC is a single-window AUC, so the interval covers article sampling within that
  window, not day-to-day or window-to-window variation.
* **Reading:** intervals are described with the protocol's seven wording cases and the 0.005 research threshold as
  context only. No equivalence claim from an inconclusive interval. Tuning (V1, V2) and evaluation (V3) results are
  reported separately. No new development score is compared with the registered assessment score 0.718.
* **Multiplicity:** one primary comparison; ten fixed secondary contrasts reported with intervals, without adjusted
  claims.

## 7. Other outputs

* Calibration on the population scale (prior correction σ(logit p − ln 20)), log loss, calibration intercept and
  slope; extreme predictions (p > 0.99) on the sample scale, with their article spread.
* Unseen-article slice on V3 only if it has at least 30 articles and 500 positives (protocol rule 3); otherwise the
  support is reported and the slice is not.
* Learning curve (descriptive, V1 and V2 only): the frozen HGB D, MLP D and IANet refitted on the most recent 1, 2, 3
  and all fitting blocks of each fold. Fewer blocks means both fewer rows and a shorter, more recent history, so size
  and time coverage are confounded. No extrapolation to the number of rows that would make any model win.
* Disclosure: aggregate tables only, under the P1 rule (cells with < 10 positives, < 10 negatives or < 3 articles
  suppressed; no article keys; no counts finer than a 2-hour block); extreme-prediction cells and Brier withheld when
  the extremes come from fewer than 3 articles.

## 8. Compute and stopping rules

* Docker image `apc:protocol-v1` (linux/arm64, `requirements.lock`), `--network none`, 8 CPUs, 8 BLAS threads, 4 torch
  threads; additional budget 6 wall-clock hours, no paid compute.
* Order: audit → reconstruction check → timing pilot → tuning → freeze → variants (V1, V2) → learning curve → V3 once
  → analysis.
* The pilot measures time only. If the projected total exceeds the budget, work is cut in this order: learning curve,
  `ianet_clip`, `ianet_wide`, MLP DPI. Cuts are logged here.
* Exhaustive grids only; no adaptive search; failed configurations are excluded and logged, never retried with
  tweaks; nothing is re-run or re-selected after V3 has been scored.

## 9. Reconstruction check

Before tuning, the registered LR D (four C values), HGB D (selected configuration, every checkpoint) and MLP D
(selected configuration, three seeds) are refitted on V1 and V2 from the restricted table. Their predictions are
compared with the stored protocol-v1 development fits of the same rows; V3 is not compared.

## 10. Hashes and seeds (filled in when the plan was written)

| Item | Value |
|---|---|
| Extract SHA-256 | `0db68db806373be303ffa9e080f9b3c75deb4d287516baa76c119dbd402045bd` (equals the protocol-v1 manifests) |
| Development table SHA-256 (deduplicated, before 18:00:00) | `5f5447eb6d2a5b3d35277d4ed231e4b9d7fdce0531d085dc1cd6add5a738de39` |
| Follow-up configuration SHA-256 | `0abbbc0a043cfa0c45b08d39e7559699d9ff171a47f17c21c788bddd3a91b197` |
| Seeds | HGB `random_state` 0; networks {101, 202, 303}; bootstrap 20261213 |

## Change log

| Date | Change | Reason | Affected results |
|---|---|---|---|
| 2026-12-13 | Plan written | — | — |
| 2026-12-13 | Reconstruction check done (run `20261213T072640Z-4f19dc5-followup-reconstruct`): all 16 registered development fits on V1 and V2 (LR D at four C, HGB D selected configuration at every checkpoint, MLP D selected configuration with three seeds) reproduce the stored protocol-v1 predictions exactly (maximum absolute difference 0); the follow-up training loop equals the protocol's network loop | — | None (no follow-up score yet) |
| 2026-12-13 | Timing pilot (run `…-followup-pilot`, fold-2 fitting set, no metric computed): largest fits LR D 147 s, HGB D 63 s, HGB DPI 136 s, MLP D 24 s, MLP DPI 25 s, IANet 18 s, IANet wide 53 s. Projected remaining compute about 2.5 h of the 6 h budget | No cut needed | None |
| 2026-12-13 | Tuning on V1 and V2 done and frozen (run `20261213T074938Z-4f19dc5-followup-tune`, 4,556 s; `frozen.json` SHA-256 prefix `52b8f985a76bc620`; 10 models including the two variants), before any V3 fit. HGB DI selected the last checkpoint of the protocol grid (1,500 iterations at learning rate 0.03): flagged cap-bound, not extended, because the grid is frozen | — | Reported with the HGB DI result |
| 2026-12-13 | Learning curve on V1 and V2 (run `20261213T090550Z-4f19dc5-followup-curve`, 156 s), then V3 scored once (run `20261213T090829Z-4f19dc5-followup-evaluate`, 213 s; marker `v3-evaluated.json` written in the tune run before any V3 fit), then analysis (run `20261213T091206Z-4f19dc5-followup-analyse`, 40 s; B = 2000, 0 invalid draws) | — | Results in the review draft |
| 2026-12-13 | Not done, by rule: no comparison of the V3 predictions with the protocol-v1 V3 outputs (that would use V3 for debugging); the reconstruction check covers V1 and V2 only | — | Stated in the report |
| 2026-12-13 | Report presentation after the V3 score, with no change to any model, metric or contrast: the draft's aggregate tables moved from `data/` to `tables/` (the repository ignores every `data/` folder); figure labels and table widths adjusted | — | None |
| 2026-12-13 | Published in the public repository after the runs, with no change to any model, metric, contrast or number. The development-only loader was rewritten for the public input layout apc-input/1 (the runs read the original extract, which is not published); the decoded cache is dropped. Check: development rows rebuilt from the runs' decoded development cache into an apc-input/1 folder and loaded with the new loader give the same table (129,521 rows after removing the same 55 duplicates; development-table SHA-256 equal to the audit run's). The follow-up code hash recorded in the runs refers to the private version. The review draft moved to `report/exploratory-followup/` and inputs the v1.0 report sources in `report/` instead of copies | Public release of the follow-up | None |

## Run log

| Run | Stage | Wall time | Status |
|---|---|---|---|
| `20261213T072553Z-4f19dc5-followup-audit` | audit (schema, boundary, support) | 19 s | ok |
| `20261213T072620Z-4f19dc5-followup-reconstruct` | reconstruct | 5 s | failed: the protocol-v1 LR fits live in the P-tuning run, which was not mounted; the wrapper was changed to mount only the two `fits/` folders |
| `20261213T072640Z-4f19dc5-followup-reconstruct` | reconstruct | 878 s | ok, 16 of 16 identical |
| `20261213T074130Z-4f19dc5-followup-pilot` | timing pilot | 470 s | ok |
| `20261213T074938Z-4f19dc5-followup-tune` | tuning on V1 and V2, freeze, variants | 4,556 s | ok |
| `20261213T090550Z-4f19dc5-followup-curve` | learning curve (V1, V2) | 156 s | ok |
| `20261213T090829Z-4f19dc5-followup-evaluate` | V3 once | 213 s | ok |
| `20261213T091206Z-4f19dc5-followup-analyse` | bootstrap and metrics | 40 s | ok |

Total about 6,340 s (1.8 h) of local Docker compute (8 CPUs, no network), within the 6 h budget; no paid compute.
Skipped work: none of the planned stages; text features deferred in the plan (no time-valid text survives).
