# Methods: incremental predictive value of reader–article cosine similarity

| | |
|---|---|
| Document | **Abridged public derivative** of the experimental protocol frozen as `protocol-v1` (commit `4f19dc557cb6` of the author's private research repository, accepted on 2026-12-08 before any model of this study was fitted). It is not the frozen text and is not byte-identical to it. Its own SHA-256 is recorded in `src/apc/manifest.py` and [`provenance.md`](provenance.md) |
| What differs from the frozen text | Kept as frozen: section numbers, rules, constants, arms, folds, metrics, tests and interpretation rules. Omitted: file locations in the private workspace, internals of the original collection query, results of earlier models on this extract, a second file that this study does not use, administrative planning (cost, publication logistics) and the review checklist. Sentences that referred to omitted material were shortened or reworded; omitted sections keep their number and heading with a one-line note. No analysis rule was added or changed |
| Scope | Model and hyperparameter selection, and estimation of the incremental predictive value of reader features, on the surviving 2018 extract. This is a **protocol-locked re-analysis of previously explored data** (13.1) |
| Changes after the freeze | Recorded in [`deviations.md`](deviations.md) |
| Companion | [`artifact-contract.md`](artifact-contract.md): entry points, reproducibility identifiers, figures, data manifest; [`input-schema.md`](input-schema.md): the input layout this repository reads |

Evidence labels used throughout:
**[M]** measured from local files while the design was written (aggregate-only checks; the implementation must
reproduce every [M] number in its data audit), **[H]** reported by earlier analyses of this extract and not
re-verified, **[P]** proposal or design choice made here, **[U]** unresolved; each [U] item has a read-only check and a
fallback in section 2.4.

---

## 1. Research question and estimand

### 1.1 Question

Given that a logged-in reader was shown an Aftenposten article teaser (described by the original author as a
front-page teaser [U12]), how much incremental five-minute click discrimination do the two explicit reader–article cosine
similarities provide beyond editorial context, recent popularity, article content, reader activity and profile shape?
How much do all available reader features add together? Do the answers hold for articles unseen during fitting?

### 1.2 Unit, label and population

| Item | Definition |
|---|---|
| Unit | One logged teaser-view event (`View` of a `UIElement` carrying a position) by a logged-in reader, for one article, at second `t` (UTC) [M: collection code]. The original author describes these as front-page teasers; the collection query does not restrict the page [U12] |
| Label `y` | 1 if the reader's **earliest** `Article` or `SalesPoster` view of that article within the fetched range falls in `[t, t + 300 s]`; 0 if the reader has no view of the article in the fetched range `[batch_start − 10 days, batch_end + 300 s]` [M: code] |
| `SalesPoster` | The subscription poster shown in place of a locked article. A label of 1 therefore means "opened the article page **or** hit its paywall", i.e. click intent, not a completed read [M: code; event semantics from naming, not from a tracking spec] |
| Dropped by collection (never labelled) | (0) article IDs of 11 or more characters, for views and for clicks; (1) earliest view of the article before `t` (already opened in the lookback); (2) earliest view more than 300 s after `t` but no later than `batch_end + 300 s`; (3) article missing from the article cache; (4) article `updated` after `t`; (5) 95 % of negatives, at random [M: code] |
| Sampling | Positives kept with probability 1; negatives with probability 0.05, an independent unseeded Bernoulli draw per row [M: code] |
| Target population | Eligible teaser views: logged-in readers, Aftenposten front page [U12], article in cache B, article not edited after the view, article not opened by that reader in the lookback, article not opened by that reader between `t + 300 s` and `batch_end + 300 s`. Assessment population: such views in 2018-11-01 18:00:00 – 2018-11-02 06:00:00 UTC [P]. Rules (2) and (4) depend on events after `t` (section 3.4) |

The model predicts a click **conditional on logged exposure at the logged slot**. Section 1.5 lists what this does not
support.

### 1.3 Primary estimand

Let the assessment rows be grouped into strata `s` = the six 2-hour blocks b9 … b14 (section 5). For a pipeline `M` that
assigns score `f_M(i)` to row `i` (each row scored once, by the model refitted at its block's origin), the
**window-stratified ROC AUC** is

```
             Σ_s Σ_{i∈P_s} Σ_{j∈N_s} ( 1[f_M(i) > f_M(j)] + ½·1[f_M(i) = f_M(j)] )
sAUC(M)  =  ─────────────────────────────────────────────────────────────────────
                              Σ_s |P_s| · |N_s|
```

where `P_s`, `N_s` are the positive and negative rows of stratum `s`. Equivalently `sAUC(M) = Σ_s π_s·AUC_s(M)` with
pair weights `π_s = |P_s||N_s| / Σ_s' |P_s'||N_s'|`. Because `π_s` depends only on labels, the difference of two
pipelines' `sAUC` equals the pair-weighted mean of their per-window AUC differences exactly.

**Primary estimand (Δ_cos)**, with the prespecified L2 logistic regression for both arms, each tuned separately on the
development folds (7.1) and compared on the same impressions:

```
Δ_cos = sAUC(Dc) − sAUC(Dm)
```

`Dm` contains editorial context, past-only popularity, the article topic vector, reader activity (profile availability,
history length, recency, click ages) and the shape of the reader's own profiles. `Dc` adds exactly two inputs: the
cosine similarity between the article vector and the reader's older profile, and between the article vector and the
reader's recent profile (section 4.2, field 15).

Reading: Δ_cos is the **predictive value of these two cosine features under this model and this protocol**: the
incremental click discrimination that L2 logistic regression obtains from them, on eligible views of one evening and
night, with point-in-time inputs and closed-batch fitting sets. It is not a causal effect of topical alignment on
clicking, and it is not a property of personalization in general.

**Key secondary estimand (Δ_pers)**, same family and rows: `Δ_pers = sAUC(D) − sAUC(C)`, the total predictive value of
the available reader information (activity, profile shape, cosines and raw profile vectors together). Because `sAUC`
differences add, `Δ_pers = Δ_meta + Δ_cos + Δ_prof` exactly (1.4).

Both are reported for all eligible assessment impressions and, where the slice is supported (10, rule 3), for impressions
of articles unseen during fitting.

The 5 % negative retention is an independent random draw, so it does not change the AUC of a fixed scoring rule: on
that point the extract estimates the AUC over all eligible views. This invariance covers only the random draw. It does
not cover the collector's eligibility rules (2) and (4), which depend on later events and define the population on
which AUC and both contrasts are measured (section 3.4).

### 1.4 Secondary, diagnostic and exploratory estimands

All use the same assessment rows and the paired bootstrap of section 9. Only Δ_cos is a primary claim.

| Name | Definition (LR unless stated) | Role |
|---|---|---|
| Δ_pers | `sAUC(D) − sAUC(C)`: total value of available reader information | Key secondary |
| Δ_cos,swap | `sAUC(Dc) − mean_r sAUC(Dc_sh,r)`: cosines from the row's own profile vs from an eligible earlier profile, equal dimension | Secondary robustness (4.5) |
| Δ_swap | `sAUC(D) − mean_r sAUC(Dsh_r)`: the same swap for all profile-derived inputs | Secondary robustness (4.5) |
| Δ_meta | `sAUC(Dm) − sAUC(C)`: reader activity and profile shape | Secondary (decomposition) |
| Δ_prof | `sAUC(D) − sAUC(Dc)`: raw profile vectors beyond the cosines | Secondary (decomposition) |
| Δ_ctx, Δ_pop, Δ_content | `A − S`, `B − A`, `C − B` | Secondary |
| Δ_cos^HGB, Δ_pers^HGB | Same contrasts with gradient boosting | Secondary (family robustness) |
| Seen / unseen | Δ_cos and Δ_pers within rows whose article was / was not in the fitting set of their origin | Secondary (question part 3) |
| Δ_cap | `mean_r sAUC(Dsh_r) − sAUC(Dm)`: swapped profiles of the same dimension, no own pairing | Diagnostic |
| Δ_rel | `sAUC(D)` minus the mean over replicates of `sAUC` of the same fitted `D` scored on assessment rows carrying swapped profiles | Diagnostic (reliance) |
| Δ_unseen − Δ_seen | Difference of slice estimates | Exploratory |
| Best pipeline | Performance of the Track S winner (section 7.4) | Descriptive |
| Sensitivity runs | Section 12.3 | Exploratory |

### 1.5 What the extract supports and what it does not

Supported: discrimination and calibration of `P(y = 1 | features, logged exposure at logged slot)` for eligible views in
a 30-hour window, and paired differences between pipelines on the same views.

Not supported, and not claimed:

* **Causal effects of features.** Δ_cos and Δ_pers are predictive increments under one model family and protocol.
* **Causal slot effects.** Slots were assigned by editors, so slot is confounded with article appeal; there is no
  randomized exposure. The slot coefficient is a predictive adjustment.
* **Counterfactual homepage click uplift.** Re-ordering the page changes which teasers are viewed at all (impressions
  appear to be logged only when a teaser scrolls into view [H: inferred from counts in earlier descriptive analyses]).
  An uplift claim needs an online experiment or logged randomization.
* **Session ranking metrics** (Recall@K, nDCG, MRR, "share of clicks captured"). These need complete candidate lists per
  visit and visit identifiers. The extract has neither: no reader or visit IDs, no candidate lists, and 95 % of
  non-clicked views were discarded at random [M]. Per-hour article pools rebuilt from sampled rows would rank articles
  the reader may never have seen.
* **Business impact.** The 0.005 AUC threshold (section 10) is a research threshold; its effect on clicks or revenue is
  unknown.

A ranking demonstration needs recorded candidate lists and belongs to a separate experiment.

---

## 2. Evidence base

### 2.1 Files and provenance

| Item | Status |
|---|---|
| Labelled extract | One file of logged teaser views with labels and features (312 MB), the only surviving labelled data [M]. Private; not part of this repository |
| Article cache B | The later snapshot of article records (section, timestamps, topic vectors) from which every extract row was built (187,314 / 187,314 exact matches; an older snapshot, cache A, matches none) [M]. Private |
| Topic model | The pretrained LDA model whose 100-topic vectors appear in the extract; loaded but never trained in any surviving code [M]; corpus and dates unknown [U6]. Private |
| Collection code | The code that produced the extract; basis of sections 1.2 and 3.2 [M]. Consulted privately, not reproduced |

The implementation records SHA-256 checksums of the input files in every run manifest (artifact contract, section 4).

### 2.2 Measured facts about the extract [M]

| Property | Value |
|---|---|
| Rows, positives | 187,314; 78,208 (41.75 %) |
| Time range | 2018-11-01 00:00 (first row within the first minute) → 2018-11-02 06:00:00 UTC (Thursday 01:00 → Friday 07:00 Oslo time, CET = UTC+1), sorted by time |
| Batches | Collected in 2-hour batches aligned to even UTC hours; 15 batches cover the extract. A batch fetches views with `BETWEEN batch_start AND batch_end` (inclusive at both ends) and clicks from `batch_start − 864,000 s` through `batch_end + 300 s` (inclusive) [M: code] |
| Collector filter | A row is skipped if its earliest fetched click on the article is before `t` or more than 300 s after `t`; rows with no fetched click are negatives, kept with probability 0.05 [M: code] |
| Volume profile | ≤ 1,650 rows per hour 00:00–05:00 on both nights; 7,000–11,700 rows per hour 05:00–23:00 |
| Tied timestamps | 72,143 distinct seconds; 164,535 rows share a second with another row; up to 15 rows per second |
| Boundary seconds | 56 rows sit exactly on a batch boundary and could have been fetched by either neighbouring batch |
| Exact duplicates | 84 groups (169 rows) identical on time, article, slot, click times, history length and label; 14 of these groups sit on a batch-boundary second (`BETWEEN` is inclusive at both ends) |
| Article key | `(created, published)` gives 383 keys; adding tags, `updated`, section or the article vector splits none of them |
| Article IDs, reader IDs, visit IDs, candidate lists, click timestamps | **Not stored** in the extract |
| Article age at view | `t − published` ≥ 0 for every row (min 0.0 h, median 7.2 h, p99 87 h) |
| `updated` | ≤ `t` for every row (collection filter); `published > updated` for 14,422 rows |
| Sections | 15 distinct cache-B section ids; six have at most 5 articles, two of them only 3 and 6 rows |
| Slot | `article_position` 0–121; missing (−1) for 11,118 rows (click rate 0.353 vs 0.422 when present) |
| History availability | Both profiles 170,436 (rate 0.428); older only 4,786 (0.275); recent only 9,362 (0.353); clicks but no profile 793 (0.246); no history click 1,937 (0.232) |
| `history_length` artefact | Equals 2 for all 1,937 rows without history; it counts distinct article IDs **plus one empty-string token per non-empty other bucket** (section 4.4) |
| Click-time fields | `last_click_date`, `first_click_date` are absolute UNIX times of the last and first click in the 10 days before `t` (the window slides with `t`); `avg_click_date` is the mean of distinct click **ages** in seconds (1 – 863,905), not a date |
| Same-second history | `t − last_click_date` ≥ 1 s for every row with history (no same-second click can leak) |
| Hotness, lifetime | Hotness ∈ {10, …, 80}; lifetime ∈ {20, 40, 60}: cache values read at cache-build time (cache B contains articles created up to 2019-06-30) |
| Within-batch prevalence | Positive rate 0.4139 in the first hour of a batch vs 0.4209 in the second (pooled, not adjusted for time of day) |
| Absolute-time drift | Absolute click timestamps standardized on the first 70 % of rows (time order) have standard deviation 2.40 in the last 20 % of rows vs 0.98 in the first 70 % [M] |

### 2.3 Earlier analyses [H]

Earlier analyses of this extract (models fitted in 2019 and a re-run of them in 2026) are outside this document and
this release. None of their numbers is used as a prior, baseline or decision input. What matters here is that they
used every row of the extract, including the assessment blocks of this design (13.1).

### 2.4 Unresolved assumptions: read-only check and fallback

| ID | Assumption | Read-only check | Fallback if unconfirmed |
|---|---|---|---|
| U1 | A teaser view is logged when the teaser enters the viewport | None in the extract; the slot-reach decay is consistent with it [H] | Describe rows as "logged teaser views"; all claims conditional on logging |
| U2 | Negative retention is independent of features given `y = 0` | Code shows a per-row unseeded Bernoulli(0.05) after all other filters [M]; implementation checks that feature means of retained negatives do not trend within batches beyond time-of-day variation | The random draw does not change AUC; population-scale probability metrics are labelled "under independent retention". This covers the random draw only, not the eligibility rules (3.4) |
| U3 | Cache-B fields (section, published, vectors) equal their values at view time | No row has `t < published` [M]; the **target** article's vector cannot change after `t` for retained rows because rows with later `updated` were dropped (assumes `updated` captures every edit). History articles have no such check (U13) | Treat as stable; state the assumption |
| U4 | Cache and extract timestamps share the same clock (cache built with naive `strptime().timestamp()`, local-time interpretation) | Batch edges fall on even UTC hours and min article age is 0.0 h [M], which a ±1 h shift would contradict | Ages are log-transformed; a 1-hour shift on old articles is negligible; record as residual risk |
| U5 | `(created, published)` identifies an article | 383 keys, unchanged by adding tags, updated, section or vector [M] | Optional: recover cache-B IDs by exact match; no design change |
| U6 | LDA was fitted on text that does not post-date the extract | Load the topic model's metadata only (`num_topics`, vocabulary size, `state.numdocs`); search for the training corpus | Label topic vectors "pretrained, outcome-free, provenance unverified". They enter `C` and every later arm identically, so only `C − B` is exposed; the cosines also use them (U6 applies to Δ_cos) |
| U7 | Hotness and lifetime reflect view-time editorial settings | Not checkable (no access to the publishing system's edit history; values read at cache-build time, ≥ 8 months later; editors may raise hotness for well-performing articles) | Excluded from the main experiment; exploratory sensitivity S-HOT only |
| U8 | Number and character of views excluded for a late click (rule 2) | Not logged; the extract contains no trace of excluded views | The population excludes views followed by a click between `t + 300 s` and `batch_end + 300 s`. A deployed scorer would see them as five-minute negatives. Their exclusion can change AUC and both headline contrasts; size and direction unknown (3.4). Population base rate (~3.5 %) is an upper bound |
| U9 | `first_click_date` approximates reader identity | 26,717 distinct values among 57,122 assessment rows with history [M]. It is a proxy in both directions: two readers can share a first-click second, and one reader's value changes when the sliding 10-day window drops their earliest click | Used only for a proxy sensitivity bootstrap (section 9.3) and as one donor-eligibility condition (4.5); never exported |
| U10 | Duplicates are double-logged events, not a re-run batch (the collection loop re-queries a batch after an exception without advancing) | [M] 83 of 84 groups are positives; the 70 off-boundary groups are all positives spread over 12 blocks and across batch positions, and the file is in time order; a re-run would duplicate every positive of a contiguous stretch and break time order. Implied double-logging rate ≈ 0.09 % of events. Re-test with a full-row key that includes all vectors | Remove exact duplicates, keep first in file order, report count; the effect of double-logged negatives on `ω` is negligible at this rate |
| U11 | (Concerned a second file that this study does not use) | — | Not used; the study is designed on the extract alone |
| U12 | Rows are front-page teasers | None in the extract; positions 0–121 and the author's description are consistent with it | Describe rows as "logged teaser views with a position, described by the author as front-page teasers" |
| U13 | Profiles reflect the history articles as the reader saw them | No: the collector builds profiles from cache-B vectors of the history articles without an `updated ≤ t` check, and drops history articles missing from the cache. Profile vectors, profile flags, profile shape and the primary cosines therefore use article text and cache membership as of cache build (≥ 2019-06-30), including later edits and deletions [M: code] | Read-only aggregate check at implementation: among cache-B articles published in the 30 days before 2018-11-02 06:00 UTC, the share with `updated` after that time; and the 793 rows with history clicks but no profile [M] as a bound on cache misses. Disclosed as a point-in-time limitation of all profile-derived inputs, reported beside the headline results; direction unknown (edited live blogs could move history vectors toward follow-up stories and inflate Δ_cos) |

### 2.5 (Omitted)

This section concerned a second file that this study does not use (U11).

### 2.6 (Omitted)

This section reviewed an earlier problem definition and is not needed to apply the protocol.

## 3. Data rules and point-in-time availability

### 3.1 Data rules

1. **Source.** Read the labelled extract; join nothing else except cache-B section names (labels for tables only).
   (This repository reads the extract in the input layout of [`input-schema.md`](input-schema.md); see
   [`deviations.md`](deviations.md).)
2. **Deduplicate** exact duplicates on the full row (all fields and vectors), keeping the first occurrence in file order
   [P]. Expected about 85 removed rows [M, with a key that omits vectors]; the audit reports the exact count, split into
   boundary-second and other duplicates.
3. **Blocks.** `T0 = 2018-11-01T00:00:00Z` (UNIX 1541030400). Block `b = min(⌊(t − T0) / 7200⌋, 14)`. Block `b` is
   collection batch `b`. Block 14 is closed at its end and includes the 2 rows at exactly 2018-11-02 06:00:00 [M]. A
   row at exactly a batch boundary belongs to the later block.
4. **Warm-up.** Block b0 (2,040 rows) is never fitted or scored; it serves only as feature history. Fitting starts at
   after `DEV0 = 02:05:00`, when b0 has closed (`t > DEV0`; no row sits at exactly 02:05:00, and the 66 rows in
   02:00:00–02:04:59 are feature history only) [P, M].
5. **Sampling weights.** `ω_i = 1` if `y_i = 1`, `ω_i = 20` if `y_i = 0`. Used only in population-scale metrics, the
   closed-batch exposure and the donor draw, never as training weights (8.2).
6. **No row filtering by feature values.** Missing slot, missing profiles and missing click times stay in every arm.
7. **Identical rows across arms.** Every arm is fitted on the same row indices per origin and scored on the same
   assessment rows.

### 3.2 When each piece of information becomes available

Row `j` is a view at `t_j` in batch `b_j`, which fetched views in `[s_j, e_j]` with `s_j = T0 + 7200·b_j`,
`e_j = s_j + 7200`, and clicks through `e_j + 300`. Its **batch closing time** is `A_j = e_j + 300`. For a row on a
boundary second, `A_j` is the closing time of the later batch, which is conservative whichever batch fetched it.

| Information about row `j` | Depends on events up to | Available from | Used for |
|---|---|---|---|
| Own inputs: slot, article fields, profiles, click ages, history count | `t_j` (clicks in `[t_j − 10 days, t_j]`); history-article vectors come from the later cache (U13) | `t_j` | Row `j`'s own features |
| Frozen constants `p̄`, tercile cut points | Labels and weights of b1–b4 | 10:05:00 | Inputs of every row, including rows before 10:05 (R3, justified) |
| "Not opened before" exclusion | `t_j` | `t_j` | Defines eligibility; past only |
| Label `y_j` | `t_j + 300` | `t_j + 300` | — |
| Membership of a **positive** row (earliest click in `[t_j, t_j + 300]`) | `t_j + 300` | `t_j + 300` | Real-time click count only (justified exception below) |
| Membership of a **negative** row (no click in `[s_j − 10 days, e_j + 300]`, then the 5 % draw) | `e_j + 300` | `A_j` | — |
| Membership of **any retained row**, label-blind, and its weight `ω_j` | `e_j + 300` | `A_j` | Fitting sets, closed-batch exposure, donor pools, donor weights, `seen_in_fit` |
| Cache filters: article in cache B, `updated ≤ t_j` | Cache build, ≥ 2019-06-30 | Never | Population definition only (3.4) |

Rules:

* **R1, fitting rows.** A model refitted at origin `τ` is fitted only on rows with `t > DEV0` and `A_j < τ`. With origins
  at block starts this means blocks `1 … b(τ) − 2`: the batch that ended at `τ` closes at `τ + 300`, so its block is a
  **gap block** that is never fitted at that origin.
* **R2, inputs (view-time rule, decision 6 in section 15).** Fitted model parameters and learned preprocessing (scalers,
  imputation values, section pooling, category maps) are frozen at each refit and learned only from that origin's
  fitting rows (R1). Dynamic features of every impression, fitting or scored, are computed at its own view time `t`
  from information available strictly before `t` under the feature-specific rules of this table: its own fields,
  positives with `t_j < t − 300` (R5), and retained rows with `A_j < t`. A scored row may therefore use information that
  arrives after the model's origin, as a deployed scorer computing features at request time would. The same rules
  apply to every arm, including `Dc` and `Dm`, in fitting, validation and assessment.
* **R3, frozen constants (first justified exception).** `p̄` and the tercile cut points (4.3, 4.5) are computed once
  from the fold-1 fitting set (02:05:00–09:59:59, 52,913 rows [M]), available from 10:05:00, before 12:00:00, the first
  origin at which any model is fitted. Inputs of rows viewed before 10:05 therefore use constants computed from later
  labels and weights. This is allowed because they are fixed hyperparameters of the model specification, every model
  that uses them is fitted at or after 12:00, and they carry no row-specific information.
* **R4, no early admission of positives as fitting rows.** Positives are settled earlier than negatives, but admitting
  them earlier would make fitting-set membership depend on the label.
* **R5, resolved positives (second justified exception).** The real-time click count (4.3) counts positive rows with
  `t_j < t − 300`. A positive's membership depends only on events up to `t_j + 300`: the earliest fetched click lies in
  `[t_j, t_j + 300]`, later clicks cannot change that, positives are not subsampled, and the "not opened before" rule is
  past-only. The count never includes negatives or retained-row totals, whose membership is unsettled until `A_j`.
  The cache filters affect positives too, but they are a fixed population definition applied identically everywhere.
* **Strictness.** All "before" relations are strict on integer seconds, so information that becomes available in the
  same second as `t` is not used.

### 3.3 Worked example at a batch boundary

Synthetic times for illustration; not taken from the data. Batch b8 fetches views in 16:00:00–18:00:00 and clicks
through 18:05:00.

| Time (UTC) | Event | Consequence |
|---|---|---|
| 17:50:00 | View X: reader r is shown article `a`; r has not opened `a` in the lookback | Label horizon of X closes at 17:55:00 |
| 17:55:00 | No click by r on `a` yet | X looks like a negative, but its membership is still open |
| 17:56:00 | View Y: reader r′ is shown `a` and opens it at 17:58:20 | Y is a positive; its membership is settled at 18:01:00 |
| 18:00:00 | Origin of assessment window 1 (block b9) | b8 has ended but not closed |
| 18:02:00 | View Z of `a` (block b9, scored in window 1) | See inputs below |
| 18:04:00 | r opens `a` | X's earliest click is 840 s after its view and before 18:05:00, so the collector drops X. Without this click X would be a negative kept with probability 0.05 |
| 18:05:00 | b8 closes | Membership of every b8 row, including whether X exists, is now settled |
| 18:06:00 | View Z′ of `a` (block b9) | See inputs below |
| 20:00:00 | Origin of window 2 (block b10) | b8 rows are fitting rows from here on |

What the protocol does:

* **Window-1 model (origin 18:00:00).** Fitted on b1–b7 only (b7 closed at 16:05:00). Neither X nor Y is a fitting
  row, and nothing in its fitting set depends on the 18:04:00 click. The previous design fitted every row up to
  17:55:00, so whether X was in its training set depended on a click inside the block it then scored.
* **Inputs of Z (18:02:00).** The real-time click count includes Y (`17:56:00 < 18:02:00 − 300 s`). The closed-batch
  exposure uses b7, the last batch closed before 18:02:00; X and Y are not counted. Z's swap donors come from b7 or
  earlier closed batches.
* **Inputs of Z′ (18:06:00).** b8 has closed: its rows (Y, and X only if no click had occurred and the 5 % draw kept it)
  enter Z′'s closed-batch exposure and donor pool, with their settled weights.
* **Boundary second.** A view at exactly 18:00:00 is fetched by b8 (clicks to 18:05:00) and by b9 (clicks to
  20:05:00). Deduplication keeps the b8 copy; the row belongs to b9, is scored in window 1, and becomes a fitting row
  only once b9 has closed (from origin 22:00:00).

Test 13 (section 11.2) checks exactly this situation on synthetic event streams.

### 3.4 What the timing rules cannot fix: the population itself

* **Scored rows inherit the collector's exclusions.** A negative row exists only if its reader made no fetched click
  on the article up to its batch end + 300 s, which is up to 2 h 05 min after the view (rule 2). A scorer deployed at `t` would also score the views that
  the collector later excluded, as five-minute negatives. Assessment AUC, Δ_cos and Δ_pers therefore describe the
  collector's eligible population. The number of excluded views was not logged (U8), so the size and direction of the
  difference from a deployable population are unknown. One plausible direction: excluded views come from readers who
  opened the article later, likely with high cosine similarity; as negatives they would lower the AUC of arms that use
  the cosines more than that of `Dm`, so Δ_cos on the eligible population may exceed its deployable value. This is
  stated as a limitation, not corrected.
* **Position in the batch changes the exclusion window.** A view early in a batch is excluded for any click up to
  about 2 h later; a view at the end of a batch only for clicks in the next 5 min. Strata are whole batches, so each
  contains the full mix; within-batch prevalence is reported per batch.
* **Cache filters** (article in cache B; `updated ≤ t`) use article state months after the view. They define the
  population and apply identically to every arm and role.
* **History-article vectors** come from the same later cache, without an edit check (U13). Unlike the filters, they
  are inputs: every profile-derived feature, including both cosines of the primary contrast, may reflect edits made
  after the view. This cannot be corrected with the surviving files and is disclosed with the results.
* Only the random 5 % retention leaves AUC unchanged (1.3).

---

## 4. Feature sets

### 4.1 Arms and nesting

```
K (constant)      S (slot only)
A  = slot + article age + section + daypart
B  = A + past-only article popularity
C  = B + article topic vector                               ← history-free comparator
Dm = C + reader activity (availability, history length, recency, click ages) + profile shape
Dc = Dm + cos(article, older profile), cos(article, recent profile)    ← primary contrast Dc − Dm
D  = Dc + older and recent profile vectors                  ← full reader set; key secondary D − C
Dc_sh_r = Dc with both cosines computed from an eligible earlier profile (swap replicate r)
Dsh_r   = D with cosines and profile vectors taken from that eligible earlier profile
```

### 4.2 Field-level table

Scoring time is `t`, the second of the teaser view; "available" follows rule R2 (3.2). "LR/MLP" preprocessing is fitted
on the fitting rows of each origin only; "HGB" receives raw values with `NaN` for missing. Membership codes:
S A B C Dm Dc D Dc_sh Dsh.

| # | Field | Source | Units | Available before `t`? | Transformation (LR/MLP · HGB) | Missing behaviour | Arms |
|---|---|---|---|---|---|---|---|
| 1 | `slot_bucket` / `slot_num` | `article_position` | page index 0–121 | Yes: logged with the view (conditional on exposure) | One-hot of {missing, 0, 1–2, 3–5, 6–10, 11–20, 21–40, 41+} · numeric | Own level · NaN | S and all later |
| 2 | `log_age_pub` | `t − published` | hours | Yes [M: never negative] | `log1p`, standardized · `log1p` | Never missing | A and all later |
| 3 | `section` | cache B | category | Yes (assumed stable, U3) | One-hot of sections with ≥ 5 distinct fitting articles and ≥ 500 fitting rows; others → `other` · integer category | Unseen → `other` | A and all later |
| 4 | `daypart` | `t` | UTC 6-h block {00–06, 06–12, 12–18, 18–24} | Yes | One-hot · integer category | Never; a level absent from fitting → all-zero / unknown category | A and all later |
| 5 | `pop_clk` | positive rows of the same article with `t − 300 − W ≤ t_j < t − 300` | resolved clicks in 1 h | Yes: positives are settled at `t_j + 300` (R5) | `log1p` | 0 | B and all later |
| 6 | `pop_cb_imp` | retained rows of the same article in the last closed batch, `Σ ω` | estimated eligible views in 2 h | Yes: batch closed before `t` (R2) | `log1p` | 0 | B and all later |
| 7 | `pop_cb_ctr` | same rows: `Σ y` over field 6 | probability | Yes | `logit((Σy + m·p̄)/(Σω + m))`, `m = 100`, `p̄` frozen (R3) | Equals `logit(p̄)` | B and all later |
| 8 | `pop_cb_empty` | field 6 | {0,1} | Yes | As is | Never | B and all later |
| 9 | `art_topic_0…99` | cache B, `0.3·body + 0.7·title` LDA | topic weights (row sums 0.58–0.84) | Yes for retained rows (U3, U6) | Standardized · raw | Never | C and all later |
| 10 | `has_older`, `has_recent`, `has_click` | profile marker `[0] = −1`; `last_click_date ≠ 0` | {0,1} | Yes | As is | Never | Dm and all later (also donor eligibility in 4.5) |
| 11 | `log_hist_n` | corrected `history_length` (4.4) | distinct articles in 10 days | Yes | `log1p`, standardized · `log1p` | 0 is a real value (no history) | Dm and all later |
| 12 | `log_recency` | `t − last_click_date` | seconds | Yes [M: ≥ 1 s] | `log1p`, standardized · `log1p` | 0 after standardization + `has_click` · NaN | Dm and all later |
| 13 | `log_mean_age` | `avg_click_date` (mean distinct click age) | seconds | Yes | as 12 | as 12 | Dm and all later |
| 14 | `log_first_age` | `t − first_click_date` | seconds | Yes | as 12 | as 12 | Dm and all later |
| 14b | `shape_older_*`, `shape_recent_*` | own profile vectors: L2 norm, normalized entropy (`−Σ q log q / log 100` with `q` = vector rescaled to sum 1), max weight | unitless | Yes | Standardized · raw | 0 after standardization + flag · NaN | Dm and all later (always the row's own profile, also in swap arms) |
| 15 | `cos_older`, `cos_recent` | cosine of raw article vector and raw profile (`0.6·body + 0.4·title` mean) | [0, 1] | Yes | Standardized · raw | 0 after standardization + availability flag · NaN | Dc D (own profile); Dc_sh Dsh (donor profile) |
| 16 | `older_topic_0…99`, `recent_topic_0…99` | profile vectors | topic weights | Yes | Standardized · raw | 0 after standardization + flag · NaN | D (own profile); Dsh (donor profile) |

Keys and bookkeeping, never model inputs: `row_id` (file order after deduplication), `t`, `block`, `A_j`,
`article_key`, `y`, `seen_in_fit` (per origin), and the internal proxy `first_click_date` (donor rule and proxy
sensitivity bootstrap only).

Baselines: **K** predicts the fitting-sample prevalence for every row (AUC = 0.5 by ties; reference for log loss and
Brier). **S** is logistic regression on the slot one-hot only, `C_lr = 1` fixed: an interpretable table of click odds by
slot. The slot buckets are near-geometric and fixed a priori; they coincide with the buckets of an earlier descriptive
analysis, which saw the whole extract (labelled reuse).

### 4.3 Past-only popularity

For row `i` with article `a` at time `t`:

```
Real-time resolved clicks (positives only, R5):
  R(i) = { j : article_key_j = a,  y_j = 1,  t − 300 − W ≤ t_j < t − 300 },   W = 3600 s
  pop_clk(i) = |R(i)|

Closed-batch exposure (all retained rows, label-blind admission, R2):
  c(i) = max{ c : T0 + 7200·(c + 1) + 300 < t }         most recent batch closed before t
  K(i) = { j : article_key_j = a,  block_j = c(i) }
  pop_cb_imp(i)   = Σ_{j∈K(i)} ω_j                        (positives weight 1, kept negatives weight 20)
  pop_cb_ctr(i)   = logit( (Σ_{j∈K(i)} y_j + m·p̄) / (pop_cb_imp(i) + m) ),   m = 100
  pop_cb_empty(i) = 1[K(i) = ∅]
```

* **Why two parts.** The click count lags by only 5 min, because positives settle within 300 s. A denominator
  needs negatives, and a retained negative exists only once its batch has closed, so exposure and click rate come from
  the last closed batch, which is between 5 min and 2 h 05 min old. Counting rows or weights of an open batch would
  leak the collector's future late-click exclusions and, within the last 300 s, future labels.
* **No mixed ratio.** The fresh count and the closed-batch exposure cover different periods; no ratio between them is
  formed.
* **Denominator.** Each kept negative of a closed batch represents 20 eligible views (inverse retention probability),
  so `pop_cb_imp` estimates eligible views of the article in that batch.
* **Smoothing and cold start.** `pop_cb_ctr` shrinks toward the frozen prior `p̄` (weighted prevalence `Σωy/Σω` of the
  fold-1 fitting set, R3) with strength `m = 100` estimated views. An article without rows in the last closed batch gets
  `pop_cb_imp = 0`, `pop_cb_ctr = logit(p̄)`, `pop_cb_empty = 1`.
* **Measured cold starts** on the assessment blocks [M, before deduplication]: of 57,738 rows, `pop_clk = 0` for 2,234;
  `pop_cb_empty = 1` for 11,369 (19.7 %), 11,187 of them articles unseen in fitting. Under the previous open-window
  denominator only 1,104 rows were empty. In the development blocks (02:05–18:00), 27,434 of 127,470 rows have an empty
  closed batch. A second closed batch would barely help (11,289 empty assessment rows with two batches), so one batch
  is used.
* **Unseen vs zero popularity are different things.** `seen_in_fit` is a property of the fitting set at an origin;
  `pop_cb_empty` and `pop_clk = 0` are feature values at `t`. Measured 2 × 2 on the assessment rows [M]: seen and
  non-empty 34,024 rows; seen and empty 182; unseen and non-empty 12,345; unseen and empty 11,187.

### 4.4 Reader metadata corrections

* **History count.** The collection query adds an empty token to the recent list when older (or no) clicks exist and
  to the older list when recent (or no) clicks exist, and the collector does not remove these tokens. The click buckets (not the profile flags of field 10, which also depend on cache hits) follow from the
  click ages: `clk_recent = has_click ∧ (t − last_click_date ≤ 288,000 s)` and
  `clk_older = has_click ∧ (t − first_click_date ≥ 288,000 s)` (288,000 s = H/3; a click at exactly H/3 adds an empty
  token to both lists). Then
  `hist_n = history_length − [clk_older ∨ ¬has_click] − [clk_recent ∨ ¬has_click]`.
  [M] This gives 0 exactly for the 1,937 no-click rows and ≥ 1 for every row with a profile. It counts distinct
  articles per bucket (an article in both buckets counts twice).
* **Ages, not dates.** Absolute click times become ages relative to `t` (fields 12, 14). `avg_click_date` is already an
  age.
* **Availability flags** are explicit features, so mean imputation never hides missingness.
* **Profile shape** (field 14b) describes how concentrated the reader's own profile is. It is a reader trait, so it sits
  in `Dm` and is never taken from a donor; this keeps the primary contrast `Dc − Dm` from crediting concentration as
  cosine similarity.

### 4.5 Swap control (`Dc_sh`, `Dsh`): swap with an eligible earlier profile

**What is replaced.** For each row `i` with at least one profile, the profile pair `(older_vec, recent_vec)` is
replaced, as one unit, by the profile pair of one eligible earlier row `j` (the donor). In `Dc_sh` only the two cosines
are recomputed, from the donor's profiles and row `i`'s **own** article vector, so `Dc_sh` has exactly the columns of
`Dc`. In `Dsh` the cosines and the raw profile vectors come from the donor, so `Dsh` has exactly the columns of `D`.
Row `i` keeps its own activity fields and profile shape (fields 10–14b), article, slot, popularity, time and label.

**Donor eligibility.** Positive rows and retained negative rows can both be donors. Donor `j` must satisfy all of:

1. **Same article:** `article_key_j = article_key_i`. Row `j` exists only if its reader had not opened the article
   before `t_j`, and its profile covers clicks up to `t_j` only, so the donor profile cannot contain the target article
   or any click after `t_j`.
2. **Available before `t_i`:** `A_j < t_i`, i.e. `j` belongs to a batch that closed before `t_i`. Its membership and its
   weight `ω_j` are then settled (R2). A positive is not admitted earlier, because label-dependent admission would
   enrich recent pools with clickers.
3. **Window:** the last closed batch `c(i)` (4.3); if it holds no eligible donor, all closed batches b0 … `c(i)`
   together.
4. **Same profile-availability pattern** (both / older only / recent only).
5. **Different profile record:** `first_click_date_j ≠ first_click_date_i` and a byte-different profile pair. Without
   reader IDs this does not establish a different person. The same person's earlier record of the same article
   (shown without a click) can qualify when their earliest click in the sliding 10-day window has changed; because the
   window moves by hours against a 10-day span this should be rare, but it cannot be measured. A same-person donor makes
   the swapped profile more similar to the recipient's own.

**Activity matching inside the pool.** Prefer donors with the same `hist_n` tercile and the same recency bucket
(`t − last_click_date` < 600 s, < 10,800 s, < 86,400 s, otherwise); if none, the same tercile; otherwise the whole pool.
Tercile cut points `c1, c2` are the 1/3 and 2/3 linear-interpolation percentiles of `hist_n` over rows with
`has_click = 1` in the fold-1 fitting set (R3); tercile = 0 if `hist_n ≤ c1`, 1 if `hist_n ≤ c2`, else 2.

**Draw.** One donor per recipient, with probability proportional to `ω_j`, so the donor represents an eligible view of
the article rather than the click-enriched sample. Donors may serve several recipients.

**Determinism.** Each recipient has its own generator: for replicate `r`,
`rng_i = numpy.random.default_rng([20181101, r, k_i])`, where `k_i` is a 64-bit BLAKE2b key of row `i`'s own fields
that are available at `t_i` (view time, article key, slot, click-time fields, history length, profile bytes), never its
label, its `row_id` or any other row. The pool is sorted by `(t_j, k_j, y_j)` and exactly one
`rng_i.choice(len(pool), p=ω/Σω)` call is made. A recipient's donor therefore depends only on its own available fields
and its settled pool; rows that appear, disappear or change after `t_i` cannot shift it, as they could if one random
stream were consumed in file order. Rows with identical available fields receive the same donor. One donor map per
replicate serves both `Dc_sh` and `Dsh`, so the two swap arms differ only in which donor-derived columns they use.

**Identity fallback.** A recipient with no eligible donor keeps its own profile. Measured under these rules [M, before
deduplication and activity matching]: **11,109 of 56,919 assessment profile rows (19.5 %)** have no eligible donor (by
window 5,271 / 16,570; 2,857 / 17,572; 1,366 / 10,637; 13 / 2,294; 246 / 1,699; 1,356 / 8,147), and 21.0 % of profile
rows from 02:05 onward; the median pool in the last closed batch holds 148 eligible rows. Under the previous
label-horizon rule the rate was 1.5 %. The fallback concentrates on articles first shown within roughly the last two
hours, which have no closed batch yet. Because the swap arms are refitted, identity rows give them the true pairing for
about a fifth of the rows, and the fitted weights adapt to that mixture; the effect on the retrained contrasts is
**not** assumed to be toward zero. The identity rate is reported per window and slice, and Δ_cos,swap and Δ_swap are
reported on all rows and on the "real donor" subgroup (recipients with an eligible donor, 45,810 assessment rows [M]).
That subgroup is defined from information before `t`, but it is not a random subset: it consists mostly of articles
seen in fitting. Rows with no profile keep their empty profile.

**When it is applied.** One donor map per replicate is computed over the whole extract. Each row's donor depends only
on rows available before its own `t`, so the same map serves fitting, validation and assessment. `Dc_sh` and `Dsh` are
tuned and fitted exactly like `Dc` and `D` (section 7.1). The **fit-and-evaluate** contrasts ask: *do the cosines (and,
for `Dsh`, all profile-derived inputs) carry more information when computed from the row's own profile than from an
eligible earlier profile of the same article's retained audience, at identical input dimension and missingness?*

The **evaluation-only** variant (fit `D` on true profiles, score assessment rows carrying swapped profiles; Δ_rel, mean
over the replicates) measures how much the fitted model *relies* on the true pairing. It is a diagnostic only.

**What each comparison isolates** (LR family):

| Comparison | Isolates | Still confounded with |
|---|---|---|
| `Dc − Dm` (primary) | Predictive value of the two cosines beyond context, popularity, content, reader activity and profile shape | Two extra input columns; article-side cosine level (an article typical of readers' interests scores high for everyone), partly absorbed by the article topic vector in C |
| `D − C` (key secondary) | Total predictive value of available reader information | Activity, shape, cosines and raw profiles together |
| `Dm − C` | Reader activity and profile shape | — |
| `D − Dc` | Raw profiles beyond the cosines (LR cannot form profile × article interactions without cosines) | Extra capacity |
| `Dc − Dc_sh` | Own profile vs an eligible earlier profile inside the two cosines, equal dimension | Identity rows; possible same-person donors |
| `D − Dsh` | The same for all profile-derived inputs | Identity rows; possible same-person donors |
| `Dsh − Dm` | Capacity plus what an eligible earlier profile of the article's audience adds | — |

**Robustness reading.** Δ_cos,swap is reported beside Δ_cos. If Δ_cos shows a gain but Δ_cos,swap does not, the cosine
gain may reflect what any recent audience profile of the article provides rather than the reader's own interests; the
primary wording then carries that caveat. The swap result never changes the primary category of section 10.

### 4.6 Excluded fields and point-in-time audit

| Field | Decision | Reason |
|---|---|---|
| `hotness`, `lifetime` | Excluded; exploratory S-HOT only | Editorial settings read from the publishing system at cache-build time (≥ 2019-06-30), not at `t`; may be outcome-informed (U7) |
| Age since `updated` / `created` | Excluded | Redundant with publication age; `updated` defines a future-informed retention filter |
| `tags` | Excluded | High-cardinality quasi-article-ID; vocabulary built from the cache |
| `minute`, `hour`, `weekday` | Excluded | Minute + hour encode position within a collection batch, which changes the exclusion window (3.4); weekday is constant in all fitting data; hour is nearly a time index in 30 h |
| Absolute click timestamps | Replaced by ages | Non-stationary (2.2) |
| Article key, any article embedding | Grouping, popularity and slicing only | Would memorize articles; 41 % of assessment rows are unseen articles (8.3) |
| Retained-row counts of an open batch, site-wide traffic in an open batch | Excluded | Membership unsettled until the batch closes (3.2) |
| Pretrained LDA vectors | Included in C and later arms | Outcome-free; provenance unverified (U6); shared by every compared arm |

---

## 5. Split timeline

All boundaries are UTC; intervals are half-open `[start, end)` unless stated. Row counts are before deduplication [M].
Fitting rows at an origin follow R1: blocks up to two before the scored block, after `DEV0 = 02:05:00`.

| Block | Start (UTC) | Rows | Positives | Articles | Role |
|---|---|---:|---:|---:|---|
| b0 | 11-01 00:00 | 2,040 | 995 | 97 | Warm-up: feature history only |
| b1 | 11-01 02:00 | 1,534 | 727 | 89 | Fitting from 02:05:00 (all folds and windows) |
| b2 | 11-01 04:00 | 8,944 | 4,570 | 138 | Fitting |
| b3 | 11-01 06:00 | 22,955 | 10,477 | 179 | Fitting |
| b4 | 11-01 08:00 | 19,546 | 7,011 | 172 | Fitting |
| b5 | 11-01 10:00 | 17,371 | 6,501 | 154 | Gap of fold 1; fitting from fold 2 |
| b6 | 11-01 12:00 | 17,394 | 7,111 | 143 | Validation fold 1; gap of fold 2; fitting from fold 3 |
| b7 | 11-01 14:00 | 21,849 | 9,533 | 155 | Validation fold 2; gap of fold 3; fitting from window 1 |
| b8 | 11-01 16:00 | 17,943 | 7,274 | 169 | Validation fold 3; gap of window 1; fitting from window 2 |
| b9 | 11-01 18:00 | 16,829 | 6,754 | 180 | Assessment window 1; gap of window 2; fitting from window 3 |
| b10 | 11-01 20:00 | 17,839 | 6,892 | 190 | Assessment window 2; gap of window 3; fitting from window 4 |
| b11 | 11-01 22:00 | 10,776 | 4,685 | 143 | Assessment window 3; gap of window 4; fitting from window 5 |
| b12 | 11-02 00:00 | 2,336 | 1,099 | 96 | Assessment window 4 (low volume); gap of window 5; fitting for window 6 |
| b13 | 11-02 02:00 | 1,717 | 812 | 88 | Assessment window 5 (low volume); gap of window 6 |
| b14 | 11-02 04:00 → 06:00:00 closed | 8,241 | 3,767 | 134 | Assessment window 6 |

Development (selection) folds, expanding window; the same fitting rows serve every family:

| Fold | Origin | Fitting rows (blocks) | Previous design | Gap block | Validation `V_k` |
|---|---|---|---|---|---|
| 1 | 12:00:00 | 02:05:00 – 10:00:00 (b1–b4): 52,913 | 69,741 | b5 | b6, 12:00:00 – 14:00:00 |
| 2 | 14:00:00 | 02:05:00 – 12:00:00 (b1–b5): 70,284 | 86,830 | b6 | b7, 14:00:00 – 16:00:00 |
| 3 | 16:00:00 | 02:05:00 – 14:00:00 (b1–b6): 87,678 | 108,749 | b7 | b8, 16:00:00 – 18:00:00 |

Assessment (outer) refits, one per window, origin `τ_j` = block start:

| Window | Origin `τ_j` | Fitting rows (blocks) | Previous design | Gap block | Scored rows |
|---|---|---|---|---|---|
| 1 | 11-01 18:00 | 02:05:00 – 16:00:00 (b1–b7): 109,527 | 127,015 | b8 | b9 |
| 2 | 11-01 20:00 | 02:05:00 – 18:00:00 (b1–b8): 127,470 | 143,515 | b9 | b10 |
| 3 | 11-01 22:00 | 02:05:00 – 20:00:00 (b1–b9): 144,299 | 161,439 | b10 | b11 |
| 4 | 11-02 00:00 | 02:05:00 – 22:00:00 (b1–b10): 162,138 | 172,782 | b11 | b12 |
| 5 | 11-02 02:00 | 02:05:00 – 11-02 00:00:00 (b1–b11): 172,914 | 175,261 | b12 | b13 |
| 6 | 11-02 04:00 | 02:05:00 – 11-02 02:00:00 (b1–b12): 175,250 | 176,945 | b13 | b14 |

```
UTC        00    02    04    06    08    10    12    14    16    18    20    22    00    02    04    06
block      |b0   |b1   |b2   |b3   |b4   |b5   |b6   |b7   |b8   |b9   |b10  |b11  |b12  |b13  |b14  |
role       warm  dev fitting                   V1    V2    V3    A1    A2    A3    A4    A5    A6
fold 1           [......................]░░░░░░[V1  ]
fold 2           [............................]░░░░░░[V2  ]
fold 3           [..................................]░░░░░░[V3  ]
window 1         [........................................]░░░░░░[A1  ]
window 2         [..............................................]░░░░░░[A2  ]
           ...
window 6         [......................................................................]░░░░░░[A6  ]
                                                                        ↑ about 20:20: old test tail began (reused, section 13)
           [....] = fitting rows from 02:05:00, all closed before the origin
           ░ = gap block: it closes 300 s after the origin, so it is never fitted at that origin; its rows feed the
               real-time click count 300 s after each view (positives) and closed-batch inputs and donor pools once
               the block has closed (origin + 300 s)
```

Rules:

* **Closed-batch admission replaces the purge gap.** The last fitting row of every origin belongs to a batch that
  closed at least 6,900 s before the origin, so no fitting-set membership, label or weight depends on events at or
  after the origin.
* **Ties.** Membership uses timestamps only, never row order; a row at exactly a boundary belongs to the later block
  and uses that block's closing time. All "before" relations are strict.
* **Batch alignment.** Every boundary sits on a collection-batch boundary and every daypart contains whole batches.
* **Warm-up.** The real-time count looks back at most `300 + 3600` s and the closed-batch inputs need b0 closed, so
  every fitted row (all after 02:05:00) and every scored row has complete inputs. Even the exploratory S-W variant
  with `W` = 120 min needs only 7,500 s of history, which every such row has.
* **One-class or sparse windows.** A stratum without positives or negatives contributes no pairs. Windows with fewer
  than 200 positives or 200 negatives, or fewer than 30 articles, are reported but flagged "sparse, descriptive"; with
  the measured counts no window qualifies, but slice cells (seen/unseen per window) will.
* **Earlier split reuse.** The development region (02:00–18:00) contains only rows that an earlier analysis used for
  fitting. The assessment region contains all 37,463 of its test rows, all 18,732 of its validation rows and 1,543 of
  its fitting rows
  (18:00 to about 18:16; exact data times are rounded in this public document).
* **Material change from the previous design.** Each origin loses its most recent block (10,644–21,071 rows at the
  origins from 12:00 to 00:00, 1,695–2,347 at the 02:00 and 04:00 origins; the counts include the 66 rows before
  02:05:00), and the share of assessment rows whose article is unseen in fitting rises
  from 10,424 to 23,532 rows (8.3). All six assessment windows and all three folds remain usable. Sensitivity S-FRESH
  (12.3) scores each block, after its first 300 s, with the model fitted when the previous batch closed.

---

## 6. Models and search space

All families are trained **unweighted** with log loss on the sample scale; no class weights, no sampling weights
(8.2). One implementation per family.

| | L2 logistic regression | Histogram gradient boosting | Compact feed-forward network |
|---|---|---|---|
| Estimator | `sklearn.linear_model.LogisticRegression` (scikit-learn 1.9.x) | `sklearn.ensemble.HistGradientBoostingClassifier` | PyTorch 2.x, CPU, custom loop |
| Arms | K (no fit), S, A, B, C, Dm, Dc, D, Dc_sh, Dsh | C, Dm, Dc, D | D |
| Inputs | Standardized numeric + flags + one-hots (4.2) | Raw numeric, NaN for missing, `section` and `daypart` as categorical | Same matrix as LR |
| Preprocessing fitted on | Fitting rows of the origin | Fitting rows (category maps only) | Fitting rows of the origin |
| Fixed settings | `penalty="l2"`, `solver="lbfgs"`, `max_iter=2000`, `tol=1e-6`, `fit_intercept=True`, `class_weight=None` | `loss="log_loss"`, `early_stopping=False`, `max_depth=None`, `l2_regularization=0`, `max_features=1.0`, `max_bins=255`, `class_weight=None`, `random_state=0`, `max_iter` = last checkpoint | `Linear → ReLU → Dropout` per hidden layer, linear output on logits, `BCEWithLogitsLoss`, Adam (β = 0.9/0.999, ε = 1e-8, no weight decay), batch 512 shuffled per epoch, default init, `torch.use_deterministic_algorithms(True)`, 4 threads, 30 epochs |
| Candidate values | `C_lr ∈ {0.01, 0.1, 1, 10}`; S uses `C_lr = 1` only | `learning_rate ∈ {0.03, 0.1}` × `max_leaf_nodes ∈ {7, 31}` × `min_samples_leaf ∈ {50, 200}` = 8 configurations | hidden ∈ {(64), (128, 32)} × lr ∈ {3e-4, 1e-3} × dropout ∈ {0, 0.2} = 8 configurations |
| Training length | Convergence check: no `ConvergenceWarning` and `n_iter_ < max_iter`; else refit with `max_iter=10000`; else the config fails | Iteration checkpoints, chosen on `V_k`: {25, 50, 100, 200, 350, 500} at lr 0.1; {50, 100, 200, 400, 800, 1500} at lr 0.03 (one fit per fold, scored with `staged_predict_proba`) | Epoch checkpoints {1, 2, 3, 5, 8, 12, 20, 30}, chosen on `V_k` (one 30-epoch run per fold and seed) |
| Search | Exhaustive grid | Exhaustive grid × checkpoints (48 candidates) | Exhaustive grid × checkpoints (64 candidates) |
| Objective for selection | Pooled `sAUC` over V1–V3 (higher is better) | same | Mean over seeds of pooled `sAUC` |
| Fits per arm | 4 configs × 3 folds = 12 | 8 × 3 = 24 | 8 × 3 folds × 3 seeds = 72 |
| Seeds | Deterministic (none needed) | Deterministic (no subsampling) | {101, 202, 303}, all reported, never best-of |
| Reason | Primary inference family: convex, deterministic, cheap enough for two swap arms with 5 replicates; the cosines let a linear model represent reader–article similarity | Strongest expected tabular learner; can learn reader × article interactions beyond the cosines; tests family robustness of both headline contrasts | Continuity with the neural framing of earlier work on this extract; sizes capped because the re-run found no gain from 0.2 M to 36.5 M parameters and most networks peaked within 1–3 epochs |

Choices tightened from the starting candidates: the `C_lr` grid is kept (cheap), but with ~10⁵ rows `C_lr = 1` and `10`
are expected to tie, and the tie-break then picks the more regularized value. Boosting caps differ by learning rate to
give a similar learning budget (lr × iterations ≈ 45–50). The network family is restricted to Track S on arm D.

**Why checkpoints are chosen on the validation folds.** A separate early-stopping block would need its own gap block
(R1), which would leave fold 1 with only the two night blocks b1–b2 (about 10 k rows) for fitting. Iteration and epoch
counts are therefore hyperparameters chosen on `V_k` like the others, one common value across folds (and seeds). The
cost is that HGB and MLP development scores are maxima over more candidates (48 and 64, against 4 for LR) and are
optimistic by an unknown small amount; the across-family tolerance favours LR, and Track S results are descriptive.

---

## 7. Selection algorithm

### 7.1 Frozen before any new fitting

| Choice | Frozen value |
|---|---|
| Primary contrast | Δ_cos, LR, `Dc` vs `Dm`, assessment blocks b9–b14 |
| Key secondary contrast | Δ_pers, LR, `D` vs `C`, same rows |
| Selection metric | Pooled pair-weighted `sAUC` over V1 = b6, V2 = b7, V3 = b8; higher is better. Fold weights are the pair weights `π_k` (no extra weighting) |
| Primary inference family | L2 logistic regression |
| Paired tuning policy | Every LR arm, including `Dm` and `Dc`, is tuned **separately** on the same grid, folds and rule. This answers "how much do the features add when each pipeline is tuned equally well". `Dc_sh` and `Dsh` are tuned on replicate 1; their chosen `C_lr` is reused for replicates 2–5, which are also fitted on the three development folds so that development and assessment swap contrasts both average 5 replicates |
| Swap replicates | `R = 5` per swap arm |
| Seeds | Donor draws `default_rng([20181101, r, k_i])` per recipient (4.5); bootstrap `20181102`; network `{101, 202, 303}`; HGB `random_state = 0` |
| Search order | LR arms S, A, B, C, Dm, Dc, D, Dc_sh, Dsh; then HGB C, Dm, Dc, D; then MLP D. Grids in the complexity order below (order affects logs only) |
| Within-family tolerance | `ε_cfg = 0.002` sAUC [P] |
| Across-family tolerance | `ε_fam = 0.005` sAUC [P] |
| Complexity order (cheapest first) | LR: smaller `C_lr`. HGB: fewer leaves, then larger `min_samples_leaf`, then larger learning rate, then fewer iterations. MLP: (64) before (128, 32), then dropout 0.2 before 0, then lr 1e-3 before 3e-4, then fewer epochs. Families: LR < HGB < MLP |
| Stopping | Exhaustive grids only; no adaptive search; no rerun after seeing assessment results |
| Deviations | Any change after the freeze goes into `docs/deviations.md` with date, reason and affected results, before re-running |

The tolerances are design choices: article-level intervals of an earlier analysis for paired AUC differences had half-widths around
0.015–0.03 [H], so differences below 0.002 within a family and 0.005 across families are treated as practically
indistinguishable.

### 7.2 Pseudocode

```python
# ---------------- constants (frozen) ----------------
T0, BLOCK, GAP = 1541030400, 7200, 300           # 2018-11-01T00:00:00Z, 2 h, 300 s
start = lambda b: T0 + b * BLOCK
A = start(block + 1) + GAP                       # per row: closing time of its batch (boundary seconds → later batch)
DEV0 = start(1) + GAP                            # 02:05:00; fitting rows have t > DEV0; b0 is warm-up
FOLDS = [6, 7, 8]                                # validation blocks V1–V3
OUTER = [9, 10, 11, 12, 13, 14]
CKPT = {"hgb": {0.1: [25, 50, 100, 200, 350, 500], 0.03: [50, 100, 200, 400, 800, 1500]},
        "mlp": [1, 2, 3, 5, 8, 12, 20, 30]}
EPS_CFG, EPS_FAM, R_SWAP = 0.002, 0.005, 5

def fit_rows(origin):                            # R1: closed-batch admission → blocks 1 … b(origin) − 2
    return idx[(t > DEV0) & (A < origin)]

def block_rows(b):
    return idx[block == b]                       # b14 includes 06:00:00

def sauc(y, p, stratum, w=None):                 # weighted within-stratum Mann-Whitney, ties = 1/2
    ...

def features(arm, swap_rep=None):
    """Point-in-time inputs (R2), computed once on the whole extract. With swap_rep, arm "Dc" gives Dc_sh and arm "D"
    gives Dsh, using donor map swap_rep."""
    ...

def fit_and_score(family, arm, cfg, v, seed=None, rep=None):
    X = features(arm, swap_rep=rep)
    FIT, V = fit_rows(start(v)), block_rows(v)
    if family == "lr":
        pipe = lr_pipeline(cfg).fit(X[FIT], y[FIT])          # scaler, pooling, imputation fitted on FIT only
        assert_converged(pipe)                               # else retry max_iter=10000, else FitFailure
        return {None: pipe.predict_proba(X[V])[:, 1]}
    if family == "hgb":
        prep = tree_prep().fit(X[FIT])
        m = hgb(cfg).fit(prep(X[FIT]), y[FIT])               # early_stopping=False, max_iter = last checkpoint
        keep = set(CKPT["hgb"][cfg.learning_rate])
        return {k: p[:, 1] for k, p in enumerate(m.staged_predict_proba(prep(X[V])), 1) if k in keep}
    if family == "mlp":                                      # 30 epochs, no early stopping; V predictions recorded
        return train_mlp(cfg, X[FIT], y[FIT], X[V], seed, epochs=30, record=CKPT["mlp"])   # {epoch: p_V}

def evaluate_config(family, arm, cfg, rep=None):
    """Pooled development sAUC of every checkpoint of one configuration (one fit per fold and seed)."""
    seeds = [101, 202, 303] if family == "mlp" else [None]
    per_seed = []
    for seed in seeds:
        preds = {}                                           # checkpoint -> {row: p}
        for v in FOLDS:
            for k, p in fit_and_score(family, arm, cfg, v, seed, rep).items():
                if not np.all(np.isfinite(p)) or np.std(p) < 1e-6:
                    raise FitFailure("non-finite or collapsed predictions")
                preds.setdefault(k, {}).update(zip(block_rows(v), p))
        per_seed.append({k: sauc_pooled(pk) for k, pk in preds.items()})   # strata = V blocks
    return {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}

def select(family, arm, rep=None):
    res = {}
    for cfg in GRID[family]:                     # in complexity order
        try:
            for k, score in evaluate_config(family, arm, cfg, rep).items():
                res[(cfg, k)] = score            # k = None for LR, else an iteration/epoch checkpoint
        except FitFailure as e:
            log_failure(family, arm, cfg, e)     # failed configs are excluded, never retried with tweaks
    if not res:
        raise ArmFailed(family, arm)             # LR arms: stop, fix the defect, log a deviation, redo selection
    best = max(res.values())
    chosen = min([c for c in res if res[c] >= best - EPS_CFG], key=COMPLEXITY[family])
    return chosen, res[chosen], res              # (config, checkpoint), its development score, full table

def assess(family, arm, chosen, seed=None, rep=None):
    cfg, k = chosen
    X = features(arm, swap_rep=rep)
    out = {}
    for b in OUTER:
        FIT, EV = fit_rows(start(b)), block_rows(b)          # FIT = blocks 1 … b − 2
        model = refit(family, cfg, k, X[FIT], y[FIT], seed)  # fixed iterations/epochs = chosen checkpoint
        p = model.predict_proba(X[EV])[:, 1]
        assert not (set(EV) & set(out))                      # each row predicted exactly once
        out.update(zip(EV, p))
    assert set(out) == set(ASSESSMENT_ROWS)
    return out                                               # stored with run_id, config_id, origin per row

# ---------------- Track P: reader-feature effects (LR) ----------------
ARMS = ["A", "B", "C", "Dm", "Dc", "D"]
sel = {a: select("lr", a) for a in ARMS}
sel["Dc_sh"] = select("lr", "Dc", rep=1)                     # swap arms tuned on replicate 1
sel["Dsh"] = select("lr", "D", rep=1)
dev_S = evaluate_config("lr", "S", dict(C_lr=1.0))           # S fixed at C_lr = 1; development score recorded
dev_swap = {a: [evaluate_config("lr", base, sel[a][0][0], rep=r) for r in range(2, R_SWAP + 1)]
            for a, base in [("Dc_sh", "Dc"), ("Dsh", "D")]}
pred = {a: assess("lr", a, sel[a][0]) for a in ARMS}
pred["S"] = assess("lr", "S", (dict(C_lr=1.0), None))
pred["Dc_sh"] = [assess("lr", "Dc", sel["Dc_sh"][0], rep=r) for r in range(1, R_SWAP + 1)]
pred["Dsh"] = [assess("lr", "D", sel["Dsh"][0], rep=r) for r in range(1, R_SWAP + 1)]
pred["K"] = constant_prevalence_per_window()

# ---------------- HGB on the headline arms (family robustness; D also serves Track S) ----------------
hgb = {a: select("hgb", a) for a in ["C", "Dm", "Dc", "D"]}

# ---------------- Track S: best predictive pipeline on D ----------------
fam = {"lr": sel["D"], "hgb": hgb["D"], "mlp": select("mlp", "D")}
top = max(fam[f][1] for f in fam)
winner = min([f for f in fam if fam[f][1] >= top - EPS_FAM], key=["lr", "hgb", "mlp"].index)
# frozen here; assessment scores of all families are computed, but the winner is never revised
for a in ["C", "Dm", "Dc", "D"]:
    pred[f"hgb_{a}"] = assess("hgb", a, hgb[a][0])
pred["mlp_D"] = [assess("mlp", "D", fam["mlp"][0], seed=s) for s in (101, 202, 303)]   # mean of per-seed metrics
```

### 7.3 Rules that the pseudocode encodes

* **Selection vs estimation.** Track S picks the best predictive pipeline; Track P estimates the contrasts with one
  fixed family. Neither uses assessment rows to choose anything.
* **Disjoint roles.** Fitting: closed-batch rows before each origin (R1). Hyperparameters, iteration and epoch counts:
  `V_k` only. Calibration: none is fitted (the prior correction in 8.2 is analytic). Final assessment: b9–b14 only,
  never used for any choice.
* **Final training duration.** Outer refits use all closed-batch rows from 02:05 before `τ_j` and the chosen
  checkpoint; nothing is carved out of the outer fitting rows.
* **Failures and ties.** A configuration must succeed on all folds (and seeds) to be eligible. Exact score ties go to
  the earlier candidate in complexity order. A chosen HGB checkpoint equal to the cap is flagged "cap-bound".
* **Network seeds.** The network score is the mean of per-seed metrics, both in selection and in assessment; seeds are
  never ensembled and never cherry-picked.
* **No test-driven choices.** No configuration, threshold, feature or tolerance is changed after any assessment score
  exists. No classification threshold is chosen at all.

### 7.4 Winner-selection rule in one sentence

Within each family, choose the cheapest candidate (configuration and, for HGB and MLP, checkpoint) whose pooled
development `sAUC` is within 0.002 of that family's best; across families on arm D, choose the cheapest family
(LR < HGB < MLP) whose selected candidate is within 0.005 of the best family; the choice is frozen before assessment.

---

## 8. Metrics

### 8.1 Primary metric

`sAUC` as defined in 1.3, on the sample scale (unweighted rows; the random 5 % retention needs no correction for AUC).
Per-window `AUC_s` and pair weights `π_s` are always reported next to the pooled value.

### 8.2 Sampling weights, training weights and prior correction

Three separate things, never combined twice:

1. **Training weights:** none. Models estimate the sample-scale probability `p_s`.
2. **Prior correction (analytic, not fitted):** with negatives retained at rate 0.05 independently of features,
   `odds_pop = 0.05 · odds_s`, so `p̃ = σ(logit(p_s) − ln 20)`. This is exact for any family that estimates `p_s`, and is
   applied only to population-scale metrics. It would be wrong to apply it after training with class or sampling
   weights.
3. **Evaluation weights:** `ω_i ∈ {1, 20}` define the target population of a probability metric; they do not change the
   model.

| Metric | Formula | Population | Use |
|---|---|---|---|
| Sample AP | `average_precision_score(y, p_s)` per window, mean weighted by positives | Retained rows; baseline = sample prevalence (≈ 0.42) | Secondary, continuity |
| Population AP | `average_precision_score(y, p̃, sample_weight=ω)` per window, mean weighted by positives | Eligible views; baseline `π̂ = Σωy / Σω` (≈ 0.035, upper bound) | Secondary |
| Log loss | `Σ ω_i [−y_i log p̃_i − (1 − y_i) log(1 − p̃_i)] / Σ ω_i`, `p̃` clipped to [1e-7, 1 − 1e-7] | Eligible views | Secondary |
| Brier | `Σ ω_i (y_i − p̃_i)² / Σ ω_i` | Eligible views | Secondary |
| Reliability | 10 bins at weighted quantiles of `p̃`; per bin mean `p̃` vs `Σωy/Σω`, bootstrap intervals; calibration intercept and slope from weighted logistic regression of `y` on `logit p̃` | Eligible views | Secondary (figure) |
| Counts | rows, positives, negatives, `Σω`, articles, per window and slice | — | Always |
| Accuracy / balanced accuracy at `p_s = 0.5` | — | Retained rows | Continuity appendix only (not part of this release); never used for decisions |

Log loss and Brier pooled over windows equal the `Σω`-weighted mean of window values. "Eligible views" always means the
collector's eligible population (3.4).

### 8.3 Slices

* **Seen / unseen.** `seen_in_fit(i)` = article of row `i` has at least one row in the fitting set of its window's
  origin. Slice `sAUC` uses only pairs within the slice and within a stratum. Measured under closed-batch admission
  [M]: unseen rows 7,845, 7,771, 5,373, 280, 249, 2,014 in windows 1–6 (23,532 rows, 41 % of assessment rows; 11,520
  positives; 68 distinct articles; 87 article–window pairs). The previous design had 10,424 unseen rows.
* **Popularity state.** 2 × 2 table of `seen_in_fit` × `pop_cb_empty` (4.3), with counts and slice AUCs, so "unseen"
  and "no closed-batch exposure" are never conflated.
* **History.** "Profile available" (≥ 1 profile; 56,919 assessment rows [M]) and "no profile" (819 rows) subgroups. The
  no-profile group has cosines and profiles set to missing in every arm, so Δ_cos there comes only from `Dc` and `Dm`
  being fitted separately; it is reported descriptively. A third subgroup, "profile rows with a real donor" (45,810
  rows [M]), excludes identity rows for the swap contrasts (4.5).

---

## 9. Uncertainty

### 9.1 Paired article-cluster bootstrap

```python
def paired_cluster_bootstrap(preds, y, stratum, article, slices, B=2000, seed=20181102):
    """preds: {arm: score vector} with lists for swap replicates and MLP seeds.
    One common resample of whole articles per replicate, shared by every arm, contrast and slice."""
    arts, row_art = np.unique(article, return_inverse=True)   # assessment rows only
    rng = np.random.default_rng(seed)
    point = contrasts(preds, y, stratum, w=np.ones_like(y), slices=slices)
    reps = []
    for _ in range(B):
        mult = np.bincount(rng.integers(0, len(arts), len(arts)), minlength=len(arts))
        w = mult[row_art]                       # repeat draws kept as multiplicities; strata unchanged
        reps.append(contrasts(preds, y, stratum, w=w, slices=slices))
    return {c: dict(estimate=point[c],
                    ci95=np.percentile([r[c] for r in reps], [2.5, 97.5]),
                    se=np.std([r[c] for r in reps], ddof=1),
                    share_le_0=np.mean([r[c] <= 0 for r in reps]))   # descriptive, not a p-value
            for c in point}

def contrasts(preds, y, stratum, w, slices):
    s = lambda p, m: sauc(y[m], p[m], stratum[m], w[m])
    out = {}
    for name, m in slices.items():                     # "all", "seen", "unseen", "profile", "no_profile", "real_donor"
        auc = {a: (np.mean([s(p, m) for p in preds[a]]) if isinstance(preds[a], list) else s(preds[a], m))
               for a in preds}
        out[f"cos|{name}"]      = auc["Dc"] - auc["Dm"]        # primary
        out[f"pers|{name}"]     = auc["D"] - auc["C"]          # key secondary
        out[f"cos_swap|{name}"] = auc["Dc"] - auc["Dc_sh"]     # swap arms = mean over their R replicates
        out[f"swap|{name}"]     = auc["D"] - auc["Dsh"]
        ...                                                    # every contrast of section 1.4
    return out
```

* Clusters are whole articles across all assessment windows; an article drawn twice contributes all its rows, in their
  own windows, twice. Time-window membership is never resampled.
* `B = 2000`, seed 20181102, two-sided 95 % percentile intervals; bootstrap SE is reported beside each interval.
* Swap arms and network seeds enter as the mean of per-replicate `sAUC` inside each bootstrap replicate. The spread
  across replicates is reported as the Monte-Carlo variability of the control.
* Weighted `sauc`: a pair `(i, j)` with `i ∈ P_s`, `j ∈ N_s` carries weight `w_i · w_j`; the denominator is
  `Σ_s (Σ_{P_s} w_i)(Σ_{N_s} w_j)`.
* A stratum that becomes one-class in a replicate contributes no pairs in that replicate. If a whole slice has no pairs
  in a replicate, that replicate is dropped for that slice only; the number of dropped replicates is reported, and a
  slice with more than 1 % dropped replicates is descriptive.

### 9.2 Dependence that the interval does not cover

* **Time.** All 261 assessment articles share one evening and night [M]. The interval reflects article-to-article
  variation within this period, not day-to-day variation. Per-window deltas (6 values) and development-fold deltas
  (3 values) are shown as a stability check; their sign consistency is reported, not tested.
* **Readers.** Readers appear in many rows across articles; article clusters do not absorb this dependence, and the
  extract has no reader IDs to cluster on.
* **Shared news shocks** within a window affect all arms alike and largely cancel in paired differences.

### 9.3 Sensitivity bootstraps (zero extra fits)

* **`first_click_date` proxy clusters (proxy sensitivity analysis):** resample clusters defined by `first_click_date`
  (rows without history are singletons). The proxy neither proves that rows sharing a value come from one reader nor
  that different values come from different readers (U9). If the primary interval's conclusion category (section 10)
  changes, both intervals are reported and the wider governs the wording.
* **Leave-one-window-out:** Δ_cos and Δ_pers recomputed six times without one window.

---

## 10. Interpretation rules

`δ_min = 0.005` sAUC is a **prespecified research threshold** [P]; its business impact is unknown, and results are never
translated into clicks or revenue. Let `[L, U]` be the 95 % interval of Δ_cos.

| Interval | Wording for Δ_cos (under this model and protocol) |
|---|---|
| `L > δ_min` | The two cosine features add click discrimination above the research threshold |
| `0 < L ≤ δ_min < U` | They add click discrimination; whether the gain reaches the research threshold is unresolved |
| `0 < L`, `U ≤ δ_min` | They add click discrimination, but less than the research threshold |
| `−δ_min < L ≤ 0 ≤ U < δ_min` | No gain at the research threshold; gains or losses beyond ±0.005 are unlikely in this period |
| `L ≤ 0 ≤ U`, with `L ≤ −δ_min` or `U ≥ δ_min` | Inconclusive at this sample size; report `[L, U]` as the plausible range |
| `U < 0`, `L > −δ_min` | A small loss below the research threshold; no benefit |
| `U < 0`, `L ≤ −δ_min` | Adding the cosines worsens discrimination (overfitting or noise); a negative result |

The seven cases are exhaustive and mutually exclusive.

**Expected precision.** Article-level intervals of an earlier analysis for paired AUC differences had half-widths of 0.015–0.03 [H],
for different features and a different split. At that precision the fourth case, which needs a total interval width
below 0.010, cannot be reached, and "inconclusive" is a likely outcome. Δ_cos changes only two inputs, so its interval
may be narrower, but this is not assumed. Before assessment, the width of the paired article-bootstrap interval of
Δ_cos on the development folds is written to the run log as a precision note; it is used for no decision.

Further rules:

1. **Scope of the wording.** Every statement says "predictive value of the two cosine features under L2 logistic
   regression and this protocol, on the collector's eligible population". No causal or general personalization claim.
   Every interpretation of a result that uses features derived from historical reader profiles (Δ_cos, Δ_cos,swap,
   Δ_pers, Δ_prof, Δ_swap, Δ_meta through profile shape) states U13 explicitly: those profiles were built from the
   later article cache without an edit check, and the U13 check is reported beside the result.
2. **Key secondary.** Δ_pers is classified with the same table, with "available reader information" in place of "the
   two cosine features", and is labelled secondary.
3. **Unseen articles.** Answered by the Δ_cos and Δ_pers slices. A separate (secondary) claim is made only if the
   unseen slice has ≥ 30 article clusters and ≥ 500 positives [M: 68 articles and 11,520 positives expected]; per-window
   unseen cells are descriptive. `Δ_unseen − Δ_seen` is exploratory.
4. **Swap robustness.** Reported beside the headline results with its identity rate; read as in 4.5. It never changes
   the category of Δ_cos or Δ_pers.
5. **One primary contrast.** Everything else is secondary or exploratory, reported with intervals, without
   multiplicity-adjusted claims and labelled as such. No post-hoc subgroup is promoted.
6. **All arms reported,** including failures, collapsed configurations and cap-bound boosting runs.
7. **Best pipeline** results are descriptive and labelled "selected on development folds, assessed once on reused
   data".
8. **Reuse label.** Every assessment number carries "protocol-locked re-analysis of previously explored data"
   (section 13); none is called an independent confirmation.
9. **Population.** Results describe the collector's eligible population, including its future-dependent exclusions
   (3.4); probability metrics are "under independent negative retention, eligible population".
10. **Scope.** No causal slot effect, uplift or session-ranking claim (1.5).

---

## 11. Leakage audit and tests

### 11.1 Known leakage risks and their treatment

| ID | Risk | Treatment |
|---|---|---|
| L1 | Popularity uses labels not yet resolved at `t` | Real-time count only from positives with `t_j < t − 300` |
| L2 | Counting retained rows of an open batch reveals future labels (label-dependent sampling) and future late-click exclusions | Real-time count includes positives only; exposure and click rate from closed batches only (4.3) |
| L3 | Fitting-set membership depends on events after the origin: a kept negative needs no click up to its batch end + 300 s | Closed-batch admission `A_j < τ`; one gap block per origin (R1) |
| L4 | Transformations fitted on validation or assessment rows | Scalers, imputation, section pooling fitted per origin on fitting rows; `p̄` and tercile cut points from the fold-1 fitting set only (R3) |
| L5 | Same-second history click equals the label click | Measured: none (`t − last_click ≥ 1 s`); asserted in tests |
| L6 | Tied timestamps split by row order | Timestamp-based roles and strict inequalities |
| L7 | Batch artefact: exclusion window varies with position in the batch; boundary-second rows fetched twice | Deduplication; boundary rows take the later batch's closing time; no minute/hour/weekday features; batch-aligned dayparts and boundaries; within-batch prevalence reported per batch |
| L8 | Outcome-informed or non-point-in-time article metadata | Hotness and lifetime excluded (S-HOT only) |
| L9 | Scored and fitted rows exist only because no late click occurred (population definition) | Not fixable with this extract; disclosed in 3.4 and every result label; it can change AUC and both contrasts |
| L10 | Old absolute timestamps make inputs drift | Ages only |
| L11 | Article memorization | No article identifiers; seen/unseen slices |
| L12 | Swap donor carries the recipient's own profile | Donors with the same first-click time or a byte-identical profile are ineligible; this does not rule out the same person's earlier record (4.5) |
| L13 | Swap donor carries post-view information or a profile containing the target article; donor weight depends on an unsettled label | Same-article donors with `A_j < t_i` only (4.5); test 8 |
| L14 | Cache filters use article state months after the view | Population definition, identical for all arms (3.4) |
| L15 | History-article vectors and cache hits come from the later cache (U13) | Not fixable with this extract; disclosed; affects the profile-derived inputs of `Dm`, `Dc`, `D` and the swap arms |

### 11.2 Tests that must pass before any fitting

1. **Future-information invariance.** For random rows `i`, change only what is not available before `t_i`: (a) flip
   labels of, add or delete rows with `t_j ≥ t_i − 300`; (b) among rows with `t_j < t_i − 300` and `A_j ≥ t_i`, add or
   delete **negative** rows (switching their existence and weight on and off) while positives and labels stay fixed.
   Every feature of row `i`, including `pop_clk`, the closed-batch inputs, its drawn donor, the donor weight and the
   donor-based cosines, is unchanged. Repeat for rows in the same second and at exactly `t_i − 300` and `A_j = t_i`.
   The frozen constants are held fixed as parameters.
2. **Popularity arithmetic.** Synthetic article stream with known views and clicks: `pop_clk`, `pop_cb_imp`,
   `pop_cb_ctr`, `pop_cb_empty` match hand-computed values, including edges at exactly `t − 300`, `t − 300 − W` and a
   batch closing time.
3. **Admission and roles.** For every fold and origin: `max A_j` over fitting rows `< τ`; fitting rows end with block
   `b(τ) − 2`; fitting, validation and assessment sets are pairwise disjoint per origin.
4. **Fit-only-on-fitting-rows.** Perturb validation and assessment feature values; fitted scaler, imputer, section map
   and category maps are unchanged. Run manifests store a hash of the fitting row indices per origin.
5. **Label-permutation negative control.** Permute labels within blocks over the whole extract, rebuild every
   label-derived feature (popularity, donor weights) from the permuted labels, and rerun development fold 3 for every
   LR arm and for HGB `D`. Development `sAUC` must lie within 0.5 ± 0.02. A higher value means a row's own or unresolved
   label reaches its features or the fit.
6. **Time-zone independence.** Feature matrices are byte-identical under `TZ=UTC` and `TZ=Asia/Tokyo`.
7. **History correction.** `hist_n ≥ 0` for every row; `hist_n = 0` whenever `has_click = 0`; `hist_n ≥ 1` whenever a
   profile exists.
8. **Swap.** Same seed gives the same donor map; adding or deleting rows that are unavailable before `t_i` leaves
   row `i`'s drawn donor unchanged; for every donor pair: same article, `A_j < t_i`, donor in the last
   closed batch unless the extension was needed, same availability pattern, different first-click time, byte-different
   profiles; positives and negatives both occur as donors; draw frequencies match `ω` on a synthetic pool; recipient
   activity fields, profile shape, labels and articles unchanged; cosines recomputed with the recipient's own article;
   `Dc_sh` and `Dsh` use the same donor map.
9. **Prediction once.** Every assessment row has exactly one prediction per (arm, replicate or seed), from the model of
   its own window origin.
10. **Prior correction.** On synthetic data with known `P(y|x)` and 5 % negative retention, `σ(logit p_s − ln 20)`
    recovers `P(y|x)`; the training call refuses `class_weight` or `sample_weight` when the offset is used.
11. **Deduplication.** No duplicate full-row keys remain; the audit count is stable.
12. **Data audit reproduces section 2.2** (counts, ranges, missingness, ties, duplicates, block table) and the [M]
    coverage numbers of 4.3, 4.5, 5 and 8.3 from the raw extract.
13. **Synthetic batch-boundary test (late click changes eligibility).** Generate a raw event stream (views and clicks
    with synthetic reader IDs) for three consecutive batches and pass it through a reference implementation of the
    collector rule (section 2.2; negative retention forced to 1 so that every negative is visible). Then add one click by
    reader r on article `a` at `e + 240 s`, where `e` is the end of the batch containing r's earlier view of `a` at
    `e − 600 s` (no earlier click). Assert: (a) that view is a negative row in the first extract and absent from the
    second; (b) the fitting set of every origin `τ ≤ e + 300` is identical between the two extracts, and so is every
    input derived from other rows (real-time count, closed-batch features, donor pool, donor weights, `seen_in_fit`)
    for every row with `t ≤ e + 300` (the stream has no later view by r, so no row's own history changes); (c) the first origin whose fitting set differs is the first block start after `e + 300`; (d) under the
    previous label-horizon rule (S-AVAIL) the same change alters the fitting set at origin `e`, which shows the test
    can detect the problem; (e) positive control on the feature side: a row of article `a` at `e + 301` sees the change
    in its closed-batch exposure and donor pool; (f) the drawn donors and donor-based cosines of all rows with
    `t ≤ e + 300` are identical. The changed batch is not b0, and the view lies after `DEV0`. Variants: the click at
    exactly `e + 300` (inside the fetched range, same result) and at `e + 301` (outside it: the extract does not
    change); a click by the reader of a positive row after `t_j + 300` (the positive is unchanged and enters `pop_clk`
    only for rows at `t ≥ t_j + 301`); a view at exactly `e` fetched by both batches (deduplication keeps the earlier
    batch's copy, which is assigned to the later block and admitted only after the later batch closes).
14. **Worked-example regression test (3.3).** On the synthetic stream of section 3.3, score Z (18:02:00) and Z′
    (18:06:00), both in block b9, for every arm, including `Dc` and `Dm`. Assert: (a) both predictions come from the
    same window-1 model object, fitted on b1–b7 (identical hash of fitted parameters and learned preprocessing);
    (b) both real-time click counts include Y; (c) Z's closed-batch features and donor pool use b7, Z′'s use b8;
    (d) removing the 18:04:00 click changes no input of Z and changes Z′'s closed-batch exposure only through X (X
    forced to be retained); (e) the same feature code path computes the features for fitting rows and scored rows.

---

## 12. Fit budget and compute plan

### 12.1 Fits (one fit = training one model once)

| Component | Count | Arithmetic |
|---|---:|---|
| LR selection, tuned arms | 96 | 8 arms (A, B, C, Dm, Dc, D, Dc_sh r = 1, Dsh r = 1) × 4 `C_lr` × 3 folds |
| LR selection, slot-only | 3 | 1 config × 3 folds |
| LR assessment refits | 42 | 7 arms (S, A, B, C, Dm, Dc, D) × 6 windows |
| LR swap replicates, development | 24 | 2 swap arms × replicates 2–5 × 3 folds at the chosen `C_lr` |
| LR swap replicates, assessment | 60 | 2 swap arms × 5 replicates × 6 windows |
| HGB selection | 96 | 4 arms (C, Dm, Dc, D) × 8 configs × 3 folds (checkpoints need no extra fits) |
| HGB assessment refits | 24 | 4 arms × 6 windows |
| MLP selection | 72 | 8 configs × 3 seeds × 3 folds (checkpoints need no extra fits) |
| MLP assessment refits | 18 | 3 seeds × 6 windows |
| **Core total** | **435** | LR 225, HGB 120, MLP 90 |
| Sensitivity refits (12.3) | 154 | all LR, at each arm's selected `C_lr` |
| Timing pilot | 3 | one per family |
| **Planned total** | **592** | Constant baseline needs no fit (previous design: 537) |

### 12.2 Compute plan

Planning estimates, **not measurements**, for an Apple M1 Pro (16 GB), CPU only:

| Family | Per fit (estimate) | Fits | Total (estimate) |
|---|---|---:|---|
| LR (≤ 176 k rows, ≤ ~350 columns, lbfgs) | 10–40 s | 379 | 1.1–4.2 h |
| HGB selection (full checkpoint range, staged scoring) | 40–250 s | 96 | 1.1–6.7 h |
| HGB refits (fixed iterations) | 20–120 s | 24 | 0.1–0.8 h |
| MLP selection (30 epochs, batch 512) | 30–120 s | 72 | 0.6–2.4 h |
| MLP refits (chosen epochs) | 15–90 s | 18 | 0.1–0.5 h |
| Features, donor maps, bootstrap (B = 2000), figures | — | — | ≤ 0.5 h |
| **Total** | | | **≈ 3–15 h**, peak memory expected < 4 GB (the 3 pilot fits add minutes) |

* **Upper compute budget:** 20 hours of local wall-clock for core plus sensitivity runs, on one local machine.
* **Timing pilot (future, after the freeze, before selection):** on fold 3 (largest development fold), fit once each:
  LR `D` with `C_lr = 10`; HGB `D` with lr 0.03, 31 leaves, `min_samples_leaf = 50`, 1,500 iterations with staged
  scoring; MLP (128, 32), dropout 0.2, lr 3e-4, 30 epochs. Record wall-clock, peak RSS, threads. Extrapolate with the
  counts above; if the projection exceeds 20 h, apply the fallback order.
* **Fallback order** (apply in sequence until the projection fits; the primary comparison is never touched):
  1. Drop S-W and S-HOT.
  2. MLP grid → hidden (64) only (4 configs, still 3 seeds).
  3. Drop the MLP family (Track S becomes LR vs HGB).
  4. HGB grid → learning rate 0.1 only (4 configs).
  5. Drop HGB `C` (this removes Δ_pers^HGB; HGB keeps `Dm` and `Dc` for Δ_cos^HGB and `D` for Track S).
  6. `Dsh` replicates 5 → 3 in development and assessment.
  7. `Dc_sh` replicates 5 → 3 in development and assessment.

  Never dropped: LR arms K, S, A, B, C, Dm, Dc, D; `Dc_sh` and `Dsh` with at least 3 replicates; 3 development folds;
  6 assessment windows; the bootstrap; and the leakage tests, including test 13.

### 12.3 Sensitivity analyses (exploratory, LR refits only)

| ID | Change | Arms | Fits |
|---|---|---|---:|
| S-FRESH | Refit when each batch closes: rows of block `b` with `t > s_b + 300` are scored by the model fitted on blocks 1 … `b − 1` (the window model of block `b + 1`), rows with `t ≤ s_b + 300` by the model of block `b`. Only block b14 needs a new model | C, Dm, Dc, D | 4 |
| S-AVAIL | Previous label-horizon timing: fitting rows to `τ − 300` s and open-window popularity denominator. Uses information not available at the origin; shows how much the timing correction matters | C, Dm, Dc, D | 24 |
| S-POP | Popularity = real-time click count only (drops fields 6–8) | C, Dm, Dc, D | 24 |
| S-W | Real-time window `W` = 30 and 120 min | C, Dm, Dc, D | 48 |
| S-HOT | Add hotness and lifetime (unverifiable, U7) | C, Dm, Dc, D | 24 |
| S-MATCH | Donor activity matching off (whole eligible pool) | Dc_sh (R = 5) | 30 |
| S-STATIC | Single origin at 18:00 for all six windows (no 2-hourly refit): reuses the window-1 models to score windows 2–6 | all LR arms | 0 |
| Zero-fit | S-STATIC, evaluation-only swap (Δ_rel), `first_click_date` proxy bootstrap, leave-one-window-out, history and real-donor subgroups, development-fold deltas | — | 0 |

S-FRESH and S-AVAIL report Δ_cos and Δ_pers; S-FRESH shows the cost of the gap block, S-AVAIL the effect of the
previous, future-informed fitting sets.

---

## 13. Data reuse, data availability and publication

### 13.1 How reuse limits the claims

No part of the extract is untouched. The development blocks were fitting data of an earlier model comparison; the
assessment blocks were its validation and test data; and earlier descriptive analyses used every row. The new arms (closed-batch popularity, cosines, corrected metadata,
swap control) have never been scored on any of it, but design choices such as including popularity and the slot
buckets were informed by whole-extract descriptives.

Therefore this study is a **protocol-locked re-analysis of previously explored data**: the protocol is frozen by a
local commit and annotated tag before any new fit, every arm is reported, the assessment rows are scored once, and every
result carries that label. Robustness comes from time-window sensitivity (six windows, three development folds,
S-STATIC, S-FRESH, leave-one-window-out), not from independent confirmation.

### 13.2 Data availability for this phase

No fresh Schibsted logs are available, and the existing extract is sufficient for this phase (section 15). The list below records what fresh data would add in some later study; nothing in this protocol depends on
it.

| Addition | Gain |
|---|---|
| Any later, unexplored period run through the frozen pipeline | The only route to independent confirmation |
| Several days and weekdays | Day-to-day variance; weekday and time-of-day effects with support |
| Reader and visit identifiers | Reader-clustered uncertainty; session metrics; exact donor rules |
| Unsampled negatives and candidate lists | Ranking evaluation, calibration without IPW noise |
| Exact click timestamps and logs of excluded views | Exact label closure; a deployable population without the late-click exclusion |
| View-time article metadata history | Editorial priority (hotness) as a legitimate feature |
| Randomized exposure or an A/B test | Causal slot effects and uplift |

### 13.3 (Omitted)

Publication logistics; see [`data-availability.md`](data-availability.md) and [`rights.md`](rights.md) for what is
released.

### 13.4 (Omitted)

A possible separate experiment, outside the scope of this study.

---

## 14. Implementation order

1. Take over only the readers of the original file formats from the earlier code base, through a reviewed
   allowlist; write everything else anew. No data or notebook outputs are taken over. (In the public repository these
   readers are replaced by the input layout of [`input-schema.md`](input-schema.md); see `deviations.md`, D-I1.)
2. Data layer: decode, deduplicate, block ids, batch closing times `A_j`, checksums, and the data audit (test 12).
3. Reference implementation of the collector rule on synthetic event streams, and test 13.
4. Feature builder: popularity, metadata corrections, cosines, donor maps; tests 1, 2, 6, 7, 8, 14.
5. Split module and run manifests; tests 3, 4, 9, 11.
6. Metrics (`sauc` weighted, population-scale metrics) and the bootstrap; cross-check `sauc` against scikit-learn on
   unweighted single-stratum cases; test 10.
7. Smoke run inside the Docker image: synthetic data through every stage; on the real extract only the data audit,
   feature building and development-fold stages, with labels permuted within blocks. No stage scores real assessment
   labels before step 12.
8. Label-permutation negative control (test 5).
9. Acceptance; freeze commit and annotated tag `protocol-v1` (done 2026-12-08); record config IDs.
10. Timing pilot; apply the fallback order if needed (logged in `docs/deviations.md`).
11. Selection: Track P (LR), then HGB, then MLP.
12. Assessment refits and predictions, once.
13. Bootstrap, tables, figures; then sensitivity runs.
14. Aggregate exports and the disclosure review of any candidate publication (artifact contract).

---

## 15. Design decisions recorded at the freeze

1. **Headline.** Primary contrast `Dc − Dm` with prespecified L2 logistic regression and paired window-stratified ROC
   AUC; stated as the predictive value of the two cosine features under this model and protocol. Key secondary
   `D − C`. Both for all eligible impressions and, where supported, unseen articles. The swap control is a secondary
   robustness check.
2. **Point-in-time eligibility.** Retained-row information is admitted only after its batch has fully closed,
   including the 300-second extension, for fitting sets, denominators, donor pools and donor weights. Two justified
   exceptions are documented: frozen constants (R3) and resolved positives in the real-time count (R5).
3. **Terminology.** Donors are eligible earlier profiles from positive or retained negative rows, not "different
   readers"; clustering by `first_click_date` is a proxy sensitivity analysis; the identity-fallback rate is reported
   without assuming its direction.
4. **Framework kept.** Temporal folds, paired article bootstrap, development-only winner selection and simpler-model
   tie-breaks. `δ_min = 0.005` is a prespecified research threshold. The study is a protocol-locked re-analysis of
   previously explored data; the freeze commit and tag document the analysis plan.
5. **Data.** No fresh logs; the extract is sufficient for this study (13.2).
6. **Input timing (view-time rule).** Keep the view-time default. Fitted model parameters and learned preprocessing
   are frozen at each refit. Each impression's dynamic features use the information available by its own scoring time
   under the feature-specific availability rules (R2, R3, R5). The same timing rules apply to `Dc` and `Dm` in
   training and assessment. The worked 18:02 and 18:06 cases of 3.3 are a regression test (test 14). U13 stays
   explicit whenever cosine features derived from historical reader profiles are interpreted (section 10, rule 1).
7. **Acceptance and freeze.** Revision 2 with the view-time rule was accepted on 2026-12-08 and frozen by the commit
   carrying the annotated tag `protocol-v1`, before any model of this study was fitted.

---

## 16. Reviewer acceptance checklist (omitted)

Administrative.
