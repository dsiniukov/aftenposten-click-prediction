# Results and sensitivity analyses: short interpretation (draft for owner review)

*Protocol-locked re-analysis of previously explored data.* Draft of 2026-12-09, revised after the local disclosure
review; published with this repository on 2026-12-11. The numbers come from the canonical runs `20261208T222215Z-4f19dc5-assess`,
`20261208T234625Z-4f19dc5-evaluate` and `20261209T005733Z-4f19dc5-sensitivity` through the aggregate tables in
`results/` (`python -m apc report-tables`). Figures 1–4 and the Vega-Lite specifications for the website read the same
tables. Intervals are 95 % paired
article-cluster bootstrap intervals (B = 2,000, seed 20181102); the research threshold `delta_min` is 0.005 AUC.

## Registered result (headline, all eligible rows)

| Contrast | Slice | Estimate | 95 % interval | Reading (protocol section 10) |
|---|---|---:|---|---|
| Δ_cos = `Dc` − `Dm` (primary) | all | +0.0225 | [+0.0114, +0.0398] | gain above the research threshold |
| Δ_cos | unseen articles | +0.0392 | [+0.0149, +0.0802] | gain above the research threshold |
| Δ_pers = `D` − `C` (key secondary) | all | +0.0446 | [+0.0264, +0.0722] | gain above the research threshold |
| Δ_pers | unseen articles | +0.0669 | [+0.0511, +0.1229] | gain above the research threshold |

Adding the reader–article cosines to the metadata model improves within-window ranking of clicks, and the full
reader-feature block improves it more; the gains are larger on articles unseen in fitting. Both contrasts are
positive in each of the six assessment windows, though Δ_cos is not on the three earlier development folds (Figure 3a;
see *Development folds and assessment windows* below). Under L2 logistic regression the window-stratified AUC
rises from 0.589 (`S`, slot only) to 0.653 (`Dm`), 0.675 (`Dc`) and 0.678 (`D`); the Track S winner, HGB `D`,
reaches 0.718 [0.691, 0.747].

**Discrimination is not calibration.** The gains above are ranking gains within a window. The LR models with topic
inputs are poorly calibrated: on the population scale their calibration slopes are 0.07 (`Dm`) and 0.11 (`Dc`,
`D`), against 0.81 for `S` and 0.91 for HGB `D`. Every prediction in their top decile is above 0.11–0.14, where the
observed click rate is 0.06–0.08 (Figure 3b). That decile's mean prediction and these arms' Brier scores are withheld,
because with the published weights they would let a reader estimate the withheld F5 count (see
[`disclosure-review.md`](disclosure-review.md)). Their probabilities should not be read as click probabilities without
recalibration; the protocol's hypotheses do not concern calibration. Probabilities above 0.99 occur only on the
sampled-data scale (model output on rows with 5 % negative retention); the prior correction σ(logit p − ln 20) maps
0.99 to 0.83 on the population scale. For the LR arms those rows come from two unseen articles, so their share is
suppressed (P1, deviation F5). MLP `D` gives such values to 2.3–2.9 % of rows, spread over 6–13 articles; HGB and the
arms without topic inputs give none.

**U13.** Profile-derived inputs, including the cosines, use article vectors from the later cache: the reader profiles
are historical reconstructions, not the values available at view time. None of the sensitivity analyses varies the
article vectors, so none of them addresses this caveat.

## Sensitivity analyses (protocol 12.3, exploratory)

All 154 prespecified refits ran at each arm's selected `C`, on the registered rows, strata and article resamples,
plus 37 hash-checked reproductions of registered window models (deviation D2). No fit failed, needed a retry or
raised a convergence warning; the registered contrasts recomputed in the run equal the evaluation run's exactly.

| Analysis | What changes | Δ_cos, all | Δ_pers, all | Δ_cos / Δ_pers, unseen | Reading |
|---|---|---|---|---|---|
| Registered | — | +0.0225 [+0.0114, +0.0398] | +0.0446 [+0.0264, +0.0722] | +0.0392 / +0.0669 | — |
| S-STATIC | window-1 models score all windows | +0.0227 [+0.0113, +0.0402] | +0.0450 [+0.0236, +0.0761] | +0.0368 / +0.0641 | supports |
| S-FRESH | rows after each batch closes scored by the refitted model | +0.0247 [+0.0137, +0.0434] | +0.0494 [+0.0332, +0.0769] | +0.0415 / +0.0797 | supports |
| S-AVAIL | previous timing: label-horizon fitting rows, open-window popularity (uses information not available at the origin) | +0.0236 [+0.0117, +0.0433] | +0.0472 [+0.0311, +0.0764] | +0.0376 / +0.0737 | supports |
| S-POP | popularity group reduced to the click count | +0.0265 [+0.0146, +0.0442] | +0.0497 [+0.0324, +0.0756] | +0.0483 / +0.0792 | supports |
| S-W30 | click-count window 30 min | +0.0224 [+0.0112, +0.0398] | +0.0443 [+0.0262, +0.0723] | +0.0392 / +0.0677 | supports |
| S-W120 | click-count window 120 min | +0.0225 [+0.0116, +0.0398] | +0.0449 [+0.0267, +0.0728] | +0.0393 / +0.0661 | supports |
| S-HOT | adds `hotness` and `lifetime` (U7) | +0.0239 [+0.0100, +0.0432] | +0.0472 [+0.0260, +0.0775] | +0.0502 / +0.0909 | supports |

S-MATCH (donor activity matching off; the swap donor changes for 73 % of assessment rows, averaged over
replicates, and real donors are unchanged):
Δ_cos,swap = `Dc` − `Dc_sh` +0.0200 [+0.0113, +0.0343] against the registered +0.0199 [+0.0115, +0.0336], and on
real-donor rows +0.0204 against +0.0207. It supports the swap control's reading: the swap gain does not come from
activity matching.

**Which analyses support, weaken or change the interpretation.** Every analysis keeps the primary and the key
secondary contrast in the registered category, *gain above the research threshold*, in every slice (all, seen,
unseen, real donor). The point estimates move by −0.003 to +0.024; the lowest lower bound of Δ_cos on all rows is
+0.0100 (S-HOT), still above the threshold. None weakens or changes the headline. S-POP and S-HOT raise the
unseen-article gains (Δ_pers unseen +0.079 and +0.091), which suggests the reader features carry information that
the registered popularity and context inputs do not. The only category changes are in secondary, descriptive
slices under S-STATIC (all arms refitted once): `Δ_meta` on seen and real-donor rows becomes a gain whose size
relative to the threshold is unresolved; `Δ_content` on seen articles becomes a loss; `Δ_cap` on seen and real-donor
rows becomes inconclusive; and `Δ_pop` on unseen articles becomes a gain with unresolved size. These do not bear on
the hypotheses.

**Zero-refit diagnostics.** Proxy clusters (first-click date) give narrower intervals (Δ_cos [+0.0205, +0.0244],
Δ_pers [+0.0414, +0.0478]); leaving out one window gives Δ_cos 0.021–0.024 and Δ_pers 0.042–0.047. F5,
*post hoc, point estimates only*: without the two articles whose LR logits exceed +5, Δ_cos is +0.0243
(unseen +0.0474) and Δ_pers +0.0474 (unseen +0.0792), so these articles slightly lower the registered contrasts.

## Development folds and assessment windows

The study scores two separate periods (Figure 3a). The three **development folds** V1–V3 are the validation blocks
12:00–18:00 UTC on which each arm's configuration was selected; the six **assessment windows** w1–w6 are the scored
blocks 18:00–06:00 UTC of the registered assessment, with the configurations frozen. The registered result is the
assessment one. The development estimates use configurations chosen on the same folds, so if anything they are
optimistic.

| Period | Fold or window | Scored block (UTC) | Δ_cos [95 %] | Δ_pers [95 %] |
|---|---|---|---|---|
| Development | V1 | 12:00–14:00 | +0.0126 [+0.0051, +0.0241] | +0.0390 [+0.0262, +0.0605] |
| Development | V2 | 14:00–16:00 | −0.0059 [−0.0266, +0.0238] | +0.0196 [−0.0076, +0.0660] |
| Development | V3 | 16:00–18:00 | −0.0121 [−0.0515, +0.0236] | +0.0043 [−0.0419, +0.0518] |
| **Development, pooled** | V1–V3 | 12:00–18:00 | **−0.0027 [−0.0247, +0.0206]** | +0.0205 [−0.0055, +0.0539] |
| Assessment | w1 | 18:00–20:00 | +0.0204 [+0.0051, +0.0398] | +0.0426 [+0.0068, +0.0789] |
| Assessment | w2 | 20:00–22:00 | +0.0229 [+0.0086, +0.0457] | +0.0417 [+0.0220, +0.0720] |
| Assessment | w3 | 22:00–00:00 | +0.0167 [+0.0040, +0.0351] | +0.0429 [+0.0321, +0.0694] |
| Assessment | w4 | 00:00–02:00 | +0.0258 [+0.0064, +0.0467] | +0.0467 [+0.0239, +0.0805] |
| Assessment | w5 | 02:00–04:00 | +0.0203 [+0.0088, +0.0419] | +0.0468 [+0.0347, +0.0779] |
| Assessment | w6 | 04:00–06:00 | +0.0382 [+0.0208, +0.0669] | +0.0683 [+0.0438, +0.1226] |
| **Assessment, pooled (registered)** | w1–w6 | 18:00–06:00 | **+0.0225 [+0.0114, +0.0398]** | +0.0446 [+0.0264, +0.0722] |

Pooled over the development folds, the primary contrast Δ_cos is −0.003 [−0.025, +0.021]; pooled over the assessment
windows it is +0.0225 [+0.0114, +0.0398]. Δ_pers is positive in both periods but smaller on the development folds,
+0.021 [−0.006, +0.054] against +0.0446 [+0.0264, +0.0722].

**The static-model check.** Under S-STATIC each arm is fitted once, at the 18:00 origin (fitting rows through 16:00),
and that single model scores all six assessment windows. Δ_cos then lies between +0.020 and +0.038 in every window,
and +0.0227 [+0.0113, +0.0402] on all assessment rows. Repeated refitting was therefore unnecessary for the observed
assessment gain.

**Cause unresolved.** The study cannot tell why the development period shows no Δ_cos gain. Candidate explanations
include time of day and audience, the news cycle and article mix, the share of unseen articles, less fitting data for
the earlier folds, and how the historical reader profiles (U13) behave across the day. None was tested, and choosing
among them now would be post hoc. The gain should be read as observed over one night of one extract.

## Failures and deviations

* No failed, retried or non-converged fits; 0 hash mismatches among 37 reproductions; fit counts match the plan
  (S-FRESH 4, S-AVAIL, S-POP, S-W30, S-W120 and S-HOT 24 each, S-MATCH 30). Wall-clock 2.43 h; total compute so far
  about 6.9 h of the 20 h budget.
* Deviation D2 (compute only): S-STATIC and S-FRESH refit the registered window models because only predictions
  were stored; each refit matched its registered model hash.
* F5 is disclosed as decided (options (a) and (c)); the clipping experiment (b) was not run. The disclosure review
  corrected two statements in F5 (MLP `D`'s extremes are not confined to the two articles; the development-fold share
  is now a bound for logits above +5). It also withheld three kinds of value from the tables: the Brier score of the LR
  topic arms, their top-decile mean prediction, and the outermost calibration bin edges. Registered estimates are
  unchanged.
* The S-AVAIL open-window denominator is empty for 1,103 of the 57,708 evaluated rows; the protocol's 1,104 counts
  rows before deduplication. The audit reports both.
* The private research repository's history holds material that the release excludes, for example an approximate
  F5 share and the extract's exact first and last view times in an early protocol draft. This repository has a
  separate history that contains none of it ([`disclosure-review.md`](disclosure-review.md)).

## Overall robustness conclusion

Within this extract and protocol, the registered reading is robust to every prespecified sensitivity analysis: the
reader-feature gains in within-window discrimination stay above the research threshold, for all and for unseen
articles, under changes to timing, popularity inputs, click-count windows, extra article metadata, refitting
cadence and donor matching. The conclusion is limited by what the analyses do not vary: the historical reader
profiles (U13), the single 30-hour extract that was explored before this protocol, sampled negatives with late
clickers excluded, and the absence of a Δ_cos gain on the three development folds, whose cause is unresolved.
Nothing here supports calibrated click probabilities from the LR topic models, causal effects, or production
performance.

## For review

* The aggregate tables and figures in `results/` passed the local disclosure review
  ([`disclosure-review.md`](disclosure-review.md)) and were published in this repository on 2026-12-11. The data
  manifest's `status` ("local; not published") and per-file `review` (*pending*) fields stay as frozen in data release
  v1.0, because changing them would change the released files and checksums; the review itself is recorded in the
  disclosure review. The planned download addresses are not live yet; uploads need a separate decision.
