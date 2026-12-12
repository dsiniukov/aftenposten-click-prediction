# Provenance

*Protocol-locked re-analysis of previously explored data.*

## Timeline

| When | What | Where |
|---|---|---|
| 2018–2019 | During a degree project at KTH, hosted by Schibsted, teaser impressions and clicks of logged-in Aftenposten readers were collected in two-hour batches, and an article snapshot and a topic model were built. One labelled 30-hour extract (1–2 November 2018) survives. | Earlier, separate code base (not published) |
| Before the protocol | Earlier analyses of the surviving extract used every row: an earlier model comparison, and descriptive analyses (slot click rates, per-article concentration, an estimated real click rate). The protocol therefore treats the extract as previously explored ([methods](methods-v1.md) 2.3, 13.1). | Not published; outside this release |
| 2026-12-08 | The experimental protocol was written in a new private research repository and **frozen** as the annotated tag `protocol-v1` on commit `4f19dc5`, before any model of this study was fitted. | Private research repository |
| 2026-12-08/09 | Canonical runs in Docker on a clean tree: assessment `20261208T222215Z-4f19dc5-assess`, evaluation `20261208T234625Z-4f19dc5-evaluate`, sensitivity `20261209T005733Z-4f19dc5-sensitivity`. Aggregate tables written by `python -m apc report-tables` and disclosure-reviewed ([`disclosure-review.md`](disclosure-review.md)). | Private research repository |
| 2026-12-09 | **This repository was assembled** from a reviewed file allowlist of an earlier, unpublished release candidate (itself exported from private commit `c3e3236`), with a new history. Left out: two file-format readers derived from the 2018–2019 code, the frozen protocol text (replaced by the public derivative `docs/methods-v1.md`) and private assessments. Added: the input layout `apc-input/1`, the public research report, and licences and notices. | This repository |

This repository did not exist while the study was designed or run. Its history starts with the public release
candidate. It does not record how the work developed.

## Code

All code in this repository was written in 2026 for this study. The reference collector (`apc.collector`) was
written from the protocol's description of the original collection rule. The original collection code was consulted
privately to confirm that description; none of it was copied.

The original extract and article snapshot use file formats that only a private adapter reads. The adapter converts
them to [`apc-input/1`](input-schema.md). It contains two readers derived from the 2018–2019 code base, whose licence
is not confirmed for public release, so it is not part of this repository. The public code never imports it.

## Identifiers that do not resolve here

* Run ids have the form `<UTC start>-<protocol commit, 7 hex>-<stage>`. The `4f19dc5` in them is the protocol commit
  in the private repository, not a commit of this one.
* The run manifests behind `results/` record private code commits (for example `3a06c7c` for the sensitivity run,
  listed in [`verification-record.md`](verification-record.md)). They are given for traceability only.

## How to check the frozen and reviewed files

| File or value | SHA-256 | Recorded in |
|---|---|---|
| `docs/methods-v1.md`: the **public derivative** of the frozen protocol text, not the frozen text itself | `db502475db03a86f5af309357aba229c8ff00a52461d00a1859579147fd36ba5` | `src/apc/manifest.py` (`METHODS_TEXT_SHA256`), checked by `tests/test_provenance.py` |
| Parsed `configs/protocol_v1.yaml` (`Config.config_hash()`) | `c556e618828467dbbe012d90a90bc6c2b72c4af11f68ba1179a4131180e5df75` | every canonical run manifest; [`verification-record.md`](verification-record.md) |
| Split definition (`Config.split_id()`) | `splits-v1@c267383551c3b0d41721917b22860ba3a74b4075e895ba7d59b11bfe5f1aeb64` | same |
| `requirements.lock` | `0df1ccb9cbead317824cf7f1e489e276c601aad0d1f00afe11ac09ff52bb5f76` | same |
| Release CSV files | per file | `results/data-manifest-v1.0.json`, checked by `scripts/review_results.py` |

The frozen protocol text and its own SHA-256 fingerprint stay with the private research repository. The derivative
keeps the frozen rules, constants, tests and section numbers, and omits material outside this release; its header
lists what was omitted. The frozen constants that the code uses are in `configs/`, whose parsed hash equals that of
the canonical runs.

Runs started in this repository have no `protocol-v1` tag to read. `apc.manifest.git_state` then records the protocol
commit `4f19dc5…` with `protocol_source: "recorded commit; public derivative docs/methods-v1.md SHA-256 verified"`. It
refuses to run if the derivative differs from the reviewed version.

## What differs from the private research repository

| | |
|---|---|
| Unchanged | The modules for features, splits, models, selection, pipeline, metrics, bootstrap, sensitivity and budget; the tests that existed there; `configs/` except one comment line (below); `results/` (byte-identical); the lock files; `docker/` |
| Changed | `src/apc/data.py`, `src/apc/audit.py`, `src/apc/synthetic.py`, `src/apc/config.py` and the new `src/apc/inputs.py`: inputs are read from `apc-input/1` instead of the original formats ([`deviations.md`](deviations.md), D-I1). `src/apc/manifest.py`: protocol identity without the private tag (D-I2). `src/apc/figures.py`, `src/apc/cli.py`, `src/apc/report.py`, `scripts/review_results.py`: the narrow-column figure profile is called `print`. `src/apc/collector.py`: comments only. `configs/protocol_v1.yaml`: the first comment line names the public derivative; the parsed hash is unchanged |
| Removed | `src/apc/tfrecord.py` and `src/apc/cache.py` (readers of the original formats, now only in the author's private adapter) with their test; two scripts that served the degree-project manuscript |
| Added | `LICENSE`, `LICENSES/`, `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, `.github/workflows/ci.yml`, `src/apc/walkthrough.py`, `notebooks/walkthrough.ipynb`, `derived/web-data-v1.0.json`, `docs/assets/*.svg`, `release/*`, `report/`, the build and check scripts, tests for the input layout, provenance, walkthrough and workflow, and the documents `methods-v1`, `input-schema`, `data-availability`, `provenance`, `rights` and `reproducibility` |
| Kept out | The private repository's history; the frozen protocol text; the degree-project manuscripts and drafts; unreviewed figures; private notes and assessments; run directories; all row-level data; the article snapshot and topic model; earlier model files; publisher screenshots; every file of the 2018–2019 code base |
