# Downstream artifact contract

Companion to the protocol (public derivative: [`methods-v1.md`](methods-v1.md)). It fixes what the implementation
must produce so that an accepted design can be run, reproduced, reported and, after review, partly published.

*Status: written with the protocol, before implementation, and kept as the contract the implementation was checked
against. Where the implementation differs (for example the input layout, D-I1 in [`deviations.md`](deviations.md)),
the README, [`reproducibility.md`](reproducibility.md) and [`input-schema.md`](input-schema.md) describe what exists.*

Every output reports the same headline as the protocol: the **primary result is Δ_cos = sAUC(`Dc`) − sAUC(`Dm`)**, the
predictive value of the two reader–article cosine features under L2 logistic regression and the protocol, with
**Δ_pers = sAUC(`D`) − sAUC(`C`)** as the key secondary result, both for all eligible impressions and for unseen
articles where supported. Every result carries the label "protocol-locked re-analysis of previously explored data".

## 1. Entry point, configuration and containers

Planned layout (created only when implementation starts):

```
configs/protocol_v1.yaml   frozen constants: T0, block length, closing delay (300 s), grids, checkpoints, seeds, tolerances, B, R
configs/splits_v1.yaml     exact UTC boundaries, roles and gap blocks for every fold and window; availability rule
configs/arms_v1.yaml       feature-set membership (protocol section 4.2)
src/apc/                   data, features, splits, models, metrics, bootstrap, figures, report, cli
tests/                     leakage and unit tests (protocol section 11.2)
notebooks/                 orchestration only (section 2)
docker/Dockerfile          pinned base image digest; installs from the lock file
report/                    LaTeX sources (section 3)
results/                   aggregate CSV/JSON, committed only after review
```

One seeded command-line entry point; all calculation logic lives in versioned modules:

| Command | Does |
|---|---|
| `python -m apc audit` | Decodes, deduplicates, computes batch closing times, writes checksums and the data audit that reproduces protocol section 2.2 and the coverage numbers of sections 4.3, 4.5, 5 and 8.3 |
| `python -m apc smoke` | Synthetic data through every stage; on the real extract only audit, features and development folds with labels permuted within blocks (no real assessment scores before selection is complete); runs the test suite, including the batch-boundary and worked-example regression tests (protocol tests 13 and 14) |
| `python -m apc select --track P\|S\|robust` | Development-fold selection (protocol 7.2) |
| `python -m apc assess` | Outer refits and one prediction per assessment row |
| `python -m apc evaluate` | Metrics, paired bootstrap, sensitivity summaries, result tables |
| `python -m apc figures` / `report-tables` | Vector figures, web specs and LaTeX table fragments from `results/` |
| `python -m apc manifest verify --run-id <id>` | Recomputes checksums and config hashes against a run manifest |

Every command takes `--config configs/protocol_v1.yaml`; seeds come only from the config.

Environment variables (names only; a future `.env.example` lists them with empty values):

| Variable | Meaning |
|---|---|
| `APC_DATA_DIR` | Directory holding the inputs in the layout `apc-input/1` (mounted read-only; [`input-schema.md`](input-schema.md)) |
| `APC_OUTPUT_DIR` | Directory for runs, predictions and logs (git-ignored) |

The study needs **no credentials**: it reads local files and contacts no internal system. Credentials for a later
publication phase are out of scope and would come from the standard environment of the tool used, never from files.

Example proposed commands (the image is built locally; nothing is pushed to a registry):

```bash
docker build -t apc:protocol-v1 -f docker/Dockerfile .
docker run --rm -v "$PWD:/work" -v "$APC_DATA_DIR:/data:ro" -e APC_DATA_DIR=/data -e APC_OUTPUT_DIR=/work/runs -w /work apc:protocol-v1 python -m apc smoke --config configs/protocol_v1.yaml
docker run --rm -v "$PWD:/work" -v "$APC_DATA_DIR:/data:ro" -e APC_DATA_DIR=/data -e APC_OUTPUT_DIR=/work/runs -w /work apc:protocol-v1 python -m apc select --track P --config configs/protocol_v1.yaml
docker run --rm -v "$PWD:/work" -v "$APC_DATA_DIR:/data:ro" -e APC_DATA_DIR=/data -e APC_OUTPUT_DIR=/work/runs -w /work apc:protocol-v1 python -m apc assess --config configs/protocol_v1.yaml
docker run --rm -v "$PWD:/work" -v "$APC_DATA_DIR:/data:ro" -e APC_DATA_DIR=/data -e APC_OUTPUT_DIR=/work/runs -w /work apc:protocol-v1 python -m apc evaluate --config configs/protocol_v1.yaml
```

The canonical environment is the linux/arm64 image on the owner's M1 Pro; native macOS runs are for development, because
BLAS and OpenMP differences can change late digits.

## 2. Notebooks

Slim orchestration notebooks (`00_smoke`, `10_selection`, `20_assessment`, `30_figures`) call `apc` functions and
display aggregate tables only. They contain no calculation logic, never display row-level data, and are committed with
outputs stripped.

## 3. LaTeX report

`report/` builds with `latexmk` inside a pinned TeX Live image. Every number comes from `results/*.csv` through
generated `.tex` fragments (`apc report-tables`); figures are the PDF exports of section 5. Each table and figure caption
carries its `run_id`. No number is typed by hand.

## 4. Reproducibility identifiers

| Identifier | Definition |
|---|---|
| `protocol_id` | `protocol-v1@<commit>`: the local freeze commit, carrying the annotated tag `protocol-v1`; together they document the analysis plan |
| `config_id` | `<family>-<arm>-<hash8>`; `hash8` = first 8 hex digits of SHA-256 over canonical JSON of family, arm, hyperparameters, feature-list version, popularity window, swap replicate and seed |
| `split_id` | `splits-v1@<SHA-256 of configs/splits_v1.yaml>`; the file includes `availability_rule: closed-batch-v1` (protocol 3.2) |
| `data_id` | SHA-256 over the checksums of the original input files (the extract and the article snapshot's files, as recorded by the input converter; [`input-schema.md`](input-schema.md)), plus SHA-256 and row count of the deduplicated canonical table |
| `env_id` | Docker image digest + SHA-256 of the lock file |
| `run_id` | `<UTC start, compact>-<protocol commit short>-<stage>` |

Run manifest `runs/<run_id>/manifest.json` (local; scrubbed copy publishable as class P1):

* `run_id`, `protocol_id`, Git commit and a clean-tree flag (runs from a dirty tree are refused);
* `config_id`s, `split_id`, `data_id`, `env_id`, package versions, thread settings, seeds;
* row counts per role and origin, a SHA-256 of the fitting row indices per origin, and the latest batch closing time
  among them (must precede the origin);
* per-fit wall-clock, convergence and cap-bound warnings, failures;
* start and end time in UTC; platform string without host or user names.

Each results row references `(run_id, config_id, split_id, data_id)`, so `apc report-tables --run-id <id>` regenerates
any table and `apc manifest verify` proves the inputs are unchanged.

## 5. Figures for the report and siniukov.com

One plotting module renders both outputs from the same aggregate CSV: vector PDF/SVG for LaTeX (embedded fonts,
single-column 3.4 in and double-column 7 in widths, text ≥ 8 pt) and a Vega-Lite spec plus CSV for an interactive
website component.

Accessibility for every web component: Okabe–Ito palette with distinct marker shapes (colour never carries meaning
alone); a one-sentence text summary and a data-table toggle; keyboard-focusable marks with ARIA labels; SVG `<title>`
and `<desc>`; text contrast ≥ 4.5 : 1; no essential number shown only on hover; no animation when
`prefers-reduced-motion` is set.

### Figure 1: temporal split diagram

| Aspect | Specification |
|---|---|
| Form | Top: rows per 2-hour block (bars, b0–b14; b14 is closed at 2018-11-02 06:00:00 and includes its 2 boundary rows) with positives overlaid. Bottom: one lane per role (warm-up; folds 1–3 with fitting span from 02:05, gap block and validation block; assessment windows 1–6 with fitting span, gap block and scored block) |
| x-axis | UTC time, 2018-11-01 00:00 → 2018-11-02 06:00 (block boundaries); secondary axis in Oslo time (UTC+1) |
| y-axis | Top: rows per block (count); bottom: role lanes |
| Marks | Gap blocks hatched, with the caption explaining that a batch closes 300 s after it ends, so the block before each origin is never fitted there; dashed line at about 20:20 labelled "old test tail began (reused)", rounded to the minute because the exact second is a row's view time (P2(b)); block boundaries are design values; every plotted count stays at block level (P1, section 6) |
| Counts | Rows, positives and articles per block in the data table |
| Uncertainty | None (counts) |
| Source | `results/split-timeline-v1.0.csv`: block, start_utc, end_utc, closes_utc, closed_end, role per fold and window (fit / gap / validate / score), rows, positives, negatives, articles, unseen rows per window |

### Figure 2: paired gains from reader features

| Aspect | Specification |
|---|---|
| Form | Forest plot: one row per contrast, fixed order Δ_cos (primary, emphasized), Δ_pers (key secondary), Δ_cos,swap, Δ_swap (swap rows labelled with their identity-fallback rate), Δ_meta, Δ_prof, Δ_cap; second panel Δ_ctx, Δ_pop, Δ_content |
| x-axis | Difference in window-stratified ROC AUC (unitless), "ΔAUC, paired on the same impressions"; zero line; shaded band ±0.005 labelled "research threshold" |
| Groups | All / seen / unseen articles, distinct shapes and colours |
| Uncertainty | 95 % percentile intervals, paired article-cluster bootstrap, B = 2000, seed 20181102 |
| Counts | Rows, positives, negatives and article clusters per slice, shown in the legend |
| Caption caveats | Predictive value under L2 logistic regression and this protocol; collector's eligible population (late-click exclusion); profile-derived features, including the cosines, built from the later article cache (U13); protocol-locked re-analysis of previously explored data |
| Source | `results/paired-gains-v1.0.csv`: contrast, family, slice, estimate, ci_low, ci_high, se, share_le_0, n_rows, n_pos, n_neg, n_articles, B, seed, label (primary/secondary/exploratory), sparse_flag, run_id, config_ids |

### Figure 3: fold stability (default) and reliability (report appendix)

| Aspect | 3a fold stability | 3b reliability |
|---|---|---|
| Form | Per-window points with error bars for Δ_cos and Δ_pers; development folds V1–V3 hollow ("development"), assessment windows 1–6 filled; pooled estimate as a line with its interval band | Reliability diagram for arms Dm, Dc, D and the Track S winner, with a marginal histogram of predicted probabilities |
| x-axis | Window start (UTC) | Mean predicted population-scale probability per bin, log scale 0.1 %–30 % |
| y-axis | ΔAUC (unitless), zero line | Observed weighted click rate per bin, log scale, diagonal reference |
| Size / bins | Point area ∝ positive–negative pairs | 10 bins at weighted quantiles; histogram of `Σω` per bin |
| Uncertainty | Per-window 95 % article-cluster bootstrap intervals | Per-bin 95 % bootstrap intervals |
| Caption caveats | Development points are mildly optimistic for the selected configurations | Independent negative retention assumed; late clickers excluded; base rate is an upper bound |
| Source | `results/window-deltas-v1.0.csv`: contrast, window, role, start_utc, auc_a, auc_b, delta, ci_low, ci_high, n_pos, n_neg, n_articles, pair_weight, sparse_flag | `results/calibration-bins-v1.0.csv`: arm, bin, p_low, p_high, mean_pred, obs_rate, ci_low, ci_high, weight_sum, n_rows, n_pos |

## 6. Data manifest for a future download link

Files would be served at `https://siniukov.com/aftenposten-click-prediction/<file-name>.<extension>`, backed by S3 and
CloudFront. File names carry a version, `<stem>-v<major>.<minor>.<extension>`; a published file is immutable and any
change gets a new version. Infrastructure, uploads and permission decisions belong to the publication phase.

The manifest `results/data-manifest-v1.0.json` lists one entry per file:

```json
{
  "manifest_version": "1.0",
  "project": "aftenposten-click-prediction",
  "base_url": "https://siniukov.com/aftenposten-click-prediction/",
  "protocol_id": "protocol-v1@<commit>",
  "files": [
    {
      "file_name": "paired-gains-v1.0.csv",
      "url": "https://siniukov.com/aftenposten-click-prediction/paired-gains-v1.0.csv",
      "sha256": "", "bytes": 0, "media_type": "text/csv", "created_utc": "",
      "run_id": "", "config_ids": [], "split_id": "", "data_id": "",
      "rows": 0,
      "columns": [{"name": "", "type": "", "unit": "", "description": ""}],
      "release_class": "P1",
      "review": {"status": "pending", "reviewer": "", "date": ""},
      "license": "", "notes": ""
    }
  ]
}
```

Publication classes (decided with the protocol). The public release consists of code, methods and the
disclosure-reviewed aggregate results ([`rights.md`](rights.md), [`data-availability.md`](data-availability.md)).
Row-level data, precise timestamps, article-level exports and LDA artefacts each need a separate release decision based
on their contents and provenance.

| Class | Content | Before publication |
|---|---|---|
| P0: public code and methods | Source code, tests, configs, methods (public derivative of the protocol) and artifact-contract documents, LaTeX sources, Dockerfile and lock file | Secret scan of every file; no data files; no embedded credentials or personal account defaults |
| P1: disclosure-reviewed aggregates | Result tables of section 5 and of the protocol (contrasts, per-window metrics, calibration bins, block-level split timeline, coverage counts, fit counts, compute logs), figures, scrubbed run manifests | Disclosure review: suppress or merge any cell with < 10 positives, < 10 negatives or < 3 articles; no count table at a time resolution finer than a 2-hour block (design boundaries and the protocol's summary volume ranges are not count tables); no article keys (publication timestamps identify articles) |
| P2: separate release decision per item | (a) row-level data: per-impression feature tables, per-row predictions, donor maps, profile vectors; (b) precise timestamps: anything finer than a 2-hour block, including view, click and article publication times; (c) article-level exports: per-article aggregates or popularity curves, article keys, article topic vectors; (d) the LDA model and dictionary (derived from Schibsted text; provenance unverified, protocol U6); (e) trained model weights | One decision per item, based on its contents and provenance. Default: not published. For (a) and (b), indirect identification risks: second-level view times; first and last click times, which link rows of a reader (26,717 distinct first-click values in the assessment rows); 10-day topical reading profiles, which can reveal political, religious or health interests; history length and recency patterns; slot × time × article combinations linkable to other logs. For (e), a memorization check |
| P3: never published | The raw extract, the article snapshot, any file of the 2018–2019 code base and its data and model files, credentials, `.env` files | — |
