# Exploratory review draft: the v1.0 report with the December 2026 follow-up

Review draft, not a release. It changes no registered estimate of v1.0, and the released report
`release/aftenposten-click-prediction-report-v1.0.pdf` stays as it is. Entry point: `report-exploratory-review.tex`.

```bash
report/exploratory-followup/build.sh            # compile report/build/exploratory-followup/report-exploratory-review.pdf (git-ignored)
report/exploratory-followup/build.sh --sources  # owner only: first regenerate tables/, generated/ and figures/ from runs/followup
```

| Path | What it is | Source |
|---|---|---|
| `report-exploratory-review.tex` | Part I: the v1.0 text, unchanged except for the title block, the summary heading and the part banners. Part II: the follow-up, plus follow-up limitations, conclusions and reproducibility | This folder |
| `SHA256SUMS-v1.0` | Checksums of the v1.0 report sources that Part I inputs from `report/` (`report.tex` for reference, `generated/numbers.tex`, the five print figures). `build.sh` checks them and never regenerates them | `report/` |
| `followup-*.tex` | Follow-up text (methods, results, limitations, conclusions, summary, reproducibility) | This folder |
| `tables/` | Disclosure-checked aggregate tables of the follow-up (models, contrasts, seeds, tuning grid, learning curve, support) | `scripts/followup_tables.py` from the JSON outputs in `runs/followup/` |
| `generated/followup-numbers.tex` | Every follow-up number of the text, as a macro | `scripts/followup_tables.py` |
| `figures/` | The three follow-up figures (vector PDF, no dates, Okabe–Ito colours) | `scripts/followup_figures.py` from `tables/` |
| `RUNS.env` | Run ids of the follow-up runs | `runs/followup/` (git-ignored, not published) |

Disclosure: every published cell rests on at least 10 clicks, 10 non-clicks and 3 articles; no article keys or
timestamps finer than a two-hour block; extreme-prediction counts and Brier scores are withheld when the extremes come
from fewer than 10 rows or 3 articles (as F5 in v1.0). `scripts/followup_tables.py --check` repeats the checks; the
build runs it.

Code: `src/apc/followup/` (development-only loader, follow-up features, interaction-aware network, stage runner),
`scripts/followup-docker.sh` and `tests/test_followup.py` (synthetic data only). The plan, configuration and run log
are `docs/followup/experiment-plan-2026-12-13.md` and `configs/followup_2026-12.yaml`.
