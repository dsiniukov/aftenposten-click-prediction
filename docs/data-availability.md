# Data availability

## Public: aggregate release v1.0

The aggregate tables in `results/` (nine CSV files, the data manifest, the headline table), the figures and chart
specifications rendered from them, and the website data file `derived/web-data-v1.0.json`. Every cell passed the
disclosure rule P1 (at least 10 positives, 10 negatives and 3 articles per reported cell). Values whose release
could let a reader infer a suppressed cell are withheld and left blank. The review is described in
[`disclosure-review.md`](disclosure-review.md).

The same files are packaged as `release/aftenposten-click-prediction-aggregates-v1.0.zip`, described by the download
manifest `release/download-manifest-v1.0.4.json`. Licence: CC BY 4.0 ([`rights.md`](rights.md)). The author has
confirmed that Schibsted permits publication of this aggregate release. That permission does not extend to any other
material.

## Not public

| Material | Reason |
|---|---|
| The labelled extract (one file of 187,314 logged teaser views, 1–2 November 2018) | Row-level behavioural data. Even without identifiers, exact times and profile features can link rows of the same reader |
| The article snapshot ("cache B") and the topic model | Article-level data; rights not cleared for release |
| The converted input directory (`apc-input/1`) and every run directory | Row-level data and per-impression predictions |
| Earlier code, data and model files from 2018–2019 | Outside the scope of this release |

A row-level package would need its own version, licence, disclosure review and written approval from the data owner.
None is planned as part of this release. Work that needs the real inputs can only be run by their holders
([`reproducibility.md`](reproducibility.md), class (c)).
