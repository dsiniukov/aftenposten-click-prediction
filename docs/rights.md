# Rights and licensing

Each category of material is licensed separately. In the table, the terms column gives the terms the author has
approved. The online column says where the material is publicly available; approved terms alone do not make it
available.

| Material | Files | Terms | Basis | Online |
|---|---|---|---|---|
| Aggregate results, data release v1.0 | `results/*.csv`, `results/data-manifest-v1.0.json`, `results/tables/`, `derived/web-data-v1.0.json`, `release/*` | **CC BY 4.0** (approved by the author, 2026-12-09) | Computed by the author from the extract. Every cell passed the disclosure review ([`disclosure-review.md`](disclosure-review.md)). The author has confirmed that Schibsted permits publication of this aggregate release | In this repository since 2026-12-11; the planned download addresses are not live yet |
| Figures of the current study | `results/figures/*`, `results/*.vl.json`, `docs/assets/*.svg`, report figures | **CC BY 4.0** (approved, 2026-12-09) | Drawn by the author's code from the aggregate CSV files; no publisher material, logos or screenshots | In this repository since 2026-12-11 |
| Documentation and report of the current study | `README.md`, `docs/*.md`, `report/` (LaTeX sources, generated numbers and figures, PDF), notebook text and outputs | **CC BY 4.0** (approved, 2026-12-09) | Written by the author. `docs/methods-v1.md` is the author's abridged derivative of the author's own frozen protocol | In this repository since 2026-12-11 |
| Analysis code written in 2026 | `src/apc/`, `scripts/`, `tests/`, `docker/`, `.github/`, `configs/`, `report/Makefile`, `report/make_numbers.py`, notebook code cells, build and configuration files (`pyproject.toml`, requirements files, Docker and Git settings) | **MIT** (`LICENSE`; confirmed by the author, 2026-12-11) | Written by the author in 2026. The software licence is decided separately from the data and documentation licence | In this repository since 2026-12-11 |
| Third-party software | Python packages pinned in the lock files, the `python:3.13-slim` base image, the TeX distribution used to build the report | Their own licences | Not redistributed: installed at build time. The lock files list names, versions and hashes only | — |
| Fonts embedded in figures | DejaVu Sans glyph outlines (SVG paths) and embedded subsets (PDF), shipped with Matplotlib 3.11.2 | Bitstream Vera and Arev font licences; DejaVu changes are in the public domain | Notice reproduced in [`LICENSES/DejaVu-fonts.txt`](../LICENSES/DejaVu-fonts.txt), identical to Matplotlib 3.11.2's `LICENSE_DEJAVU` (SHA-256 `d75938de…`), and in the download package | — |
| Fonts embedded in the report PDF | See [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) | Their own licences | Embedded subsets only | — |
| Names | "Aftenposten", "Schibsted", "KTH" | Named factually, to describe the data source and the origin of the project | No logos. The naming implies no endorsement by these organisations, no approval of a degree and no publication of the original research by them | — |

## How to attribute (CC BY 4.0)

Licence: Creative Commons Attribution 4.0 International, <https://creativecommons.org/licenses/by/4.0/> (version 4.0).

> Siniukov, Dmytro (2026). *Aftenposten click prediction: aggregate results, data release v1.0* (protocol-locked
> re-analysis of previously explored data). https://www.siniukov.com/aftenposten-click-prediction/aftenposten-click-prediction-aggregates-v1.0.zip.
> Licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

If you change the material (for example by re-plotting a subset), say so: "Adapted from …". The address above is the
planned citation address and becomes valid only when the release is published.

## Not included, and not licensed

The licences above cover only the files listed. They do not cover:

* the original logs, the labelled extract, the article snapshot, the topic model and its vocabulary;
* the 2018–2019 code, data, model weights and reports;
* material owned by an institution or a company, for example degree-project documents, templates or logos;
* fonts and third-party software, beyond their own licences.

The two file-format readers derived from the 2018–2019 code base are not part of this repository. They stay in the
author's private input adapter (see [`input-schema.md`](input-schema.md)), and no rights are granted for them.
