"""Build the download package and its manifest (v1.0.4) from the reviewed aggregate release v1.0.

The reviewed data manifest `results/data-manifest-v1.0.json` is not changed. This script writes a derivative:

* `release/aftenposten-click-prediction-aggregates-v1.0.zip`: the nine reviewed CSV files, the v1.0 data manifest
  and a short README with the licence and attribution, stored uncompressed with fixed timestamps so that the archive
  is byte-reproducible;
* `release/download-manifest-v1.0.4.json`: one entry per downloadable file with its public URL, canonical URL, object
  key, byte length, SHA-256, media type, format, scope, version, access tier, licence, release status and source,
  plus the differences from the earlier manifests.

It reads, but does not build, `release/aftenposten-click-prediction-report-v1.0.pdf` (`make -C report release`).

Every object key is versioned and immutable once uploaded. Nothing is uploaded: the files are not online until the
owner decides to publish them, and the URLs below are planned destinations.

    python scripts/build_download_manifest.py           # write
    python scripts/build_download_manifest.py --check   # rebuild in memory and compare with the committed files
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
OUT = REPO / "release"
PREFIX = "aftenposten-click-prediction"
PUBLIC_BASE = f"https://www.siniukov.com/{PREFIX}/"     # the citation form requested by the owner
CANONICAL_BASE = f"https://siniukov.com/{PREFIX}/"      # the site's canonical host
DOWNLOAD_HOST = "downloads.siniukov.com"                 # planned branded download host of the website
VERSION = "1.0.4"
BUNDLE = f"{PREFIX}-aggregates-v1.0.zip"
REPORT = f"{PREFIX}-report-v1.0.pdf"
ZIP_TIME = (2026, 12, 9, 0, 0, 0)
STATUS = "candidate: not online; publication and upload await a separate decision by the author"
LICENSE = {
    "name": "Creative Commons Attribution 4.0 International",
    "spdx": "CC-BY-4.0",
    "version": "4.0",
    "uri": "https://creativecommons.org/licenses/by/4.0/",
    "legal_code": "https://creativecommons.org/licenses/by/4.0/legalcode",
    "status": "terms approved by the author on 2026-12-09; the files are not online yet",
    "applies_to": ("the aggregate tables, the data manifest, the figures and the report of this release (the "
                   "author's own material)"),
    "not_covered": ("the original logs and extract, the article snapshot, the topic model, model weights, "
                    "institution-owned material, third-party fonts embedded in figures and the report (see "
                    "third_party_notices) and the analysis code (licensed separately in the repository)"),
}
ATTRIBUTION = ("Siniukov, Dmytro (2026). Aftenposten click prediction: aggregate results, data release v1.0 "
               "(protocol-locked re-analysis of previously explored data). "
               f"{PUBLIC_BASE}{BUNDLE}. Licensed under CC BY 4.0 ({LICENSE['uri']}).")
REPORT_ATTRIBUTION = ("Siniukov, Dmytro (2026). Does reader-article topical alignment add click signal? Public "
                      f"research report v1.0. {PUBLIC_BASE}{REPORT}. Licensed under CC BY 4.0 ({LICENSE['uri']}).")
THIRD_PARTY_NOTICES = [
    {"material": "DejaVu Sans glyphs (Bitstream Vera and Arev licences; DejaVu changes public domain)",
     "where": "every SVG and PDF figure and the figures of the report",
     "notice": "LICENSES/DejaVu-fonts.txt in the project repository"},
    {"material": "Latin Modern fonts (GUST Font License)", "where": "the report PDF",
     "notice": "THIRD_PARTY_NOTICES.md in the project repository"},
]
ACCESS_TIER = 0   # tier 0 = open: direct download, no challenge (access_policy below)
MEDIA = {".csv": "text/csv; charset=utf-8", ".json": "application/json", ".zip": "application/zip",
         ".svg": "image/svg+xml", ".pdf": "application/pdf"}
FIGURES = ["figure-1-split-timeline", "figure-2-paired-gains", "figure-3a-window-stability", "figure-3b-reliability",
           "figure-4-sensitivity"]
BUNDLE_README = """Aftenposten click prediction: aggregate release v1.0
protocol-locked re-analysis of previously explored data

Nine aggregate tables (CSV, UTF-8) and their data manifest. Every published cell has at least 10 clicked and
10 unclicked impressions from at least 3 articles; withheld values are blank cells. No row-level data, article
keys, reader identifiers or data timestamps finer than the two-hour design blocks are included.

Column definitions: data-manifest-v1.0.json. Method, protocol and limitations: the project repository and the
public research report ({report}).

License: {license_name} ({license_spdx}), {license_uri}
The licence covers these tables and the manifest. It does not cover the original logs, the article snapshot,
the topic model or any other material that is not in this archive.

Attribution: {attribution}
"""

def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def bundle_bytes(manifest: dict) -> bytes:
    """A deterministic ZIP: sorted entries, fixed timestamps and permissions, no compression."""
    buf = io.BytesIO()
    names = sorted([e["file_name"] for e in manifest["files"]] + ["data-manifest-v1.0.json"])
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        for name in ["README.txt", *names]:
            if name == "README.txt":
                data = BUNDLE_README.format(report=PUBLIC_BASE + REPORT, license_name=LICENSE["name"],
                                            license_spdx=LICENSE["spdx"], license_uri=LICENSE["uri"],
                                            attribution=ATTRIBUTION).encode()
            else:
                data = (RESULTS / name).read_bytes()
            info = zipfile.ZipInfo(f"{PREFIX}-aggregates-v1.0/{name}", date_time=ZIP_TIME)
            info.external_attr = 0o644 << 16
            info.create_system = 3
            z.writestr(info, data)
    return buf.getvalue()


def entry(name: str, data: bytes, fmt: str, scope: str, scientific: bool, source: str) -> dict:
    return {
        "file_name": name, "url": PUBLIC_BASE + name, "canonical_url": CANONICAL_BASE + name,
        "object_key": f"{PREFIX}/{name}", "bytes": len(data), "sha256": sha256(data),
        "media_type": MEDIA[Path(name).suffix], "format": fmt, "scope": scope, "version": "1.0",
        "access_tier": ACCESS_TIER, "license": LICENSE["spdx"], "release_status": STATUS,
        "scientific_input": scientific, "source": source,
        "cache_control": "public, max-age=31536000, immutable",
    }


def build() -> dict[str, bytes]:
    v10_path = RESULTS / "data-manifest-v1.0.json"
    v10_bytes = v10_path.read_bytes()
    v10 = json.loads(v10_bytes)
    files = []
    for e in v10["files"]:
        data = (RESULTS / e["file_name"]).read_bytes()
        if sha256(data) != e["sha256"] or len(data) != e["bytes"]:
            raise SystemExit(f"{e['file_name']} does not match the reviewed v1.0 manifest")
        files.append(entry(e["file_name"], data, "CSV (UTF-8, header row)",
                           "aggregate table, P1 disclosure-reviewed (release v1.0)", True, f"results/{e['file_name']}"))
    files.append(entry("data-manifest-v1.0.json", v10_bytes, "JSON",
                       "reviewed data manifest of release v1.0 (columns, runs, hashes)", True,
                       "results/data-manifest-v1.0.json"))
    for stem in FIGURES:
        for ext, fmt in ((".svg", "SVG"), (".pdf", "PDF (fonts embedded)")):
            name = f"{stem}-v1.0{ext}"   # versioned object name; content byte-identical to the reviewed file
            data = (RESULTS / "figures" / (stem + ext)).read_bytes()
            files.append(entry(name, data, fmt, "figure rendered from the release CSV files (reviewed)", False,
                               f"results/figures/{stem}{ext}"))
    bundle = bundle_bytes(v10)
    files.append(entry(BUNDLE, bundle, "ZIP (stored, fixed timestamps)",
                       "the nine CSV files, the v1.0 data manifest and a README", True,
                       f"release/{BUNDLE}"))
    files[-1]["built_by"] = "scripts/build_download_manifest.py (byte-reproducible; --check rebuilds it)"
    report_path = OUT / REPORT
    if not report_path.exists():
        raise SystemExit(f"release/{REPORT} is missing: run `make -C report release` first")
    files.append(entry(REPORT, report_path.read_bytes(), "PDF (fonts embedded)",
                       "public research report v1.0, built from the release CSV files", False, f"release/{REPORT}"))
    files[-1]["built_by"] = "make -C report release (deterministic for TeX Live 2026; make -C report check compares)"
    files[-1]["attribution"] = REPORT_ATTRIBUTION
    manifest = {
        "manifest_version": VERSION,
        "project": PREFIX,
        "label": "protocol-locked re-analysis of previously explored data",
        "release_status": STATUS,
        "availability": "not online: the URLs are planned destinations, not live links",
        "base_url": PUBLIC_BASE,
        "canonical_base_url": CANONICAL_BASE,
        "url_policy": (
            f"Cite and link the www form {PUBLIC_BASE}<file>. Planned routing: the www form "
            f"answers 301 to the canonical apex form {CANONICAL_BASE}<file>, which answers 302 to "
            f"https://{DOWNLOAD_HOST}/{PREFIX}/<file>, the project's branded download host; it serves the same "
            "immutable object from private storage. Use a client that follows redirects (curl -L) and check the "
            "SHA-256 below. No other host name is part of this interface."),
        "access_policy": {
            "tier_0": "open: every file in this manifest (largest under 1 MB); direct download, no challenge.",
            "tier_1": ("gated (none in this release): files that are large or costly to serve would need a "
                       "one-time browser confirmation that returns a short-lived link for that file, usable "
                       "from curl or Docker; never required in builds or notebooks."),
            "row_level_data": "not distributed; not listed in this manifest.",
        },
        "attribution": ATTRIBUTION,
        "license": LICENSE,
        "third_party_notices": THIRD_PARTY_NOTICES,
        "protocol_id": v10["protocol_id"],
        "derived_from": {"file": "results/data-manifest-v1.0.json", "manifest_version": v10["manifest_version"],
                         "sha256": sha256(v10_bytes), "base_url": v10["base_url"]},
        "differences": [
            "From v1.0: base_url uses the requested www form; the apex form is kept as canonical_url per file.",
            "From v1.0: each of the nine CSV files is byte-identical (same SHA-256 and size); scientific inputs "
            "are unchanged.",
            "From v1.0: new per-file fields canonical_url, object_key, format, scope, version, access_tier, "
            "license, release_status, scientific_input, source and cache_control.",
            "From v1.0: new downloadable files: the v1.0 data manifest itself, the five reviewed figures (SVG and "
            "PDF under versioned names <figure>-v1.0.<ext>, byte-identical to results/figures/), a "
            "byte-reproducible ZIP bundle and the public research report (PDF).",
            "From the unpublished v1.0.1 candidate: CC BY 4.0 replaces the pending licence (manifest, per file "
            "and in the ZIP README, so the ZIP's bytes changed before any upload); access tiers, third-party "
            "notices, availability and the report were added; url_policy describes the planned branded download "
            "host.",
            "From the unpublished v1.0.2 candidate: url_policy now states both planned redirects (301 from www to "
            "the apex, then 302 to the download host); files, sizes and SHA-256 are unchanged.",
            "From the unpublished v1.0.3 candidate: url_policy no longer cites a design record of the website's "
            "private repository; files, sizes and SHA-256 are unchanged.",
        ],
        "files": files,
    }
    text = json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
    return {BUNDLE: bundle, f"download-manifest-v{VERSION}.json": text.encode()}


INPUTS = {REPORT}   # files in release/ that this script reads but does not write


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed files instead of writing")
    args = ap.parse_args(argv)
    outputs = build()
    if args.check:
        bad = [n for n, b in outputs.items() if not (OUT / n).exists() or (OUT / n).read_bytes() != b]
        for n in bad:
            print(f"FAIL  release/{n} differs from a fresh build")
        stale = sorted(p.name for p in OUT.iterdir() if p.name not in outputs and p.name not in INPUTS)
        for n in stale:
            print(f"FAIL  release/{n} is not produced by this script (stale output?)")
        print("PASS  download package and manifest are reproducible" if not (bad or stale) else "")
        return 1 if bad or stale else 0
    OUT.mkdir(exist_ok=True)
    for n, b in outputs.items():
        (OUT / n).write_bytes(b)
        print(f"wrote release/{n} ({len(b)} bytes, sha256 {sha256(b)[:16]}…)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
