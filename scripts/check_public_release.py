"""Disclosure and hygiene checks for the public repository's own files, beyond `results/`.

`scripts/review_results.py` checks the reviewed aggregate release in `results/`. This script checks everything else
that would be published: the website data file, README figures, the notebook, the download package and manifest,
docs, code and configuration. It prints only file names, check names and counts, never a matched string.

    python scripts/check_public_release.py            # the working tree (tracked + untracked, ignoring .gitignore'd)
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FAILED: list[str] = []

ISO = re.compile(r"\d{4}-\d{2}-\d{2}[T ](\d{2}):(\d{2})(?::(\d{2}))?")
EPOCH = re.compile(r"(?<![\d.])(1[0-9]{9}|1[0-9]{12})(?![\d.])")
HEX_DIGEST = re.compile(r"\b[0-9a-f]{32,}\b")  # SHA-256 and similar digests: masked before the epoch scan
LOCAL_PATH = re.compile(r"/Users/|/home/[a-z]|\\\\Users\\\\|/private/tmp|/var/folders/")
PUBLIC_CONTACT = "dmytro@siniukov.com"   # the author's confirmed public identity (OI-R06)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# Credential formats and assignments (prose such as "credential-bearing files" is allowed in docs).
KEY_FORMATS = re.compile(r"AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}"
                         r"|xox[baprs]-[A-Za-z0-9-]{10,}|\bAKC[a-zA-Z0-9]{10,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\."
                         r"|://[^/\s:@]+:[^/\s@]+@")
ASSIGNMENT = re.compile(r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key)\s*[:=]\s*['\"][^'\"\s]{6,}['\"]")
# Words that must not appear in data-like files at all (as in review_results.py).
DATA_WORDS = re.compile(r"(?i)(api[_-]?key|password|passwd|secret|token|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY)")
# Internal schema, host and organisation names, stored as SHA-256 digests of the lower-cased token so that the
# names themselves are not published. A dotted name is checked whole and part by part.
INTERNAL_SHA256 = {
    "3589f6a5ec33dc542edbde1d998c7b5f6c71a1387313ebaa29ec5a67e743ee10",
    "896debd5d7f1a46afa78761845ea345d511dbe599c73bbb2910160f5a1814772",
    "aefb6c812934386d9df35f25fddbee2bfdef25bacb11620163e659efe036a3c1",
    "aeff8207c94b716b8a34e451a89a6d5e121c80a6d4f6e2bfd1937f226e10a808",
    "ba20768a02ee5327edff9b2a76019c7b12290a226b93b261d576c7eb7e5cd016",
    "ecf5bd82f7823c7ecbaf08cbe8faa133a02135951e74d4fc2c00e2ea09057914",
}
TOKENS = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*")
FORBIDDEN_SUFFIX = {".tfrecords", ".tfrecord", ".dat", ".pickle", ".pkl", ".npz", ".npy", ".parquet", ".feather",
                    ".h5", ".keras", ".pt", ".pth", ".joblib", ".ckpt", ".pem", ".key"}
FORBIDDEN_DIRS = ("drafts/", "runs/", "data/", "artifacts/", "predictions/", ".venv")
DATA_LIKE = {".json", ".svg", ".ipynb", ".csv", ".txt"}
TEXT = {".md", ".py", ".yaml", ".yml", ".toml", ".json", ".svg", ".ipynb", ".csv", ".txt", ".cff", ".tex", ".in",
        ".lock", ".sh", ".example", ".cfg", ""}
MAX_BYTES = 2_000_000


def check(ok: bool, msg: str) -> None:
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        FAILED.append(msg)


def files() -> list[Path]:
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True)
    if out.returncode != 0:                      # not a git checkout: walk the tree
        return sorted(p for p in REPO.rglob("*") if p.is_file() and ".git" not in p.parts)
    return sorted(REPO / line for line in out.stdout.splitlines() if (REPO / line).is_file())


def internal_names(s: str) -> int:
    hits = 0
    for tok in set(TOKENS.findall(s.lower())):
        for part in {tok, *tok.split(".")}:
            hits += hashlib.sha256(part.encode()).hexdigest() in INTERNAL_SHA256
    return hits


def scan_text(rel: str, s: str, data_like: bool) -> None:
    bad_iso = [m for m in ISO.finditer(s) if m.group(0)[:3] == "201" and
               (int(m.group(2)) % 5 or (m.group(3) or "00") != "00")]
    check(not bad_iso, f"{rel}: data-period timestamps only on the 5-minute design grid ({len(bad_iso)})")
    ep = [m for m in EPOCH.finditer(HEX_DIGEST.sub(" ", s)) if 1514764800 <= int(m.group(0)[:10]) <= 1577836800
          and int(m.group(0)[:10]) % 300]
    check(not ep, f"{rel}: 2018-2019 epoch values only on the 5-minute design grid ({len(ep)})")
    check(not LOCAL_PATH.search(s), f"{rel}: no local paths")
    emails = [m.group(0) for m in EMAIL.finditer(s)
              if not m.group(0).endswith("@users.noreply.github.com") and m.group(0) != PUBLIC_CONTACT]
    check(not emails, f"{rel}: no e-mail addresses ({len(emails)})")
    check(not KEY_FORMATS.search(s) and not ASSIGNMENT.search(s), f"{rel}: no credential formats or assignments")
    check(not internal_names(s), f"{rel}: no internal SQL identifiers, hosts or organisation domains")
    if data_like:
        hits = len(DATA_WORDS.findall(s))
        check(not hits, f"{rel}: no credential-like words in a data file ({hits})")


PDF_STREAM = re.compile(rb"stream\r?\n(.*?)endstream", re.S)
PDF_STRING = re.compile(rb"\((?:\\.|[^\\()])*\)")
PDF_TJ = re.compile(rb"\[((?:\((?:\\.|[^\\()])*\)|[^\]])*)\]\s*TJ")


def pdf_strings(b: bytes) -> str:
    """The literal strings of a PDF (metadata and the text runs that pdfTeX writes), Flate streams decompressed.

    pdfTeX splits words by kerning inside TJ arrays, so the strings of each array are also joined. Spaces are not
    recovered, which is enough for the address, path, credential and timestamp patterns. Glyph-coded text, such as
    Matplotlib's embedded fonts, is not readable this way; those files are checked by scripts/review_results.py.
    """
    chunks = [b]
    for m in PDF_STREAM.finditer(b):
        try:
            chunks.append(zlib.decompressobj().decompress(m.group(1)))
        except zlib.error:
            continue
    out = []
    for c in chunks:
        out.extend(s[1:-1] for s in PDF_STRING.findall(c))
        out.extend(b"".join(s[1:-1] for s in PDF_STRING.findall(m.group(1))) for m in PDF_TJ.finditer(c))
    return b"\n".join(out).decode("latin-1")


def check_notebook(p: Path, rel: str) -> None:
    nb = json.loads(p.read_text(encoding="utf-8"))
    check(nb.get("nbformat") == 4, f"{rel}: nbformat 4")
    outputs = [o for c in nb["cells"] if c["cell_type"] == "code" for o in c.get("outputs", [])]
    errors = [o for o in outputs if o.get("output_type") == "error"]
    check(not errors, f"{rel}: no error outputs")
    meta = json.dumps(nb.get("metadata", {}))
    check("/Users/" not in meta and "/home/" not in meta, f"{rel}: no local paths in notebook metadata")


def check_zip(p: Path, rel: str) -> None:
    z = zipfile.ZipFile(io.BytesIO(p.read_bytes()))
    names = z.namelist()
    check(all(n.startswith(p.stem + "/") for n in names), f"{rel}: every entry under one top-level folder")
    for n in names:
        data = z.read(n)
        name = n.split("/", 1)[1]
        src = REPO / "results" / name
        if src.exists():
            check(data == src.read_bytes(), f"{rel}: {name} byte-identical to results/{name}")
        else:
            check(name == "README.txt", f"{rel}: only README.txt is not a results file")
            scan_text(f"{rel}:{name}", data.decode("utf-8"), data_like=True)


def main() -> int:
    all_files = files()
    rels = [p.relative_to(REPO).as_posix() for p in all_files]
    check(not [r for r in rels if r.startswith(FORBIDDEN_DIRS)], "no private-data, run or draft directories")
    check(not [r for r in rels if Path(r).suffix in FORBIDDEN_SUFFIX], "no data, model, pickle or key files")
    check(not [r for r in rels if Path(r).name.startswith(".env") and r != ".env.example"], "no .env files")
    big = [r for p, r in zip(all_files, rels) if p.stat().st_size > MAX_BYTES]
    check(not big, f"no file above {MAX_BYTES // 1_000_000} MB ({len(big)})")
    for p, rel in zip(all_files, rels):
        if rel.startswith("results/"):
            continue                              # covered by scripts/review_results.py
        if p.suffix == ".zip":
            check_zip(p, rel)
            continue
        if p.suffix == ".pdf":
            b = p.read_bytes()
            check(b"/CreationDate" not in b and b"/ModDate" not in b, f"{rel}: no PDF creation dates")
            scan_text(f"{rel} (PDF strings)", pdf_strings(b), data_like=False)
            continue
        if p.suffix not in TEXT:
            continue
        if rel == "scripts/check_public_release.py" or rel == "scripts/review_results.py":
            continue                              # the checkers hold the patterns themselves
        text = p.read_text(encoding="utf-8", errors="ignore")
        scan_text(rel, text, data_like=p.suffix in DATA_LIKE and not rel.endswith(".lock"))
        if p.suffix == ".ipynb":
            check_notebook(p, rel)
    dockerignore = [l.strip() for l in (REPO / ".dockerignore").read_text().splitlines()]
    check([l for l in dockerignore if l and not l.startswith("#")] == ["*", "!requirements.lock"],
          ".dockerignore admits only requirements.lock to the build context")
    print(f"\n{'all checks passed' if not FAILED else f'{len(FAILED)} check(s) failed'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
