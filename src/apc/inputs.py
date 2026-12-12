"""Public input layout `apc-input/1` (docs/input-schema.md): the only data format this package reads.

An input directory holds four files:

* `impressions.npz`: one row per logged teaser impression, in source order and before deduplication;
* `articles.npz`: `published` and `updated` (Unix seconds) of every article record of the later article snapshot,
  used only by the aggregate U13 check;
* `sections.json`: section id (string) -> section label;
* `input.json`: schema name, row counts, SHA-256 of the three files above, and optional provenance of the files the
  directory was converted from.

Arrays are plain NumPy `.npy` members of an uncompressed zip, read with `numpy.load(allow_pickle=False)`, so loading
never executes code. The writer stores members in a fixed order with a fixed timestamp, so equal arrays give equal
bytes. The real inputs of the study are converted to this layout by the owner's private adapter (see
docs/input-schema.md); synthetic inputs are written here directly by `apc.synthetic`.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

SCHEMA = "apc-input/1"
IMPRESSIONS, ARTICLES, SECTIONS, META = "impressions.npz", "articles.npz", "sections.json", "input.json"
DATA_FILES = (IMPRESSIONS, ARTICLES, SECTIONS)

# name: (dtype, per-row shape). Integer fields are Unix seconds, counts, ids or 0/1 flags (see docs/input-schema.md).
INT_COLUMNS = ("t", "y", "slot", "last_click", "avg_click", "first_click", "created", "published", "updated",
               "lifetime", "hotness", "section", "history_length")
IMPRESSION_COLUMNS = {**{k: ("<i8", ()) for k in INT_COLUMNS}, "tags": ("<i8", (7,)),
                      "art_vec": ("<f4", (100,)), "older_vec": ("<f4", (100,)), "recent_vec": ("<f4", (100,))}
ARTICLE_COLUMNS = {"published": ("<i8", ()), "updated": ("<i8", ())}
ZIP_TIME = (1980, 1, 1, 0, 0, 0)


class InputError(ValueError):
    """The directory does not follow apc-input/1."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_npz(path: Path, arrays: dict, spec: dict) -> None:
    """Deterministic, uncompressed .npz: members in the order of `spec`, fixed timestamp, no pickled objects."""
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, (dtype, shape) in spec.items():
            arr = np.ascontiguousarray(np.asarray(arrays[name]).astype(dtype, copy=False))
            info = zipfile.ZipInfo(f"{name}.npy", date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            with zf.open(info, "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, arr, allow_pickle=False)
    tmp.replace(path)


def _read_npz(path: Path, spec: dict) -> dict:
    try:
        with np.load(path, allow_pickle=False) as z:
            names = set(z.files)
            if names != set(spec):
                raise InputError(f"{path.name}: members {sorted(names)} differ from {sorted(spec)}")
            out = {k: z[k] for k in spec}
    except (OSError, zipfile.BadZipFile) as e:
        raise InputError(f"{path.name}: not a readable .npz file ({e})") from e
    except ValueError as e:     # object arrays need allow_pickle and are refused
        raise InputError(f"{path.name}: {e}") from e
    n = None
    for k, (dtype, shape) in spec.items():
        a = out[k]
        if a.dtype != np.dtype(dtype):
            raise InputError(f"{path.name}:{k}: dtype {a.dtype}, expected {np.dtype(dtype)}")
        if a.ndim != 1 + len(shape) or tuple(a.shape[1:]) != shape:
            raise InputError(f"{path.name}:{k}: shape {a.shape}, expected (n, {', '.join(map(str, shape))})"
                             if shape else f"{path.name}:{k}: shape {a.shape}, expected (n,)")
        n = len(a) if n is None else n
        if len(a) != n:
            raise InputError(f"{path.name}:{k}: {len(a)} rows, other columns have {n}")
    return out


def write_inputs(out_dir, impressions: dict, articles: dict, sections: dict, source: dict | None = None) -> Path:
    """Write an apc-input/1 directory. `sections` maps section id (int) to label; `source` is optional provenance
    (for example {"description": ..., "checksums": {file: sha256}}) recorded verbatim in input.json."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    _write_npz(d / IMPRESSIONS, impressions, IMPRESSION_COLUMNS)
    _write_npz(d / ARTICLES, articles, ARTICLE_COLUMNS)
    labels = {str(int(k)): str(v) for k, v in sorted(sections.items(), key=lambda kv: int(kv[0]))}
    (d / SECTIONS).write_text(json.dumps(labels, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = {"schema": SCHEMA, "rows": int(len(impressions["t"])), "articles": int(len(articles["published"])),
            "sections": len(labels), "sha256": {f: sha256_file(d / f) for f in DATA_FILES}}
    if source:
        meta["source"] = source
    (d / META).write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return d


def read_meta(in_dir) -> dict:
    d = Path(in_dir)
    if not (d / META).is_file():
        raise InputError(f"{d}: no {META}; expected an {SCHEMA} directory (docs/input-schema.md)")
    meta = json.loads((d / META).read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA:
        raise InputError(f"{META}: schema {meta.get('schema')!r}, expected {SCHEMA!r}")
    for f in DATA_FILES:
        if not (d / f).is_file():
            raise InputError(f"{d}: missing {f}")
        got = sha256_file(d / f)
        if got != meta["sha256"].get(f):
            raise InputError(f"{f}: SHA-256 {got[:12]}… differs from {META}")
    return meta


def read_impressions(in_dir) -> dict:
    """Validated impression columns in source order (checksums, schema, dtypes, shapes and value rules)."""
    d = Path(in_dir)
    meta = read_meta(d)
    cols = _read_npz(d / IMPRESSIONS, IMPRESSION_COLUMNS)
    n = len(cols["t"])
    if n != meta["rows"]:
        raise InputError(f"{IMPRESSIONS}: {n} rows, {META} says {meta['rows']}")
    if not np.isin(cols["y"], (0, 1)).all():
        raise InputError("y must be 0 or 1")
    if n and np.any(np.diff(cols["t"]) < 0):
        raise InputError("rows must be in non-decreasing order of t (source order)")
    if np.any(cols["tags"] < -1):
        raise InputError("tags must be ids >= 0 or the padding value -1")
    for k in ("art_vec", "older_vec", "recent_vec"):
        if not np.isfinite(cols[k]).all():
            raise InputError(f"{k}: non-finite values")
    return cols


def read_articles(in_dir) -> tuple[dict, dict]:
    """(article columns, section labels {int id: label}) for the U13 check and table labels."""
    d = Path(in_dir)
    meta = read_meta(d)
    arts = _read_npz(d / ARTICLES, ARTICLE_COLUMNS)
    if len(arts["published"]) != meta["articles"]:
        raise InputError(f"{ARTICLES}: {len(arts['published'])} records, {META} says {meta['articles']}")
    labels = json.loads((d / SECTIONS).read_text(encoding="utf-8"))
    return arts, {int(k): v for k, v in labels.items()}


def validate(in_dir) -> dict:
    """Validate every file; returns a summary (no row-level values)."""
    meta = read_meta(in_dir)
    cols = read_impressions(in_dir)
    arts, labels = read_articles(in_dir)
    return {"schema": SCHEMA, "rows": len(cols["t"]), "positives": int(cols["y"].sum()),
            "articles": len(arts["published"]), "sections": len(labels), "sha256": meta["sha256"],
            "source": bool(meta.get("source"))}
