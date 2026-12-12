"""Data layer (protocol 3.1): read the input directory (public layout apc-input/1, `apc.inputs`), deduplicate exact
full-row duplicates, block ids, batch closing times `A_j`, sampling weights, article keys and checksums.

Row-level arrays never leave the machine: they live in memory or in the git-ignored output directory.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import inputs
from .config import Config

INT_FIELDS = inputs.INT_COLUMNS
VEC_FIELDS = ("art_vec", "older_vec", "recent_vec")
TAGS = "tags"
COLUMNS = list(INT_FIELDS) + [TAGS] + list(VEC_FIELDS)


@dataclass
class Table:
    """Column store of extract rows in file order. `cols` holds the raw fields; derived bookkeeping is attached by
    `derive`. `uid` is a test-only stable identity that survives row insertions and deletions."""
    cols: dict
    n: int = field(init=False)

    def __post_init__(self):
        self.n = len(self.cols["t"])

    def __getitem__(self, k):
        return self.cols[k]

    def __contains__(self, k):
        return k in self.cols

    def take(self, idx) -> "Table":
        idx = np.asarray(idx)
        return Table({k: v[idx] for k, v in self.cols.items()})

    def raw(self) -> "Table":
        return Table({k: self.cols[k] for k in COLUMNS + (["uid"] if "uid" in self.cols else [])})


def empty_columns(n: int) -> dict:
    cols = {k: np.zeros(n, dtype=np.int64) for k in INT_FIELDS}
    cols[TAGS] = np.zeros((n, 7), dtype=np.int64)
    for k in VEC_FIELDS:
        cols[k] = np.zeros((n, 100), dtype=np.float32)
    return cols


def read_table(data_dir) -> Table:
    """The impressions of an apc-input/1 directory as a raw table (source order, duplicates kept)."""
    return Table(inputs.read_impressions(data_dir))


def row_bytes(tab: Table, i: int, fields=COLUMNS) -> bytes:
    parts = []
    for k in fields:
        v = tab.cols[k][i]
        parts.append(np.ascontiguousarray(v).tobytes() if np.ndim(v) else np.int64(v).tobytes())
    return b"".join(parts)


def full_row_keys(tab: Table) -> list:
    """Exact full-row identity: concatenated bytes of every field and vector (protocol 3.1 rule 2)."""
    ints = np.stack([tab.cols[k].astype("<i8") for k in INT_FIELDS], axis=1)
    tags = tab.cols[TAGS].astype("<i8")
    vecs = [np.ascontiguousarray(tab.cols[k].astype("<f4")) for k in VEC_FIELDS]
    return [ints[i].tobytes() + tags[i].tobytes() + b"".join(v[i].tobytes() for v in vecs) for i in range(tab.n)]


def deduplicate(tab: Table):
    """Keep the first occurrence in file order of every exact full-row duplicate. Returns (table, kept index,
    removed index)."""
    seen = {}
    keep = np.ones(tab.n, dtype=bool)
    for i, key in enumerate(full_row_keys(tab)):
        h = hashlib.blake2b(key, digest_size=16).digest()
        if h in seen:
            if row_bytes(tab, seen[h]) != row_bytes(tab, i):  # pragma: no cover - 128-bit collision
                raise RuntimeError("hash collision in deduplication")
            keep[i] = False
        else:
            seen[h] = i
    kept = np.flatnonzero(keep)
    return tab.take(kept), kept, np.flatnonzero(~keep)


def derive(tab: Table, cfg: Config) -> Table:
    """Attach bookkeeping columns (protocol 4.2 'keys and bookkeeping'): row_id, block, A, omega, article key code,
    profile and click flags. Never model inputs by themselves."""
    clk = cfg.clock
    c = tab.cols
    t = c["t"]
    if np.any(np.diff(t) < 0):
        raise ValueError("extract is not sorted by view time")
    c["row_id"] = np.arange(tab.n, dtype=np.int64)
    c["block"] = clk.block_of(t)
    c["A"] = clk.closing_of_block(c["block"])
    rho = float(cfg["data"]["negative_retention"])
    c["omega"] = np.where(c["y"] == 1, 1.0, 1.0 / rho)
    keys = c["created"].astype(np.int64) * (1 << 32) + c["published"].astype(np.int64)
    _, c["article"] = np.unique(keys, return_inverse=True)
    c["has_older"] = (c["older_vec"][:, 0] != -1).astype(np.int8)
    c["has_recent"] = (c["recent_vec"][:, 0] != -1).astype(np.int8)
    c["has_click"] = (c["last_click"] != 0).astype(np.int8)
    return tab


def table_sha256(tab: Table) -> str:
    """SHA-256 of the canonical (deduplicated) table: every raw column in a fixed order and dtype."""
    h = hashlib.sha256()
    for k in INT_FIELDS:
        h.update(np.ascontiguousarray(tab.cols[k].astype("<i8")).tobytes())
    h.update(np.ascontiguousarray(tab.cols[TAGS].astype("<i8")).tobytes())
    for k in VEC_FIELDS:
        h.update(np.ascontiguousarray(tab.cols[k].astype("<f4")).tobytes())
    return h.hexdigest()


def input_checksums(data_dir: Path, cfg: Config) -> dict:
    """Identity of the input files. For a directory converted from other files, the SHA-256 values of those source
    files as recorded by the converter in input.json (`source.checksums`); otherwise those of the directory's own data
    files. The loader verifies the directory's own files against input.json and recomputes the canonical table hash
    (`table_sha256`), which does not depend on the file format."""
    meta = inputs.read_meta(data_dir)
    src = (meta.get("source") or {}).get("checksums")
    return dict(src) if src else dict(meta["sha256"])


@dataclass
class Dataset:
    raw: Table            # as read, source order, before deduplication (audit only)
    table: Table          # deduplicated canonical table with bookkeeping
    removed: np.ndarray   # indices (into raw) of removed duplicates
    checksums: dict       # input identity (see input_checksums)
    table_sha: str
    source: str
    input_files: dict = field(default_factory=dict)   # SHA-256 of the apc-input/1 files read

    @property
    def data_id(self) -> str:
        blob = "|".join(f"{k}:{v}" for k, v in sorted(self.checksums.items()))
        blob += f"|table:{self.table_sha}|rows:{self.table.n}"
        return hashlib.sha256(blob.encode()).hexdigest()


def load_dataset(cfg: Config, data_dir=None, source="real") -> Dataset:
    """Read and validate the input directory, deduplicate and derive."""
    data_dir = Path(data_dir) if data_dir else cfg.data_dir()
    raw = read_table(data_dir)
    checksums = input_checksums(data_dir, cfg)
    table, _, removed = deduplicate(raw)
    table = derive(table, cfg)
    return Dataset(raw=raw, table=table, removed=removed, checksums=checksums, table_sha=table_sha256(table),
                   source=source, input_files=dict(inputs.read_meta(data_dir)["sha256"]))
