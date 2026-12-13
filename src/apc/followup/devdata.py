"""Restricted input path for the exploratory follow-up: development rows only (blocks b0-b8, view time < 18:00:00).

`apc.data.load_dataset` reads every row of the input directory, including the assessment blocks b9-b14. The
follow-up never calls it. Instead `load_development` reads `impressions.npz` of an apc-input/1 directory
(docs/input-schema.md) member by member without loading whole arrays: rows are stored in non-decreasing order of
view time, so the view-time column is scanned in chunks of `CHUNK` values until the first chunk that holds a view at
or after the cutoff (T0 + 9 * 7200 = 2018-11-01T18:00:00Z, the start of b9). Every other column is then read for the
rows before the cutoff only. No other field of a row at or after the cutoff is decoded, and the value checks of
apc-input/1 are applied to the development rows only. The SHA-256 of each file is still verified against
input.json, which reads the file's bytes but decodes nothing.

The runs of December 2026 used the equivalent reader of the original TFRecord extract in the author's private
repository (the same cutoff rule: stop at the first record at or after 18:00:00; that record's other fields were
never decoded). Both readers give the same development table for the same rows; the plan's change log records the
check.

Boundary rules (protocol 3.1 rule 3): a row at exactly 18:00:00 belongs to b9, so it is excluded together with its
exact duplicate fetched by b8. What the cutoff cannot remove: labels and collector eligibility of b8 rows were
settled by the collector with clicks up to 18:05:00 (batch closing time), so b8 rows (V3) depend on events in the
first five minutes of b9. This lookahead is part of the original data and of the original V3; it is documented, not
removed. The follow-up makes no claim of isolation from all later events (article vectors and reader profiles come
from a cache built months later, U13).
"""
from __future__ import annotations

import hashlib
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import inputs
from ..config import Config
from ..data import COLUMNS, Table, deduplicate, derive, input_checksums, table_sha256

FIRST_ASSESSMENT_BLOCK = 9
CHUNK = 4096                       # view times read per step while looking for the cutoff


class BoundaryViolation(RuntimeError):
    """A follow-up path was handed rows at or after the development cutoff."""


def cutoff_time(cfg: Config) -> int:
    return int(cfg.clock.start(FIRST_ASSESSMENT_BLOCK))


def member_array(path: Path, column: str) -> np.ndarray:
    """Read-only memory map of one `.npy` member of an uncompressed apc-input/1 `.npz` file (nothing is loaded)."""
    path = Path(path)
    with zipfile.ZipFile(path) as zf:
        try:
            info = zf.getinfo(f"{column}.npy")
        except KeyError as e:
            raise inputs.InputError(f"{path.name}: no member {column}.npy") from e
        if info.compress_type != zipfile.ZIP_STORED:
            raise inputs.InputError(f"{path.name}:{column}: compressed member; apc-input/1 stores members uncompressed")
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        local = fh.read(30)
        if local[:4] != b"PK\x03\x04":
            raise inputs.InputError(f"{path.name}:{column}: bad local file header")
        name_len, extra_len = struct.unpack("<HH", local[26:30])
        fh.seek(info.header_offset + 30 + name_len + extra_len)
        version = np.lib.format.read_magic(fh)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
        else:
            raise inputs.InputError(f"{path.name}:{column}: unsupported .npy version {version}")
        offset = fh.tell()
    if dtype.hasobject:
        raise inputs.InputError(f"{path.name}:{column}: object arrays are refused")
    want_dtype, want_shape = inputs.IMPRESSION_COLUMNS[column]
    if dtype != np.dtype(want_dtype) or len(shape) != 1 + len(want_shape) or tuple(shape[1:]) != want_shape:
        raise inputs.InputError(f"{path.name}:{column}: dtype {dtype} shape {shape} differ from apc-input/1")
    if shape[0] == 0:
        return np.zeros(shape, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")


def find_cutoff_row(t: np.ndarray, cutoff: int, chunk: int = CHUNK) -> tuple[int, int]:
    """(number of rows before the cutoff, view times read). Reads `t` in chunks and stops at the first chunk that
    holds a view at or after the cutoff; checks the non-decreasing order of the view times up to that view."""
    n = len(t)
    last = None
    start = 0
    while start < n:
        part = np.asarray(t[start:start + chunk])
        hit = np.flatnonzero(part >= cutoff)
        head = part[: int(hit[0]) + 1] if len(hit) else part
        if (last is not None and head[0] < last) or np.any(np.diff(head) < 0):
            raise inputs.InputError("rows must be in non-decreasing order of t (source order)")
        if len(hit):
            return start + int(hit[0]), start + len(part)
        last = part[-1]
        start += len(part)
    return n, n


@dataclass
class DevDecode:
    raw: Table                 # development rows in source order, before deduplication
    records_read: int          # rows read in full (all before the cutoff)
    stop_record: int | None    # index of the first row at or after the cutoff (only view times were read)
    stop_time_ge_cutoff: bool
    view_times_read: int       # view times read while looking for the cutoff (rows before it included)
    field_names: tuple         # members of impressions.npz (schema audit)


def decode_development(path, cutoff: int, chunk: int = CHUNK) -> DevDecode:
    """Development rows of an apc-input/1 `impressions.npz` file (no checksum check here; see load_development)."""
    path = Path(path)
    with zipfile.ZipFile(path) as zf:
        names = tuple(sorted(n[:-4] for n in zf.namelist() if n.endswith(".npy")))
    if set(names) != set(inputs.IMPRESSION_COLUMNS):
        raise inputs.InputError(f"{path.name}: members {list(names)} differ from apc-input/1")
    t = member_array(path, "t")
    n = len(t)
    k, seen = find_cutoff_row(t, cutoff, chunk)
    cols = {}
    for c in COLUMNS:
        a = member_array(path, c)
        if len(a) != n:
            raise inputs.InputError(f"{path.name}:{c}: {len(a)} rows, t has {n}")
        cols[c] = np.array(a[:k])                  # copy of the development rows only
        del a
    del t
    if not np.isin(cols["y"], (0, 1)).all():
        raise inputs.InputError("y must be 0 or 1")
    if np.any(cols["tags"] < -1):
        raise inputs.InputError("tags must be ids >= 0 or the padding value -1")
    for c in ("art_vec", "older_vec", "recent_vec"):
        if not np.isfinite(cols[c]).all():
            raise inputs.InputError(f"{c}: non-finite values")
    stop = k if k < n else None
    return DevDecode(raw=Table(cols), records_read=k, stop_record=stop, stop_time_ge_cutoff=stop is not None,
                     view_times_read=seen, field_names=names)


def assert_development_only(tab: Table, cfg: Config) -> None:
    """Every follow-up computation calls this on its table: no row at or after the cutoff, no block >= b9."""
    c = cutoff_time(cfg)
    if tab.n and (int(np.max(tab["t"])) >= c):
        raise BoundaryViolation("table holds rows at or after 2018-11-01T18:00:00Z (assessment blocks)")
    if "block" in tab and tab.n and int(np.max(tab["block"])) >= FIRST_ASSESSMENT_BLOCK:
        raise BoundaryViolation("table holds rows of an assessment block (b9-b14)")


@dataclass
class DevDataset:
    table: Table
    raw_rows: int
    removed: np.ndarray
    checksums: dict
    table_sha: str
    cutoff: int
    stop_record: int | None
    field_names: tuple
    source: str

    @property
    def data_id(self) -> str:
        blob = "|".join(f"{k}:{v}" for k, v in sorted(self.checksums.items()))
        blob += f"|dev-table:{self.table_sha}|rows:{self.table.n}|cutoff:{self.cutoff}"
        return hashlib.sha256(blob.encode()).hexdigest()

    def record(self) -> dict:
        return {"source": self.source, "checksums": self.checksums, "dev_table_sha256": self.table_sha,
                "rows": int(self.table.n), "raw_rows": int(self.raw_rows),
                "removed_duplicates": int(len(self.removed)), "cutoff_unix": int(self.cutoff),
                "stop_record": self.stop_record, "field_names": list(self.field_names), "data_id": self.data_id}


def load_development(cfg: Config, data_dir=None, source="real") -> DevDataset:
    """Development rows only, from an apc-input/1 directory whose file checksums match its input.json."""
    data_dir = Path(data_dir) if data_dir else cfg.data_dir()
    meta = inputs.read_meta(data_dir)               # verifies the SHA-256 of every file; decodes nothing
    checksums = input_checksums(data_dir, cfg)
    cut = cutoff_time(cfg)
    dec = decode_development(data_dir / inputs.IMPRESSIONS, cut)
    if dec.stop_record is None and dec.records_read != int(meta["rows"]):
        raise inputs.InputError(f"{inputs.IMPRESSIONS}: row count differs from {inputs.META}")
    raw = dec.raw
    if raw.n and int(raw["t"].max()) >= cut:
        raise BoundaryViolation("decoded development rows reach the cutoff")
    table, _, removed = deduplicate(raw)
    table = derive(table, cfg)
    assert_development_only(table, cfg)
    return DevDataset(table=table, raw_rows=raw.n, removed=removed, checksums=checksums,
                      table_sha=table_sha256(table), cutoff=cut, stop_record=dec.stop_record,
                      field_names=dec.field_names, source=source)


def from_table(tab: Table, cfg: Config, source="synthetic") -> DevDataset:
    """Synthetic and test path: cut a full in-memory table at the cutoff (never used for real inputs)."""
    cut = cutoff_time(cfg)
    keep = np.flatnonzero(tab["t"] < cut)
    cols = {k: tab.cols[k][keep] for k in COLUMNS + (["uid"] if "uid" in tab.cols else [])}
    table = derive(Table(cols), cfg)
    assert_development_only(table, cfg)
    return DevDataset(table=table, raw_rows=len(keep), removed=np.zeros(0, dtype=np.int64), checksums={},
                      table_sha=table_sha256(table), cutoff=cut, stop_record=None, field_names=(), source=source)
