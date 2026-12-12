"""Configuration loading, canonical hashing and the frozen time constants."""
from __future__ import annotations

import calendar
import copy
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / "configs" / "protocol_v1.yaml"


def utc_to_unix(s: str) -> int:
    return calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ"))


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


@dataclass(frozen=True)
class Clock:
    """Block arithmetic of protocol 3.1-3.2 and 7.2."""
    t0: int
    block: int
    gap: int
    last_block: int

    def start(self, b):
        return self.t0 + b * self.block

    def block_of(self, t):
        import numpy as np
        return np.minimum((np.asarray(t, dtype=np.int64) - self.t0) // self.block, self.last_block)

    def closing_of_block(self, b):
        """A_j for a row of block b: end of its batch + 300 s (boundary seconds belong to the later block)."""
        return self.start(b + 1) + self.gap

    @property
    def dev0(self):
        return self.start(1) + self.gap

    @property
    def end(self):
        return self.start(self.last_block + 1)

    def last_closed_block(self, t):
        """c(i) = max{c : t0 + block*(c+1) + gap < t}; -1 if no batch has closed (strict, integer seconds)."""
        import numpy as np
        u = np.asarray(t, dtype=np.int64) - self.t0 - self.gap
        return (u - 1) // self.block - 1


class Config(dict):
    """Protocol config with the splits and arms configs attached under 'splits' and 'arms'."""

    path: Path

    @property
    def clock(self) -> Clock:
        tm = self["time"]
        return Clock(int(tm["t0"]), int(tm["block_seconds"]), int(tm["closing_delay_seconds"]), int(tm["last_block"]))

    def config_hash(self) -> str:
        return sha256_text(canonical_json(dict(self)))

    def split_id(self) -> str:
        return "splits-v1@" + sha256_file(self.path.parent / self["splits_config"])

    def data_dir(self) -> Path:
        d = os.environ.get("APC_DATA_DIR")
        if not d:
            raise SystemExit("APC_DATA_DIR is not set: it must point to a read-only input directory in the public "
                             "layout apc-input/1 (see docs/input-schema.md)")
        return Path(d)

    def output_dir(self) -> Path:
        d = os.environ.get("APC_OUTPUT_DIR")
        out = Path(d) if d else REPO / "runs"
        out.mkdir(parents=True, exist_ok=True)
        return out


def load_config(path=None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as fh:
        cfg = Config(yaml.safe_load(fh))
    cfg.path = path.resolve()
    with open(path.parent / cfg["splits_config"]) as fh:
        cfg["splits"] = yaml.safe_load(fh)
    with open(path.parent / cfg["arms_config"]) as fh:
        cfg["arms"] = yaml.safe_load(fh)
    _check(cfg)
    return cfg


def _check(cfg: Config) -> None:
    clk = cfg.clock
    sp = cfg["splits"]
    assert utc_to_unix(sp["t0_utc"]) == clk.t0, "splits t0 differs from protocol t0"
    assert utc_to_unix(sp["dev0_utc"]) == clk.dev0, "splits dev0 differs from start(1) + gap"
    assert utc_to_unix(sp["end_utc"]) == clk.end
    for f in sp["folds"]:
        assert utc_to_unix(f["origin_utc"]) == clk.start(f["validation_block"])
    for w in sp["windows"]:
        assert utc_to_unix(w["origin_utc"]) == clk.start(w["scored_block"])


def with_overrides(cfg: Config, **sections) -> Config:
    """Deep-copied config with some sections replaced (used for synthetic smoke variants and tests)."""
    new = Config(copy.deepcopy(dict(cfg)))
    new.path = cfg.path
    for k, v in sections.items():
        new[k] = v
    return new
