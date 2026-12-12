"""Run identifiers and manifests (artifact contract section 4)."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import REPO, Config, canonical_json, sha256_file, sha256_text


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


# The protocol was frozen in the author's private research repository (annotated tag `protocol-v1` on this commit)
# before any model of the study was fitted; the frozen text stays there. This repository has its own history without
# that tag and carries an abridged public derivative of the text (docs/methods-v1.md, not byte-identical to the frozen
# text). Runs here identify the protocol by the recorded commit and refuse to start if the derivative differs from
# the reviewed version below, so a change to the documented methods is always a recorded change (docs/deviations.md).
PROTOCOL_COMMIT = "4f19dc557cb65a96feaf51bb61349a74cb066393"
METHODS_TEXT = "docs/methods-v1.md"
METHODS_TEXT_SHA256 = "db502475db03a86f5af309357aba229c8ff00a52461d00a1859579147fd36ba5"


def git_state() -> dict:
    try:
        head = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (subprocess.CalledProcessError, FileNotFoundError) as e:  # pragma: no cover
        raise SystemExit(f"git metadata unavailable ({e}); runs need the repository checkout") from e
    try:
        proto, source = git("rev-parse", "protocol-v1^{commit}"), "tag protocol-v1"
    except subprocess.CalledProcessError:
        if sha256_file(REPO / METHODS_TEXT) != METHODS_TEXT_SHA256:
            raise SystemExit(f"no protocol-v1 tag, and {METHODS_TEXT} differs from the reviewed public derivative of "
                             "the frozen protocol-v1 text")
        proto, source = PROTOCOL_COMMIT, f"recorded commit; public derivative {METHODS_TEXT} SHA-256 verified"
    return {"commit": head, "clean_tree": not dirty, "protocol_commit": proto, "protocol_source": source}


def package_versions() -> dict:
    import numpy
    import scipy
    import sklearn
    import threadpoolctl
    import torch
    import yaml
    return {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "torch": torch.__version__, "pyyaml": yaml.__version__,
            "threadpoolctl": threadpoolctl.__version__}


def thread_settings(cfg: Config) -> dict:
    from threadpoolctl import threadpool_info
    return {"cpu_threads_config": int(cfg["threads"]["cpu"]), "torch_threads": int(cfg["models"]["mlp"]["threads"]),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "threadpools": [{k: v for k, v in p.items() if k in ("user_api", "internal_api", "num_threads", "version")}
                            for p in threadpool_info()]}


def env_id() -> dict:
    lock = REPO / "requirements.lock"
    return {"image_id": os.environ.get("APC_IMAGE_ID"), "lock_sha256": sha256_file(lock) if lock.exists() else None,
            "in_container": Path("/.dockerenv").exists()}


def platform_string() -> str:
    return f"{platform.system()}-{platform.release()}-{platform.machine()}"  # no host or user names


def config_id(family: str, arm: str, hp: dict, cfg: Config, window=None, rep=None, seed=None) -> str:
    blob = {"family": family, "arm": arm, "hp": hp, "feature_list": cfg["arms"]["feature_list_version"],
            "popularity_window": window if window is not None else cfg["features"]["popularity_window_seconds"],
            "swap_replicate": rep, "seed": seed}
    return f"{family}-{arm}-{sha256_text(canonical_json(blob))[:8]}"


class Run:
    """One command invocation: owns runs/<run_id>/ and its manifest."""

    def __init__(self, cfg: Config, stage: str, allow_dirty: bool = False, dataset: str = "real"):
        self.cfg = cfg
        self.started = datetime.now(timezone.utc)
        self.git = git_state()
        if not self.git["clean_tree"] and not allow_dirty:
            raise SystemExit("refusing to run from a dirty working tree (artifact contract 4); commit first, or pass "
                             "--allow-dirty for a non-canonical development run")
        self.run_id = f"{self.started.strftime('%Y%m%dT%H%M%SZ')}-{self.git['protocol_commit'][:7]}-{stage}"
        self.dir = cfg.output_dir() / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.t0 = time.perf_counter()
        self.manifest = {
            "run_id": self.run_id, "stage": stage, "dataset": dataset,
            "protocol_id": f"protocol-v1@{self.git['protocol_commit']}", "protocol_source": self.git["protocol_source"],
            "git_commit": self.git["commit"], "clean_tree": self.git["clean_tree"],
            "canonical": self.git["clean_tree"],
            "config_sha256": cfg.config_hash(), "split_id": cfg.split_id(),
            "env": env_id(), "packages": package_versions(), "threads": thread_settings(cfg),
            "seeds": {"swap": cfg["swap"]["seed"], "bootstrap": cfg["bootstrap"]["seed"],
                      "mlp": cfg["models"]["mlp"]["seeds"], "hgb_random_state": cfg["models"]["hgb"]["random_state"],
                      "negative_control_permutation": cfg["negative_control"]["permutation_seed"],
                      "synthetic": cfg["synthetic"]["seed"]},
            "platform": platform_string(), "start_utc": self.started.isoformat(timespec="seconds"),
            "fits": [], "failures": [], "warnings": [], "config_ids": [],
        }
        self.log_path = self.dir / "log.txt"

    def log(self, msg: str) -> None:
        line = f"[{time.perf_counter() - self.t0:8.1f}s] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as fh:
            fh.write(line + "\n")

    def set(self, **kw) -> None:
        self.manifest.update(kw)

    def fit(self, record: dict) -> None:
        self.manifest["fits"].append(record)
        cid = record.get("config_id")
        if cid and cid not in self.manifest["config_ids"]:
            self.manifest["config_ids"].append(cid)

    def write_json(self, name: str, obj) -> Path:
        path = self.dir / name
        with open(path, "w") as fh:
            json.dump(obj, fh, indent=1, sort_keys=True, default=_json_default)
        return path

    def finish(self, status: str = "ok") -> Path:
        self.manifest["end_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.manifest["wall_seconds"] = round(time.perf_counter() - self.t0, 2)
        self.manifest["status"] = status
        return self.write_json("manifest.json", self.manifest)


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def verify(cfg: Config, run_id: str) -> dict:
    """Recompute config hash, split id, lock hash and input checksums against a run manifest."""
    from .data import input_checksums
    path = cfg.output_dir() / run_id / "manifest.json"
    with open(path) as fh:
        man = json.load(fh)
    checks = {"config_sha256": man["config_sha256"] == cfg.config_hash(),
              "split_id": man["split_id"] == cfg.split_id(),
              "lock_sha256": man["env"]["lock_sha256"] == env_id()["lock_sha256"]}
    records = dict(man.get("data_records", {}))
    if man.get("data", {}).get("source"):
        records.setdefault(man["data"]["source"], man["data"])
    if records.get("real", {}).get("checksums"):
        now = input_checksums(cfg.data_dir(), cfg)
        checks["input_checksums"] = now == records["real"]["checksums"]
    return {"run_id": run_id, "checks": checks, "ok": all(checks.values())}
