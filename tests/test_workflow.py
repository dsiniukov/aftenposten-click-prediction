"""The CI workflow: actions pinned to full commit SHAs, hash-locked installs, referenced files present."""
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
PINNED = re.compile(r"^\s*-?\s*uses:\s*(?P<action>[\w.-]+/[\w.-]+)@(?P<sha>[0-9a-f]{40}) # (?P<tag>v\d+\.\d+\.\d+)\s*$")


def _steps():
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert doc["permissions"] == {"contents": "read"}
    assert set(doc["jobs"]) == {"tests", "docker-synthetic", "notebook"}
    return [(name, step) for name, job in doc["jobs"].items() for step in job["steps"]]


def test_actions_are_pinned_to_commit_shas_with_release_comment():
    lines = [ln for ln in WORKFLOW.read_text(encoding="utf-8").splitlines() if "uses:" in ln]
    assert lines
    pins = {}
    for ln in lines:
        m = PINNED.match(ln)
        assert m, f"not pinned to a full commit SHA with a release comment: {ln.strip()}"
        pins.setdefault(m["action"], set()).add((m["sha"], m["tag"]))
    assert all(len(v) == 1 for v in pins.values()), f"one pin per action: {pins}"
    used = [step["uses"] for _, step in _steps() if "uses" in step]
    assert len(used) == len(lines)


def test_checkout_does_not_persist_credentials():
    for _, step in _steps():
        if step.get("uses", "").startswith("actions/checkout@"):
            assert step["with"]["persist-credentials"] is False


def test_installs_are_hash_locked_and_referenced_files_exist():
    runs = [step["run"] for _, step in _steps() if "run" in step]
    installs = [cmd for r in runs for cmd in r.replace("\\\n", " ").splitlines() if "pip install" in cmd]
    assert len(installs) == 4
    referenced = set()
    for cmd in installs:
        args = shlex.split(cmd.split("#")[0])
        assert {"--require-hashes", "--no-deps", "--only-binary=:all:"} <= set(args), cmd
        files = [args[i + 1] for i, a in enumerate(args) if a == "-r"]
        assert files and all(f.endswith(".lock") for f in files), cmd
        referenced.update(files)
    assert referenced == {"requirements.lock", "requirements-figures.lock", "requirements-notebook.lock"}
    for rel in (*referenced, "notebooks/walkthrough.ipynb", "scripts/check_notebook_run.py",
                "scripts/check_public_release.py", "scripts/build_download_manifest.py", "scripts/review_results.py",
                "docker/Dockerfile", "scripts/docker-run.sh"):
        assert (ROOT / rel).is_file(), rel
    text = "\n".join(runs)
    for rel in ("notebooks/walkthrough.ipynb", "scripts/check_notebook_run.py"):
        assert rel in text


def test_notebook_lock_is_hash_locked_and_consistent_with_figures_lock():
    def pins(path):
        out, hashed = {}, set()
        name = None
        for ln in (ROOT / path).read_text(encoding="utf-8").splitlines():
            m = re.match(r"^([A-Za-z0-9_.-]+)==([^ ;\\]+)", ln)
            if m:
                name = m[1].lower()
                out[name] = m[2]
            elif name and "--hash=sha256:" in ln:
                hashed.add(name)
        return out, hashed

    nb, nb_hashed = pins("requirements-notebook.lock")
    fig, _ = pins("requirements-figures.lock")
    assert {"nbconvert", "nbclient", "ipykernel", "jupyter-client", "pyzmq"} <= set(nb)
    assert nb_hashed == set(nb), "every pinned package carries hashes"
    assert {k: v for k, v in nb.items() if k in fig} == {k: fig[k] for k in nb if k in fig}
