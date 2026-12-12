"""Protocol identity in run manifests, with and without the private repository's `protocol-v1` tag."""
import subprocess

import pytest

from apc import manifest
from apc.config import REPO, sha256_file


def _fake_git(tag: str | None):
    def git(*args):
        if args[:1] == ("rev-parse",) and args[1] == "HEAD":
            return "0" * 40
        if args[:1] == ("status",):
            return ""
        if args[:1] == ("rev-parse",) and args[1].startswith("protocol-v1"):
            if tag is None:
                raise subprocess.CalledProcessError(128, ["git", *args])
            return tag
        raise AssertionError(args)
    return git


def test_methods_derivative_is_the_reviewed_version():
    assert sha256_file(REPO / manifest.METHODS_TEXT) == manifest.METHODS_TEXT_SHA256


def test_tag_is_used_when_present(monkeypatch):
    monkeypatch.setattr(manifest, "git", _fake_git("a" * 40))
    st = manifest.git_state()
    assert st["protocol_commit"] == "a" * 40 and st["protocol_source"] == "tag protocol-v1"


def test_recorded_commit_without_tag(monkeypatch):
    monkeypatch.setattr(manifest, "git", _fake_git(None))
    st = manifest.git_state()
    assert st["protocol_commit"] == manifest.PROTOCOL_COMMIT
    assert "public derivative" in st["protocol_source"] and "SHA-256 verified" in st["protocol_source"]
    assert st["clean_tree"]


def test_changed_methods_text_is_refused(monkeypatch):
    monkeypatch.setattr(manifest, "git", _fake_git(None))
    monkeypatch.setattr(manifest, "METHODS_TEXT_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="differs from the reviewed public derivative"):
        manifest.git_state()
