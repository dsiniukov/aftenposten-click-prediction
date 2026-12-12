"""Public input layout apc-input/1, deduplication (test 11), blocks and closing times, input identity."""
import json
import zipfile

import numpy as np
import pytest

from apc import inputs as I
from apc.data import COLUMNS, Table, deduplicate, full_row_keys, input_checksums, load_dataset, table_sha256


def _write(tmp_path, synth, source=None, name="in"):
    tab, _, stream = synth
    from apc.synthetic import stream_articles
    return I.write_inputs(tmp_path / name, {k: tab[k] for k in COLUMNS}, stream_articles(stream),
                          {0: "a", 1: "b"}, source=source)


def test_roundtrip_is_exact_and_deterministic(tmp_path, synth):
    tab = synth[0]
    d1, d2 = _write(tmp_path, synth, name="one"), _write(tmp_path, synth, name="two")
    cols = I.read_impressions(d1)
    for k in COLUMNS:
        assert cols[k].dtype == np.dtype(I.IMPRESSION_COLUMNS[k][0]) and np.array_equal(cols[k], tab[k]), k
    for f in (*I.DATA_FILES, I.META):
        assert (d1 / f).read_bytes() == (d2 / f).read_bytes(), f"{f} is not byte-reproducible"
    arts, labels = I.read_articles(d1)
    assert labels == {0: "a", 1: "b"} and len(arts["published"]) == len(arts["updated"]) > 0
    summary = I.validate(d1)
    assert summary["rows"] == tab.n and summary["source"] is False
    with zipfile.ZipFile(d1 / I.IMPRESSIONS) as zf:   # fixed timestamps, stored, members in schema order
        infos = zf.infolist()
        assert [i.filename for i in infos] == [f"{k}.npy" for k in I.IMPRESSION_COLUMNS]
        assert {i.date_time for i in infos} == {I.ZIP_TIME} and {i.compress_type for i in infos} == {zipfile.ZIP_STORED}


def test_validation_rejects_malformed_inputs(tmp_path, synth):
    d = _write(tmp_path, synth)
    meta = json.loads((d / I.META).read_text())

    def rewrite(name, **changes):
        cols = dict(np.load(d / name, allow_pickle=False))
        cols.update(changes)
        spec = I.IMPRESSION_COLUMNS if name == I.IMPRESSIONS else I.ARTICLE_COLUMNS
        with zipfile.ZipFile(d / name, "w") as zf:
            for k in spec:
                with zf.open(f"{k}.npy", "w") as fh:
                    np.lib.format.write_array(fh, np.asarray(cols[k]), allow_pickle=True)
        meta["sha256"][name] = I.sha256_file(d / name)
        (d / I.META).write_text(json.dumps(meta))

    original = (d / I.IMPRESSIONS).read_bytes()
    (d / I.IMPRESSIONS).write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(I.InputError, match="SHA-256"):
        I.read_impressions(d)
    (d / I.IMPRESSIONS).write_bytes(original)
    y = I.read_impressions(d)["y"].copy()
    cases = [
        ({"y": np.where(y == 1, 2, y)}, "0 or 1"),
        ({"t": I.read_impressions(d)["t"][::-1].copy()}, "non-decreasing"),
        ({"slot": I.read_impressions(d)["slot"].astype(np.int32)}, "dtype"),
        ({"art_vec": np.zeros((len(y), 99), np.float32)}, "shape"),
        ({"tags": np.full((len(y), 7), -2, np.int64)}, "padding"),
        ({"section": np.array([object()] * len(y), dtype=object)}, "pickle|dtype"),
    ]
    for change, msg in cases:
        rewrite(I.IMPRESSIONS, **change)
        with pytest.raises(I.InputError, match=msg):
            I.read_impressions(d)
        (d / I.IMPRESSIONS).write_bytes(original)
        meta["sha256"][I.IMPRESSIONS] = I.sha256_file(d / I.IMPRESSIONS)
        (d / I.META).write_text(json.dumps(meta))
    I.read_impressions(d)                                   # restored
    (d / I.META).write_text(json.dumps({**meta, "schema": "other/9"}))
    with pytest.raises(I.InputError, match="schema"):
        I.read_meta(d)
    (d / I.META).unlink()
    with pytest.raises(I.InputError, match="no input.json"):
        I.read_meta(d)


def test_input_identity_uses_converter_checksums_when_present(tmp_path, synth, cfg):
    own = _write(tmp_path, synth, name="own")
    conv = _write(tmp_path, synth, name="conv", source={"description": "converted", "checksums": {"x.bin": "ab"}})
    assert input_checksums(own, cfg) == json.loads((own / I.META).read_text())["sha256"]
    assert input_checksums(conv, cfg) == {"x.bin": "ab"}
    a, b = load_dataset(cfg, own, source="synthetic"), load_dataset(cfg, conv, source="synthetic")
    assert a.table_sha == b.table_sha and a.input_files == b.input_files
    assert a.data_id != b.data_id                           # identity follows the declared source files


def test_11_deduplication(cfg, synth):
    tab = synth[0]
    raw = Table({k: tab[k] for k in COLUMNS})
    dup_idx = np.array([5, 50, 50, 400])
    order = np.argsort(np.concatenate([np.arange(raw.n), dup_idx]), kind="stable")
    big = Table({k: np.concatenate([raw[k], raw[k][dup_idx]])[order] for k in COLUMNS})
    out, kept, removed = deduplicate(big)
    assert len(removed) == len(dup_idx)
    keys = full_row_keys(out)
    assert len(set(keys)) == len(keys)
    out2, _, removed2 = deduplicate(big)
    assert np.array_equal(removed, removed2) and table_sha256(out) == table_sha256(out2)
    # the first occurrence in file order is kept
    assert np.all(np.diff(kept) > 0)
    # vectors are part of the key: rows equal on every scalar field but not on a vector are not duplicates
    alt = Table({k: v.copy() for k, v in big.cols.items()})
    j = int(np.flatnonzero(order >= raw.n)[0])
    alt.cols["older_vec"][j, 5] += 1e-3
    assert len(deduplicate(alt)[2]) == len(dup_idx) - 1


def test_blocks_and_closing(cfg):
    from helpers import rows_to_table
    clk = cfg.clock
    t = [clk.t0 + 3, clk.start(1), clk.start(1) + 299, clk.start(9), clk.end]
    tab = rows_to_table([{"t": x} for x in t], cfg)
    assert list(tab["block"]) == [0, 1, 1, 9, 14]
    assert list(tab["A"]) == [clk.start(1) + 300, clk.start(2) + 300, clk.start(2) + 300, clk.start(10) + 300,
                              clk.start(15) + 300]
    assert clk.dev0 == clk.start(1) + 300
    # c(i): batch closing in the same second is not yet closed (strict)
    assert list(clk.last_closed_block(np.array([clk.start(5) + 300, clk.start(5) + 301]))) == [3, 4]
    assert int(clk.last_closed_block(np.array([clk.dev0]))[0]) == -1


def test_manifest_verify_reads_real_checksums_from_data_records(cfg, tmp_path, monkeypatch):
    """A smoke manifest ends with the real data record in `data`; an earlier synthetic record must not hide it, and a
    manifest whose current `data` is synthetic must still verify the real checksums kept in `data_records`."""
    from apc import data as D
    from apc.manifest import env_id, verify
    monkeypatch.setenv("APC_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("APC_DATA_DIR", str(tmp_path / "data"))
    real = {"source": "real", "checksums": {"extract": "aa"}}
    synth_rec = {"source": "synthetic", "checksums": {"extract": "bb"}}
    base = {"config_sha256": cfg.config_hash(), "split_id": cfg.split_id(), "env": env_id(), "dataset": "synthetic+real"}
    for name, man in {"last-real": {**base, "data": real, "data_records": {"synthetic": synth_rec, "real": real}},
                      "last-synthetic": {**base, "data": synth_rec, "data_records": {"synthetic": synth_rec,
                                                                                     "real": real}},
                      "synthetic-only": {**base, "data": synth_rec}}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.json").write_text(json.dumps(man))
    monkeypatch.setattr(D, "input_checksums", lambda d, c: {"extract": "aa"})
    assert verify(cfg, "last-real")["checks"]["input_checksums"] is True
    assert verify(cfg, "last-synthetic")["checks"]["input_checksums"] is True
    assert "input_checksums" not in verify(cfg, "synthetic-only")["checks"]
    monkeypatch.setattr(D, "input_checksums", lambda d, c: {"extract": "changed"})
    res = verify(cfg, "last-synthetic")
    assert res["checks"]["input_checksums"] is False and res["ok"] is False


def test_thread_limit_reaches_every_loaded_pool(cfg):
    """`threads.cpu` must cap SciPy's OpenBLAS and scikit-learn's OpenMP too, not only NumPy's BLAS."""
    import os
    from threadpoolctl import threadpool_info
    from apc import cli
    cli._limit_threads(cfg)
    try:
        pools = [p for p in threadpool_info() if p["user_api"] in ("blas", "openmp")]
        apis = {p["user_api"] for p in pools}
        assert "openmp" in apis   # NumPy on macOS uses Accelerate, which threadpoolctl does not list
        if os.environ.get("APC_IN_CONTAINER"):
            assert apis == {"blas", "openmp"} and len(pools) >= 3   # NumPy's and SciPy's OpenBLAS, OpenMP
        assert all(p["num_threads"] <= int(cfg["threads"]["cpu"]) for p in pools), pools
    finally:
        cli._THREADS.restore_original_limits()
