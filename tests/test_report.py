"""Aggregate exports (artifact contract 5-6): the P1 cell rule, the sparse flag, the sample-scale extremes cells and
the config ids of the exported contrasts."""
from apc.manifest import config_id
from apc.report import _extreme_cells, _extremes_suppressed, _sparse, _suppressed, arm_config_ids, arm_family


def test_p1_cell_rule():
    assert not _suppressed(10, 10, 3)
    assert _suppressed(9, 500, 40) and _suppressed(500, 9, 40) and _suppressed(500, 500, 2)
    assert not _suppressed(None, None, None)


def test_sparse_flag():
    assert _sparse(200, 200, 30) == ""
    assert _sparse(199, 5000, 100) == "sparse, descriptive"
    assert _sparse(5000, 5000, 29) == "sparse, descriptive"
    assert _sparse(5000, 5000, 100, dropped=21, B=2000) == "sparse, descriptive"
    assert _sparse(5000, 5000, 100, dropped=20, B=2000) == ""


def test_extremes_cells_are_suppressed_below_three_articles():
    e = {"n_above": 1500, "share_above": 0.03, "n_pos_above": 400, "n_neg_above": 1100, "n_articles_above": 2,
         "threshold_population_scale": 0.83}
    c = _extreme_cells(e)
    assert c["share_above_0_99_sample_scale"] == "" and c["n_above_0_99_sample_scale"] == ""
    assert c["extremes_disclosure"].startswith("suppressed")
    ok = _extreme_cells({**e, "n_articles_above": 3})
    assert ok["share_above_0_99_sample_scale"] == 0.03 and ok["extremes_disclosure"] == "ok"
    zero = _extreme_cells({**e, "n_above": 0, "share_above": 0.0, "n_pos_above": 0, "n_neg_above": 0,
                           "n_articles_above": 0})
    assert zero["share_above_0_99_sample_scale"] == 0.0 and zero["extremes_disclosure"] == "ok"


def test_values_that_would_reveal_a_suppressed_extremes_count_are_withheld():
    """Disclosure review: an arm whose extremes cell is suppressed also loses its Brier score and the mean prediction of
    calibration bins reaching the 0.99 equivalent; arms with no extremes or a publishable cell keep them."""
    e = {"n_above": 1500, "share_above": 0.03, "n_pos_above": 400, "n_neg_above": 1100, "n_articles_above": 2,
         "threshold_population_scale": 0.83}
    assert _extremes_suppressed(e)
    assert not _extremes_suppressed({**e, "n_articles_above": 6})
    assert not _extremes_suppressed({**e, "n_above": 0, "n_pos_above": 0, "n_neg_above": 0, "n_articles_above": 0})
    assert not _extremes_suppressed(None)


def test_config_ids_match_assessment_calls(cfg):
    sel = {f"lr_{a}": {"hp": {"C": 0.01}} for a in ("S", "A", "B", "C", "Dm", "Dc", "D")}
    sel.update({f"lr_{a}": {"hp": {"C": 0.01}, "replicates": 5} for a in ("Dc_sh", "Dsh")})
    sel["hgb_D"] = {"hp": {"learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 200}}
    sel["mlp_D"] = {"hp": {"hidden": [64], "learning_rate": 0.001, "dropout": 0.2}}
    ids = arm_config_ids(cfg, sel)
    assert ids["Dc"] == [config_id("lr", "Dc", {"C": 0.01}, cfg)]
    assert ids["Dsh"] == [config_id("lr", "Dsh", {"C": 0.01}, cfg, rep=r) for r in range(1, 6)]
    assert ids["hgb_D"] == [config_id("hgb", "D", sel["hgb_D"]["hp"], cfg)]
    assert len(ids["mlp_D"]) == len(cfg["models"]["mlp"]["seeds"]) and ids["D_rel"] == ids["D"]


def test_winner_row_takes_the_family_of_its_arm():
    """The `winner` alias row reports the family of the selected pipeline, not a default (release v1.0 said `lr`)."""
    assert arm_family("winner", "hgb") == "hgb" and arm_family("winner", "mlp") == "mlp"
    assert arm_family("winner", "lr") == "lr"
    assert [arm_family(a, "hgb") for a in ("S", "D", "Dsh", "hgb_D", "mlp_D", "K")] == \
        ["lr", "lr", "lr", "hgb", "mlp", "constant"]
