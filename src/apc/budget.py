"""Timing-only re-projection after the Track P tuning stage (owner decision F4, option c; protocol 12.2).

Inputs are wall-clock, fitting-row counts and the selected hyperparameters (workload), never a score:
* the tuning run's manifest: every development fit's `seconds`, `fit_rows`, arm, `C_lr` and fold, the run's wall-clock
  and its load and context-build times;
* the selected `C_lr` of each LR arm (the `hp` field of the tuning run's selection, read alone): later LR fits run at
  that value;
* the pilot run: HGB and MLP fit times on fold 3 and the fitting rows of every origin;
* the wall-clock of runs already spent on the budget (the pilots and the tuning run).

Decision rule, fixed before the tuning run:
* projected total = elapsed wall-clock + estimated remaining work, against `pilot.budget_hours`;
* fitting rows per origin come from the tuning run (its role summary); the pilot run must have the same fold rows;
* LR fits still to run take the measured time of the same arm at its selected `C_lr`: swap replicates 2..R the time of
  replicate 1 on the same fold; window refits follow log t = alpha(arm, C_lr) + beta log n, fitted over all tuning
  fits (one intercept per arm and `C_lr`, one common beta, beta >= 1) and evaluated at the window's fitting rows;
* HGB and MLP fits, not yet measured, keep the pilot upper bound (every HGB fit costs the 1,500-iteration pilot,
  every MLP fit the (128, 32) 30-epoch pilot), scaled by fitting rows;
* overhead: data load plus context build once per remaining command (select, assess, evaluate, sensitivity), and
  per-origin preprocessing at the tuning run's measured rate per fitting row; evaluation and bootstrap as given;
* if the total exceeds the budget, apply the fallback order of 12.2 in sequence (steps 1..k, smallest k that fits);
  if all seven steps leave it over budget, stop and report.
A cross-check that charges every LR fit at the slowest `C_lr` of its arm is reported but does not decide."""
from __future__ import annotations

import numpy as np

from .pipeline import FALLBACK_STEPS, fallback_from_steps

LR_FIXED = ["S", "A", "B", "C", "Dm", "Dc", "D"]
SWAP = ["Dc_sh", "Dsh"]
SENS_ARMS = ["C", "Dm", "Dc", "D"]


def growth_model(t_lr: dict):
    """log t = alpha[(arm, C)] + beta log n over every tuning fit; beta common (within-group least squares), >= 1."""
    num = den = 0.0
    for d in t_lr.values():
        x = np.log([n for n, _ in d.values()])
        y = np.log([s for _, s in d.values()])
        num += float(((x - x.mean()) * (y - y.mean())).sum())
        den += float(((x - x.mean()) ** 2).sum())
    beta = max(1.0, num / den) if den > 0 else 1.0
    alpha = {g: float(np.mean(np.log([s for _, s in d.values()]) - beta * np.log([n for n, _ in d.values()])))
             for g, d in t_lr.items()}
    return alpha, beta


def lr_times(manifest: dict) -> dict:
    """{(arm, C): {fold: (fit_rows, seconds)}} from the tuning run's development LR fits (replicate 1 for swap arms)."""
    out = {}
    for f in manifest["fits"]:
        if f.get("stage") != "develop" or f.get("family") != "lr" or "failure" in f:
            continue
        out.setdefault((f["arm"], float(f["hp"]["C"])), {})[int(f["fold"])] = (int(f["fit_rows"]), float(f["seconds"]))
    return out


def reproject(cfg, manifest: dict, selected_C: dict, pilots: dict, elapsed: dict, evaluation_seconds: float,
              slowest_C: bool = False) -> dict:
    t_lr = lr_times(manifest)
    rows = {f"{r['role']}{r['id']}": int(r["fit_rows"]) for r in manifest["roles"]}
    pilot_rows = pilots["lr"]["fit_rows_by_origin"]
    if any(int(pilot_rows[f"fold{k}"]) != rows[f"fold{k}"] for k in (1, 2, 3)):
        raise ValueError("the tuning run and the pilot run have different fitting rows (different data)")
    win = [int(rows[f"window{k}"]) for k in range(1, 7)]
    n3 = int(rows["fold3"])
    dev_rows = [int(rows[f"fold{k}"]) for k in (1, 2, 3)]
    R = int(cfg["swap"]["replicates"])
    C_of = {}
    for a in LR_FIXED + SWAP:
        if slowest_C:
            cands = [c for (arm, c) in t_lr if arm == a]
            C_of[a] = max(cands, key=lambda c: sum(s for _, s in t_lr[(a, c)].values()))
        else:
            C_of[a] = float(selected_C[a])

    def folds(a):
        d = t_lr[(a, C_of[a])]
        return [d[k] for k in sorted(d)]

    alpha, beta = growth_model(t_lr)

    def lr_win(a, n_w):
        return float(np.exp(alpha[(a, C_of[a])] + beta * np.log(n_w)))

    def lr_all_windows(a):
        return sum(lr_win(a, n) for n in win)

    t_hgb = float(pilots["hgb"]["seconds_fit_total"])
    t_mlp = float(pilots["mlp"]["seconds_fit_total"])
    n_mlp_seeds = len(cfg["models"]["mlp"]["seeds"])
    n_hgb = len(cfg["models"]["hgb"]["learning_rate"]) * len(cfg["models"]["hgb"]["max_leaf_nodes"]) * \
        len(cfg["models"]["hgb"]["min_samples_leaf"])
    n_mlp = len(cfg["models"]["mlp"]["hidden"]) * len(cfg["models"]["mlp"]["learning_rate"]) * \
        len(cfg["models"]["mlp"]["dropout"])

    stage = manifest.get("stage_seconds", {})
    per_command = float(stage.get("load", 0.0)) + float(stage.get("context", 0.0))
    fit_sum = sum(float(f["seconds"]) for f in manifest["fits"] if f.get("stage") == "develop" and "seconds" in f)
    tuning_prep_rows = 9 * sum(dev_rows)          # 8 tuned arms + S, one preprocessing per fold
    prep_rate = max(0.0, float(manifest["wall_seconds"]) - fit_sum - per_command) / tuning_prep_rows

    def plan(k):
        fb = fallback_from_steps(k)
        reps = {a: min(R, fb.get(f"{a}_replicates", R)) for a in SWAP}
        hgb_cfgs = n_hgb // len(cfg["models"]["hgb"]["learning_rate"]) if fb.get("hgb_lr_0_1_only") else n_hgb
        hgb_arms = len(fb.get("hgb_arms", ["C", "Dm", "Dc", "D"]))
        mlp_cfgs = 0 if fb.get("drop_mlp") else (n_mlp // len(cfg["models"]["mlp"]["hidden"])
                                                  if fb.get("mlp_hidden_64_only") else n_mlp)
        mlp_on = not fb.get("drop_mlp")
        dropped = set(fb.get("drop_sensitivity", []))
        dev_scale = sum(dev_rows) / n3
        win_scale = sum(win) / n3
        sens = {"S-FRESH": sum(lr_win(a, win[-1]) for a in SENS_ARMS),
                "S-AVAIL": sum(lr_all_windows(a) for a in SENS_ARMS),
                "S-POP": sum(lr_all_windows(a) for a in SENS_ARMS),
                "S-W": 2 * sum(lr_all_windows(a) for a in SENS_ARMS),
                "S-HOT": sum(lr_all_windows(a) for a in SENS_ARMS),
                "S-MATCH": R * lr_all_windows("Dc_sh")}
        sens_fits = {"S-FRESH": 4, "S-AVAIL": 24, "S-POP": 24, "S-W": 48, "S-HOT": 24, "S-MATCH": 6 * R}
        sens = {k_: v for k_, v in sens.items() if k_ not in dropped}
        c = {
            "lr_swap_dev_replicates": sum((reps[a] - 1) * sum(s for _, s in folds(a)) for a in SWAP),
            "lr_assessment": sum(lr_all_windows(a) for a in LR_FIXED),
            "lr_swap_assessment": sum(reps[a] * lr_all_windows(a) for a in SWAP),
            "lr_sensitivity": sum(sens.values()),
            "hgb_selection": hgb_arms * hgb_cfgs * dev_scale * t_hgb,
            "hgb_assessment": hgb_arms * win_scale * t_hgb,
            "mlp_selection": mlp_cfgs * n_mlp_seeds * dev_scale * t_mlp,
            "mlp_assessment": (n_mlp_seeds * win_scale * t_mlp) if mlp_on else 0.0,
        }
        prep_rows = (sum((reps[a] - 1) for a in SWAP) + hgb_arms + (1 if mlp_on else 0)) * sum(dev_rows) \
            + (len(LR_FIXED) + sum(reps.values()) + hgb_arms + (n_mlp_seeds if mlp_on else 0)) * sum(win) \
            + sum(sens_fits[k_] for k_ in sens) * (sum(win) / 6)
        c["preprocessing"] = prep_rate * prep_rows
        c["load_and_context_4_commands"] = 4 * per_command
        c["evaluation_and_bootstrap"] = float(evaluation_seconds)
        fits = {"lr_swap_dev": sum(3 * (reps[a] - 1) for a in SWAP), "lr_assessment": 42,
                "lr_swap_assessment": 6 * sum(reps.values()), "lr_sensitivity": sum(sens_fits[k_] for k_ in sens),
                "hgb_selection": hgb_arms * hgb_cfgs * 3, "hgb_assessment": hgb_arms * 6,
                "mlp_selection": mlp_cfgs * n_mlp_seeds * 3, "mlp_assessment": 6 * n_mlp_seeds if mlp_on else 0}
        remaining = sum(c.values())
        return {"steps": [f"{s}. {FALLBACK_STEPS[s][0]}" for s in range(1, k + 1)],
                "remaining_hours": {k_: round(v / 3600, 3) for k_, v in c.items()},
                "remaining_fits": fits, "remaining_fit_count": sum(fits.values()),
                "remaining_total_hours": round(remaining / 3600, 3),
                "projected_total_hours": round((sum(elapsed.values()) + remaining) / 3600, 3)}

    budget = float(cfg["pilot"]["budget_hours"])
    ladder = [plan(k) for k in range(0, len(FALLBACK_STEPS) + 1)]
    fits = [k for k, p in enumerate(ladder) if p["projected_total_hours"] <= budget]
    k = fits[0] if fits else None
    return {"rule": __doc__.split("Decision rule, fixed before the tuning run:\n")[1].strip(),
            "lr_C": ("slowest C of each arm (cross-check)" if slowest_C else "selected C of each arm"),
            "lr_C_values": C_of,
            "lr_beta": round(beta, 3),
            "lr_window6_seconds": {a: round(lr_win(a, win[-1]), 1) for a in C_of},
            "lr_fold_seconds": {a: [round(s, 2) for _, s in folds(a)] for a in C_of},
            "tuning_run": {"wall_seconds": float(manifest["wall_seconds"]), "fit_seconds": round(fit_sum, 1),
                           "load_and_context_seconds": per_command,
                           "preprocessing_seconds_per_1000_rows": round(1000 * prep_rate, 4)},
            "elapsed_hours": {k_: round(v / 3600, 3) for k_, v in elapsed.items()},
            "elapsed_total_hours": round(sum(elapsed.values()) / 3600, 3),
            "budget_hours": budget, "ladder": ladder,
            "decision": ({"fallback_steps": k, "applied": ladder[k]["steps"],
                          "projected_total_hours": ladder[k]["projected_total_hours"], "within_budget": True}
                         if k is not None else
                         {"fallback_steps": None, "within_budget": False,
                          "projected_total_hours_after_all_steps": ladder[-1]["projected_total_hours"],
                          "action": "pause and report to the owner"})}
