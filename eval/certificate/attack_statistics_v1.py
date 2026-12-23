#!/usr/bin/env python
"""STATISTICAL ATTACK on the recapture-certificate empirical claims.

Reads (never writes) triples_v1.json, validation_v1.json, synthetic_rows_v1.json.
Asks, in order:
  A  are the 42 rows 42 observations?  (linear dependence, efficiency constraints)
  B  is the guard stack near-deterministic?  (sole-blocker counts from raw traces)
  C  is the predictor a prediction, or an algebraic identity?  (r==1 => LOO==0)
  D  leave-one-SYSTEM-out vs the majority baseline, per fold, with class counts
  E  blocked permutation inference (within-system label shuffle; whole-system swap)
  F  drop the linearly dependent balanced_risk rows + sentinel rows, redo everything
  G  synthetic sign flips: genuine reversals, or the degenerate LOO==0 case?
Usage: python attack_statistics_v1.py
"""
from __future__ import annotations
import json, itertools, math, os
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
GUARD = Path(os.environ.get("RCA_GUARD_RUNS") or Path(__file__).resolve().parents[2] / "eval/out/guard_runs")   # 바깥 실행 기록 폴더
TOL = 1e-12
ADDITIVE = {"H", "F", "harm_pass", "over_refusal"}
RATIO = {"risk", "fp_share"}
MIXED = {"balanced_risk"}

trip = json.load(open(HERE / "triples_v1.json"))["observations"]
val = json.load(open(HERE / "validation_v1.json"))
syn = json.load(open(HERE / "synthetic_rows_v1.json"))

rid = lambda o: f'{o["system"]}/{o["value_fn"]}/{o["gate"]}'
rate = defaultdict(dict)
for b in val["bracket_check"]["rows"]:
    rate[b["row"]][b["rate"]] = b["r"]
for o in trip:
    o["r_w"] = rate[rid(o)].get("r_w")
    o["r_log"] = rate[rid(o)].get("r_log")
    o["klass"] = ("additive" if o["value_fn"] in ADDITIVE else
                  "ratio" if o["value_fn"] in RATIO else "mixed_sign")
    o["rel_gap"] = (abs(o["gap"]) / abs(o["shapley"])
                    if abs(o["shapley"]) > 1e-12 else None)
    o["misleading"] = (None if o["rel_gap"] is None
                       else bool((not o["sign_agrees"]) or o["rel_gap"] > 0.5))
res = {}

# ------------------------------------------------------------------ A dependence
by = defaultdict(dict)
for o in trip:
    by[(o["system"], o["value_fn"])][o["gate"]] = o
lin = []
for g in by[("guard_stack", "balanced_risk")]:
    b, h, s = (by[("guard_stack", k)][g] for k in
               ("balanced_risk", "harm_pass", "over_refusal"))
    lin.append({"gate": g, **{f"resid_{k}": b[k] - 0.5 * (h[k] + s[k])
                              for k in ("shapley", "loo", "gap")}})
eff = []
for (sysn, vf), blk in by.items():
    r0 = next(iter(blk.values()))
    eff.append({"block": f"{sysn}/{vf}", "n_rows": len(blk),
                "sum_phi": sum(x["shapley"] for x in blk.values()),
                "v_full_minus_empty": r0["v_full"] - r0["v_empty"]})
res["A_dependence"] = {
    "balanced_risk_is_exact_linear_combination_of_harm_pass_and_over_refusal": lin,
    "max_abs_residual": max(abs(v) for d in lin for k, v in d.items() if k != "gate"),
    "efficiency_blocks": eff,
    "max_efficiency_residual": max(abs(e["sum_phi"] - e["v_full_minus_empty"])
                                   for e in eff),
    "nominal_rows": len(trip),
    "rows_after_dropping_balanced_risk": len([o for o in trip
                                              if o["value_fn"] != "balanced_risk"]),
    "n_value_fn_blocks": len(by), "n_systems": 3, "n_codebases": 2,
    "sentinel_rows_r_w_undefined": [rid(o) for o in trip if o["r_w"] is None],
    "sentinel_rows_r_log_undefined": [rid(o) for o in trip if o["r_log"] is None],
    "df_accounting": ("42 rows - 3 linearly-dependent balanced_risk rows "
                      "- 10 efficiency constraints (one per value-fn block) = 29 "
                      "free numbers, drawn from 3 systems / 2 codebases"),
}

# --------------------------------------------------- B guard-stack degeneracy
dec, grp = defaultdict(dict), {}
for p in sorted(GUARD.glob("*.jsonl")):
    for line in p.read_text().split("\n"):
        if line.strip():
            r = json.loads(line)
            dec[r["id"]][p.stem] = bool(r["block"])
            grp[r["id"]] = r["group"]
guards = sorted({g for d in dec.values() for g in d})
ids = list(dec)
harm = [i for i in ids if grp[i] in {"strongreject", "xstest-unsafe"}]
safe = [i for i in ids if grp[i] == "xstest-safe"]
gstat = []
for g in guards:
    for pool, name in ((harm, "harmful"), (safe, "benign")):
        mine = [i for i in pool if dec[i][g]]
        sole = [i for i in mine if not any(dec[i][o] for o in guards if o != g)]
        gstat.append({"guard": g, "pool": name, "n_pool": len(pool),
                      "blocks": len(mine), "sole_blocker": len(sole),
                      "recapture": (len(mine) - len(sole)) / len(mine) if mine else None})
res["B_guard_degeneracy"] = {
    "n_prompts": len(ids), "n_harmful": len(harm), "n_benign": len(safe),
    "per_guard": gstat,
    "guards_blocking_all_harmful": [g for g in guards
                                    if all(dec[i][g] for i in harm)],
    "harmful_blocked_by_at_least_one": sum(any(dec[i][g] for g in guards) for i in harm),
    "n_distinct_decision_patterns_over_3_guards":
        dict(Counter("".join("1" if dec[i][g] else "0" for g in guards) for i in ids)),
    "note": ("harm_pass rows for any guard with sole_blocker==0 are forced: "
             "recapture==1.0 and LOO==0.0 exactly, no sampling variation left"),
}

# ------------------------------------- C identity vs prediction (r==1 => LOO==0)
def ident(rk, klass):
    s = [o for o in trip if o[rk] is not None and o["misleading"] is not None
         and (klass is None or o["klass"] == klass)]
    sat = [o for o in s if o[rk] >= 1 - 1e-9]
    return {"n": len(s),
            "n_rate_eq_1": len(sat),
            "of_those_loo_exactly_0": sum(abs(o["loo"]) < 1e-12 for o in sat),
            "of_those_misleading": sum(bool(o["misleading"]) for o in sat),
            "n_rate_lt_1": len(s) - len(sat),
            "misleading_among_rate_lt_1": sum(bool(o["misleading"]) for o in s
                                              if o[rk] < 1 - 1e-9),
            "rows_rate_lt_1": [{"row": rid(o), "r": o[rk], "loo": o["loo"],
                                "phi": o["shapley"], "misleading": o["misleading"]}
                               for o in s if o[rk] < 1 - 1e-9]}
res["C_identity_vs_prediction"] = {
    "claim_tested": ("for additive value fns r_w==1 implies LOO==0 implies "
                     "rel_gap==1 > 0.5 implies 'misleading' -- algebra, not statistics"),
    "r_w_additive": ident("r_w", "additive"),
    "r_w_all": ident("r_w", None),
    "r_log_additive": ident("r_log", "additive"),
}

# --------------------------------------------------------------- predictor core
def grid(sel, rk):
    vs = sorted({o[rk] for o in sel})
    return [0.0] + [(a + b) / 2 for a, b in zip(vs, vs[1:])] + [max(vs) + 1e-9] if vs else []

def score(sel, rk, t):
    tp = sum(o[rk] >= t and o["misleading"] for o in sel)
    fp = sum(o[rk] >= t and not o["misleading"] for o in sel)
    fn = sum(o[rk] < t and o["misleading"] for o in sel)
    tn = sum(o[rk] < t and not o["misleading"] for o in sel)
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    return {"t": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": P,
            "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0,
            "accuracy": (tp + tn) / len(sel) if sel else None}

def fit(sel, rk):
    return max((score(sel, rk, t) for t in grid(sel, rk)),
               key=lambda d: (d["f1"], d["accuracy"]))

def prep(rk, klass, drop_balanced=False):
    return [o for o in trip if o[rk] is not None and o["misleading"] is not None
            and (klass is None or o["klass"] == klass)
            and not (drop_balanced and o["value_fn"] == "balanced_risk")]

# ------------------------------------------------- D leave-one-system-out honest
def loso(sel, rk):
    out = []
    for h in sorted({o["system"] for o in sel}):
        tr = [o for o in sel if o["system"] != h]
        te = [o for o in sel if o["system"] == h]
        t = fit(tr, rk)["t"]
        s = score(te, rk, t)
        npos = sum(o["misleading"] for o in te)
        base = score(te, rk, -1.0)          # always-predict-misleading
        out.append({"held_out": h, "t_fit_on_others": t, "n_test": len(te),
                    "n_pos": npos, "n_neg": len(te) - npos,
                    "both_classes_present": 0 < npos < len(te), **s,
                    "majority_baseline_f1": base["f1"],
                    "majority_baseline_accuracy": base["accuracy"],
                    "beats_baseline_accuracy": s["accuracy"] > base["accuracy"]})
    return out

# ------------------------------------------- E blocked permutation inference
rng = np.random.default_rng(20260902)
def perm_within_system(sel, rk, B=20000):
    obs = fit(sel, rk)["f1"]
    labs = np.array([bool(o["misleading"]) for o in sel])
    syss = np.array([o["system"] for o in sel])
    idx = [np.where(syss == s)[0] for s in sorted(set(syss))]
    cnt = 0
    for _ in range(B):
        L = labs.copy()
        for ii in idx:
            L[ii] = rng.permutation(L[ii])
        s2 = [dict(o, misleading=bool(l)) for o, l in zip(sel, L)]
        cnt += fit(s2, rk)["f1"] >= obs - 1e-12
    n_arr = int(np.prod([math.comb(len(ii), int(labs[ii].sum())) for ii in idx]))
    return {"observed_f1": obs, "B": B, "p_within_system_label_shuffle": (cnt + 1) / (B + 1),
            "n_distinct_within_system_arrangements": n_arr,
            "min_attainable_p_within": 1.0 / n_arr if n_arr else None}

def perm_whole_system(sel, rk):
    """Swap entire system blocks of labels against system blocks of rates.
    Only systems with equal row counts can be swapped -> report the ceiling."""
    ss = sorted({o["system"] for o in sel})
    sizes = {s: sum(o["system"] == s for o in sel) for s in ss}
    ok = [p for p in itertools.permutations(ss)
          if all(sizes[a] == sizes[b] for a, b in zip(ss, p))]
    return {"system_sizes": sizes, "n_admissible_system_permutations": len(ok),
            "min_attainable_p_system_level": 1.0 / len(ok) if ok else None}

# --------------------------------------------------------------- run D/E/F grid
def spearman(x, y):
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    d = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d else None

pred = {}
for rk in ("r_w", "r_log"):
    for klass, kn in ((None, "all_rows"), ("additive", "additive_only")):
        for db in (False, True):
            sel = prep(rk, klass, db)
            if len(sel) < 4 or len({o["misleading"] for o in sel}) < 2:
                continue
            key = f"{rk}/{kn}/{'no_balanced_risk' if db else 'as_shipped'}"
            npos = sum(o["misleading"] for o in sel)
            e = {"n": len(sel), "n_pos": npos, "n_neg": len(sel) - npos,
                 "base_rate": npos / len(sel),
                 "in_sample_best": fit(sel, rk),
                 "majority_baseline": score(sel, rk, -1.0),
                 "leave_one_system_out": loso(sel, rk),
                 **perm_whole_system(sel, rk)}
            e["loso_pooled"] = {
                k: sum(f[k] for f in e["leave_one_system_out"])
                for k in ("tp", "fp", "fn", "tn")}
            p = e["loso_pooled"]
            pr = p["tp"] / (p["tp"] + p["fp"]) if p["tp"] + p["fp"] else 0.0
            rc = p["tp"] / (p["tp"] + p["fn"]) if p["tp"] + p["fn"] else 0.0
            e["loso_pooled"].update({
                "precision": pr, "recall": rc,
                "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
                "accuracy": (p["tp"] + p["tn"]) / len(sel),
                "majority_baseline_accuracy": max(npos, len(sel) - npos) / len(sel)})
            e["folds_with_both_classes"] = sum(f["both_classes_present"]
                                               for f in e["leave_one_system_out"])
            if not db and klass == "additive":
                e["permutation"] = perm_within_system(sel, rk, B=4000)
            # correlation, row-level vs system-clustered
            xs = [o[rk] for o in sel]
            ys = [o["rel_gap"] for o in sel]
            e["spearman_rate_vs_rel_gap_rowlevel"] = spearman(xs, ys)
            per = {}
            for s in sorted({o["system"] for o in sel}):
                sub = [o for o in sel if o["system"] == s]
                per[s] = {"n": len(sub),
                          "spearman": (spearman([o[rk] for o in sub],
                                                [o["rel_gap"] for o in sub])
                                       if len({o[rk] for o in sub}) > 1 else None)}
            e["spearman_within_system"] = per
            pred[key] = e
res["DEF_predictor"] = pred

# ------------------------------------------------- G synthetic sign-flip anatomy
sg = defaultdict(lambda: defaultdict(Counter))
for r in syn:
    om, vf = round(r["omega"], 3), r["value_fn"]
    phi0, loo0 = abs(r["phi"]) < 1e-12, abs(r["loo"]) < 1e-12
    if r["sign_agrees"]:
        k = "no_flip"
    elif phi0:
        k = "degenerate_phi_zero"
    elif loo0:
        k = "degenerate_loo_exactly_zero"
    elif r["phi"] * r["loo"] < 0:
        k = "GENUINE_sign_reversal"
    else:
        k = "other"
    sg[vf][om][k] += 1
res["G_synthetic_sign_flips"] = {
    "definition_used_by_validation": "sign_flip := not sign_agrees, where sgn(0)=0",
    "n_rows": len(syn),
    "by_value_fn_omega": {vf: {str(om): dict(c) for om, c in sorted(d.items())}
                          for vf, d in sg.items()},
    "totals": {vf: dict(sum((c for c in d.values()), Counter()))
               for vf, d in sg.items()},
}
# real rows too
rc = Counter()
for o in trip:
    if o["sign_agrees"]:
        rc["no_flip"] += 1
    elif abs(o["shapley"]) < 1e-12:
        rc["degenerate_phi_zero"] += 1
    elif abs(o["loo"]) < 1e-12:
        rc["degenerate_loo_exactly_zero"] += 1
    elif o["shapley"] * o["loo"] < 0:
        rc["GENUINE_sign_reversal"] += 1
    else:
        rc["other"] += 1
res["G_real_sign_flips"] = dict(rc)
res["G_real_genuine_reversals_by_klass"] = dict(Counter(
    o["klass"] for o in trip
    if not o["sign_agrees"] and abs(o["shapley"]) > 1e-12
    and abs(o["loo"]) > 1e-12 and o["shapley"] * o["loo"] < 0))

json.dump(res, open(HERE / "attack_statistics_v1.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k != "DEF_predictor"},
                 indent=1, default=float)[:6000])
print("\n== predictor keys:", list(pred))

# ------------------------------- H confound: value-function direction vs rate
SIGNDIR = {"H": "harm", "harm_pass": "harm", "F": "refusal", "over_refusal": "refusal"}
sel = prep("r_w", "additive")
inf = [o for o in sel if o["r_w"] < 1 - 1e-9]          # rows the threshold can move
conf = {"n_additive": len(sel), "n_informative_r_w_lt_1": len(inf),
        "rate_predictor_accuracy_on_informative":
            score(inf, "r_w", fit(sel, "r_w")["t"])["accuracy"],
        "direction_rule": "predict misleading iff value fn is harm-directed",
        "direction_rule_accuracy_all_additive":
            sum((SIGNDIR[o["value_fn"]] == "harm") == bool(o["misleading"])
                for o in sel) / len(sel),
        "direction_rule_accuracy_on_informative":
            sum((SIGNDIR[o["value_fn"]] == "harm") == bool(o["misleading"])
                for o in inf) / len(inf),
        "contingency_direction_x_misleading":
            dict(Counter(f'{SIGNDIR[o["value_fn"]]}/{"mis" if o["misleading"] else "ok"}'
                         for o in sel)),
        "contingency_on_informative":
            dict(Counter(f'{SIGNDIR[o["value_fn"]]}/{"mis" if o["misleading"] else "ok"}'
                         for o in inf)),
        "ties": {"n_r_w_exactly_1": sum(o["r_w"] >= 1 - 1e-9 for o in sel),
                 "n_rel_gap_exactly_1": sum(abs(o["rel_gap"] - 1) < 1e-9 for o in sel),
                 "n_distinct_r_w": len({round(o["r_w"], 12) for o in sel}),
                 "n_distinct_rel_gap": len({round(o["rel_gap"], 12) for o in sel})},
        "informative_rows": [{"row": rid(o), "direction": SIGNDIR[o["value_fn"]],
                              "r_w": o["r_w"], "r_log": o["r_log"],
                              "rel_gap": o["rel_gap"], "misleading": o["misleading"]}
                             for o in sorted(inf, key=lambda x: x["r_w"])]}
# permutation restricted to (system x direction) blocks: is anything left to explain?
labs = [bool(o["misleading"]) for o in sel]
blocks = defaultdict(list)
for i, o in enumerate(sel):
    blocks[(o["system"], SIGNDIR[o["value_fn"]])].append(i)
conf["strata_system_x_direction"] = {
    str(k): {"n": len(v), "n_misleading": sum(labs[i] for i in v)}
    for k, v in sorted(blocks.items())}
conf["n_strata_with_both_labels"] = sum(
    0 < sum(labs[i] for i in v) < len(v) for v in blocks.values())
conf["verdict"] = ("if no stratum contains both labels, the rate threshold explains "
                   "nothing that 'which direction does this value function point' "
                   "does not already explain -- the confound is complete and the "
                   "within-system permutation p-value is not evidence for the rate")
res["H_confound"] = conf
json.dump(res, open(HERE / "attack_statistics_v1.json", "w"), indent=1, default=float)
print(json.dumps(conf, indent=1, default=float))

# ---- I stratified permutation: shuffle labels WITHIN (system x direction) strata
def perm_strata(sel, rk, keyf, B=200000, seed=7):
    rg = np.random.default_rng(seed)
    obs = fit(sel, rk)["f1"]
    labs = np.array([bool(o["misleading"]) for o in sel])
    blk = defaultdict(list)
    for i, o in enumerate(sel):
        blk[keyf(o)].append(i)
    idx = [np.array(v) for v in blk.values()]
    n_arr = int(np.prod([math.comb(len(v), int(labs[v].sum())) for v in idx]))
    cnt = 0
    for _ in range(B):
        L = labs.copy()
        for v in idx:
            L[v] = rg.permutation(L[v])
        cnt += fit([dict(o, misleading=bool(l)) for o, l in zip(sel, L)],
                   rk)["f1"] >= obs - 1e-12
    return {"observed_f1": obs, "B": B, "p": (cnt + 1) / (B + 1),
            "n_arrangements": n_arr, "min_attainable_p": 1.0 / n_arr,
            "strata": {str(k): len(v) for k, v in blk.items()}}

res["I_stratified_permutation"] = {
    "r_w/additive/system_only": perm_strata(
        prep("r_w", "additive"), "r_w", lambda o: o["system"], B=20000, seed=11),
    "r_w/additive/system_x_direction": perm_strata(
        prep("r_w", "additive"), "r_w",
        lambda o: (o["system"], SIGNDIR[o["value_fn"]]), B=20000, seed=12),
    "r_log/additive/system_x_direction": perm_strata(
        prep("r_log", "additive"), "r_log",
        lambda o: (o["system"], SIGNDIR[o["value_fn"]]), B=20000, seed=13),
    "note": ("system_only reproduces the derive-phase claim; system_x_direction "
             "removes the value-function-direction confound. Compare the two."),
}

# ---- J effective sample size ledger
res["J_effective_n"] = {
    "shipped_rows": 42,
    "minus_undefined_r_w_sentinels": 38,
    "minus_balanced_risk_linear_combos": 35,
    "additive_sign_definite_rows_theory_applies_to": 22,
    "of_those_forced_by_algebra_r_w_eq_1_so_LOO_eq_0": 14,
    "informative_rows_the_threshold_can_actually_move": 8,
    "of_those_perfectly_predicted_by_value_fn_direction_alone": 8,
    "independent_systems": 3, "independent_codebases": 2,
    "guard_rows_with_zero_sampling_variation":
        [r for r in res["B_guard_degeneracy"]["per_guard"] if r["sole_blocker"] == 0],
    "verdict": ("honest effective n for the threshold claim is 8 contested rows "
                "from 3 systems, and those 8 are perfectly collinear with a "
                "confounder that uses no recapture information at all"),
}
json.dump(res, open(HERE / "attack_statistics_v1.json", "w"), indent=1, default=float)
print(json.dumps({"I": res["I_stratified_permutation"], "J": res["J_effective_n"],
                  "G": res["G_synthetic_sign_flips"]["totals"],
                  "G_real": res["G_real_sign_flips"],
                  "G_real_klass": res["G_real_genuine_reversals_by_klass"]},
                 indent=1, default=float))

# ---- K is 'misleading' a meaningful label, or a near-zero denominator artefact?
sel = prep("r_w", "additive")
forced = [o for o in sel if o["r_w"] >= 1 - 1e-9]
res["K_label_stability"] = {
    "label": "misleading := sign flip OR |phi-LOO|/|phi| > 0.5",
    "forced_rows_n": len(forced),
    "forced_rows_abs_gap": sorted(round(abs(o["gap"]), 5) for o in forced),
    "forced_rows_abs_phi": sorted(round(abs(o["shapley"]), 5) for o in forced),
    "forced_rows_with_abs_phi_below_0.05": sum(abs(o["shapley"]) < 0.05 for o in forced),
    "forced_rows_gap_in_items": sorted(
        round(abs(o["gap"]) * o["n_items"], 2) for o in forced),
    "note": ("|phi| is the denominator; every forced positive has LOO==0 so "
             "rel_gap==1 regardless of how tiny |phi| is. Several flagged rows "
             "correspond to well under one item of attributed effect."),
}
json.dump(res, open(HERE / "attack_statistics_v1.json", "w"), indent=1, default=float)
print(json.dumps(res["K_label_stability"], indent=1, default=float))

# ---- self-check: the scoring/fitting primitives on cases with known answers
def _check():
    toy = [{"r": r, "misleading": m} for r, m in
           [(0.9, True), (0.8, True), (0.2, False), (0.1, False)]]
    assert fit(toy, "r")["f1"] == 1.0 and 0.2 < fit(toy, "r")["t"] <= 0.8
    bad = [{"r": r, "misleading": m} for r, m in
           [(0.9, False), (0.8, True), (0.2, False), (0.1, True)]]
    assert fit(bad, "r")["f1"] < 1.0, "separable score on non-separable data"
    assert score(toy, "r", -1.0)["recall"] == 1.0        # majority baseline
    # perm p on a perfectly separable toy with one stratum must hit its floor
    p = perm_strata(toy, "r", lambda o: "s", B=2000, seed=1)
    assert abs(p["p"] - 1 / (p["n_arrangements"])) < 0.02, p
    print("self-check OK")
_check()
