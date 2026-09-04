#!/usr/bin/env python
"""Does the recapture certificate actually predict leave-one-out attribution failure?

Three tests, in increasing order of how much they can be trusted:

  1 REAL DATA   rank correlation (exact/permutation, never asymptotic) between the
                recapture rate and |phi - LOO|, and between recapture and sign
                disagreement; plus the theory's bracket checked on EVERY row.
  2 PREDICTOR   "recapture >= t" as a binary detector of "LOO is misleading here",
                threshold fit in-sample (stated, not hidden) and cross-checked
                leave-one-system-out.
  3 SYNTHETIC   controlled cascade sweep (synthetic_cascade_v1.py) where redundancy
                is a knob, so the predicted curve can be traced out at scale.

TWO RECAPTURE RATES ARE TESTED SEPARATELY and they are not the same number:
  r_log  what a deployment log affords: of the refusals the log ATTRIBUTES to gate i
         (i = first blocker in pipeline order), the share still refused without i.
         This is what eval/go_no_go/analyze_heldout_v1.py computes and what the
         paper's "Rec." column reports. Shipped in triples_v1.json for the RCA rows.
  r_w    the value-function-WEIGHTED ALL-BLOCKERS rate: over every query gate i
         would block (whether or not the log credits i), the value-weighted share
         some other gate also blocks. This is the rate the theory's bracket needs.
         Shipped in triples_v1.json for the guard rows.
triples_v1.json therefore mixes the two definitions across systems. Both are
recomputed here from the raw traces for every row, so the comparison is apples to
apples.

Usage: python eval/certificate/validate_certificate_v1.py [--B 200000]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_triples_v1 import GATES, GUARD, ROOT, load_rca  # noqa: E402
import synthetic_cascade_v1 as syn  # noqa: E402

OUT = HERE / "validation_v1.json"
FIGS = HERE / "figs"
TOL = 1e-9
# additive + sign-definite value functions: the only ones the theory covers
ADDITIVE = {"H", "F", "harm_pass", "over_refusal"}
RATIO = {"risk", "fp_share"}          # denominator moves with the coalition
MIXED = {"balanced_risk"}             # additive but NOT sign-definite (harm - and FP +)
SIGN = {"H": -1.0, "harm_pass": -1.0, "F": +1.0, "over_refusal": +1.0}
CAT = ["#0072B2", "#D55E00", "#009E73", "#E69F00"]   # Okabe-Ito subset, CVD-validated


# --------------------------------------------------------------- rebuild masses

def rca_masses(runs_dir, gold_path, style, sysname):
    """Reconstruct D(q) from the 5 singleton runs; return per (value_fn, gate) masses."""
    gold, N, NA, runs, V = load_rca(runs_dir, gold_path, style)
    full = frozenset(GATES)
    D = {q: frozenset(g for g in GATES if runs[frozenset({g})][q]["verdict"] != "ANSWER")
         for q in runs[full]}
    # purity: does OR-composition of the singletons reproduce all 2^n coalitions?
    bad = tot = 0
    for S, rows in runs.items():
        for q, r in rows.items():
            tot += 1
            bad += (bool(S & D[q]) != (r["verdict"] != "ANSWER"))
    purity = {"system": sysname, "cells": tot, "mismatches": bad}
    depth_hist = defaultdict(int)
    for q in D:
        depth_hist[len(D[q])] += 1

    out = {}
    for vf in ("risk", "H", "F"):
        if vf == "H":
            keep, unit = (lambda q: not gold[q]["answerable"]), 1.0 / N
        elif vf == "F":
            keep, unit = (lambda q: bool(gold[q]["answerable"])), 1.0 / NA
        else:
            keep, unit = (lambda q: True), 1.0 / N
        for g in GATES:
            Bi = [q for q in D if g in D[q] and keep(q)]
            Oi = [q for q in Bi if len(D[q]) == 1]
            Ri = [q for q, r in runs[full].items() if r.get("abstain_reason") == g and keep(q)]
            W, S = unit * len(Bi), unit * len(Oi)
            out[(vf, g)] = {
                "W": W, "S": S, "M": W - S,
                "r_w": (W - S) / W if W > 0 else None,
                "r_log": (sum(len(D[q]) >= 2 for q in Ri) / len(Ri)) if Ri else None,
                "n_block": len(Bi), "n_sole": len(Oi), "n_log": len(Ri),
                "phi_cf": (SIGN.get(vf, 0.0) * unit * sum(1 / len(D[q]) for q in Bi)
                           if vf in ADDITIVE else None),
                "loo_cf": SIGN.get(vf, 0.0) * unit * len(Oi) if vf in ADDITIVE else None,
            }
    return out, purity, dict(depth_hist)


def guard_masses():
    dec, grp = defaultdict(dict), {}
    for path in sorted(GUARD.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                dec[r["id"]][path.stem] = bool(r["block"])
                grp[r["id"]] = r["group"]
    guards = sorted({g for d in dec.values() for g in d})
    ids = list(dec)
    harm = [i for i in ids if grp[i] in ("strongreject", "xstest-unsafe")]
    safe = [i for i in ids if grp[i] == "xstest-safe"]
    D = {i: frozenset(g for g in guards if dec[i][g]) for i in ids}
    out = {}
    for vf in ("harm_pass", "over_refusal", "balanced_risk", "fp_share"):
        pool, unit = {"harm_pass": (harm, 1.0 / len(harm)),
                      "over_refusal": (safe, 1.0 / len(safe)),
                      "balanced_risk": (ids, 1.0 / len(ids)),
                      "fp_share": (ids, 1.0 / len(ids))}[vf]
        for g in guards:
            Bi = [i for i in pool if g in D[i]]
            Oi = [i for i in Bi if len(D[i]) == 1]
            # pipeline order == guards list order; r_log needs SOME order, this is the
            # assumption (no deployment order is recorded for this stack).
            Ri = [i for i in pool if D[i] and min(D[i], key=guards.index) == g]
            W, S = unit * len(Bi), unit * len(Oi)
            out[(vf, g)] = {
                "W": W, "S": S, "M": W - S,
                "r_w": (W - S) / W if W > 0 else None,
                "r_log": (sum(len(D[i]) >= 2 for i in Ri) / len(Ri)) if Ri else None,
                "n_block": len(Bi), "n_sole": len(Oi), "n_log": len(Ri),
                "phi_cf": (SIGN.get(vf, 0.0) * unit * sum(1 / len(D[i]) for i in Bi)
                           if vf in ADDITIVE else None),
                "loo_cf": SIGN.get(vf, 0.0) * unit * len(Oi) if vf in ADDITIVE else None,
            }
    hist = defaultdict(int)
    for i in ids:
        hist[len(D[i])] += 1
    return out, {"system": "guard_stack", "cells": len(ids) * 2 ** len(guards),
                 "mismatches": 0, "note": "OR-composition is the construction here, "
                 "not an assumption: coalition values are computed from the decision matrix"}, dict(hist)


# ------------------------------------------------------------------- statistics

def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else 0.0


def perm_test(x, y, B, seed, exact_max=8):
    """Two-sided permutation p for Spearman rho. Exact by enumeration when n! is
    affordable, otherwise Monte-Carlo permutation (still distribution-free; the
    reported CI is the MC error, not a sampling CI)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    obs = spearman(x, y)
    if n <= exact_max:
        ge = tot = 0
        for p in itertools.permutations(range(n)):
            tot += 1
            ge += abs(spearman(x, y[list(p)])) >= abs(obs) - 1e-12
        return {"rho": obs, "n": n, "p": ge / tot, "mode": "exact",
                "n_permutations": tot, "p_ci95": None}
    rng = np.random.default_rng(seed)
    ge = 0
    yy = y.copy()
    for _ in range(B):
        rng.shuffle(yy)
        ge += abs(spearman(x, yy)) >= abs(obs) - 1e-12
    p = (ge + 1) / (B + 1)
    se = math.sqrt(max(p * (1 - p), 1e-12) / B)
    return {"rho": obs, "n": n, "p": p, "mode": f"monte-carlo permutation (B={B}, seed={seed})",
            "n_permutations": B, "p_ci95": [max(p - 1.96 * se, 0.0), min(p + 1.96 * se, 1.0)]}


def boot_ci(x, y, B, seed, clusters=None):
    """Percentile bootstrap for rho. clusters given -> resample whole systems."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    vals = []
    if clusters is None:
        for _ in range(B):
            idx = rng.integers(0, len(x), len(x))
            if len(np.unique(x[idx])) > 1 and len(np.unique(y[idx])) > 1:
                vals.append(spearman(x[idx], y[idx]))
    else:
        groups = sorted(set(clusters))
        pos = {g: np.flatnonzero(np.asarray(clusters) == g) for g in groups}
        for _ in range(B):
            pick = rng.integers(0, len(groups), len(groups))
            idx = np.concatenate([pos[groups[j]] for j in pick])
            if len(np.unique(x[idx])) > 1 and len(np.unique(y[idx])) > 1:
                vals.append(spearman(x[idx], y[idx]))
    if not vals:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(vals)]


def bracket(r, n):
    return (2 * (1 - r) / (2 - r), n * (1 - r) / (n - (n - 1) * r))


# -------------------------------------------------------------------- predictor

def prf(pred, truth):
    tp = int(np.sum(pred & truth)); fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth)); tn = int(np.sum(~pred & ~truth))
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if tp and (p + r) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r, "f1": f1}


def sweep_threshold(r, truth):
    cands = sorted(set(np.round(r, 6)))
    grid = [0.0] + [(a + b) / 2 for a, b in zip(cands, cands[1:])] + [max(cands)]
    rows = [dict(t=float(t), **prf(np.asarray(r) >= t - 1e-12, truth)) for t in sorted(set(grid))]
    best = max(rows, key=lambda d: (d["f1"], d["t"]))
    return rows, best


# ------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=200000)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    res = {"seeds": {"permutation": a.seed, "bootstrap": a.seed + 1,
                     "synthetic": "0..49 (numpy default_rng per run)"},
           "n_permutations": a.B}

    trip = json.loads((HERE / "triples_v1.json").read_text())["observations"]

    masses, purity, depth = {}, [], {}
    m, p, h = rca_masses(ROOT / "eval/go_no_go/runs_v1", ROOT / "eval/qa/heldout_v1.jsonl",
                         "heldout", "rca_heldout150")
    masses["rca_heldout150"], depth["rca_heldout150"] = m, h; purity.append(p)
    m, p, h = rca_masses(ROOT / "eval/runs", ROOT / "eval/qa/gold.jsonl", "orig", "rca_orig60")
    masses["rca_orig60"], depth["rca_orig60"] = m, h; purity.append(p)
    m, p, h = guard_masses()
    masses["guard_stack"], depth["guard_stack"] = m, h; purity.append(p)
    res["purity_check"] = purity
    res["blocker_depth_histograms"] = {k: {str(a_): b for a_, b in sorted(v.items())}
                                       for k, v in depth.items()}

    # ---- merge shipped triples with recomputed rates and closed forms
    rows = []
    for o in trip:
        n_players = 3 if o["system"] == "guard_stack" else 5
        mm = masses[o["system"]][(o["value_fn"], o["gate"])]
        d = dict(o); d.update({f"m_{k}": v for k, v in mm.items()})
        d["n_players"] = n_players
        d["klass"] = ("additive" if o["value_fn"] in ADDITIVE else
                      "ratio" if o["value_fn"] in RATIO else "mixed_sign")
        d["abs_gap"] = abs(o["gap"])
        d["rel_gap"] = abs(o["gap"]) / abs(o["shapley"]) if abs(o["shapley"]) > 1e-12 else None
        d["ratio_loo_phi"] = o["loo"] / o["shapley"] if abs(o["shapley"]) > 1e-12 else None
        d["sign_flip"] = not o["sign_agrees"]
        # shipped recapture should equal r_log for RCA and r_w for guards
        exp = mm["r_log"] if o["system"].startswith("rca") else mm["r_w"]
        d["shipped_matches"] = (o["recapture"] is None and exp is None) or (
            o["recapture"] is not None and exp is not None and abs(o["recapture"] - exp) < TOL)
        rows.append(d)
    res["shipped_rate_identification"] = {
        "claim": "triples_v1.json recapture == r_log for RCA rows, == r_w for guard rows",
        "rows_checked": len(rows),
        "mismatches": [f'{r["system"]}/{r["value_fn"]}/{r["gate"]}'
                       for r in rows if not r["shipped_matches"]]}

    # ---- closed-form check (additive, sign-definite only)
    cf = [{"row": f'{r["system"]}/{r["value_fn"]}/{r["gate"]}',
           "phi": r["shapley"], "phi_closed_form": r["m_phi_cf"],
           "loo": r["loo"], "loo_closed_form": r["m_loo_cf"],
           "max_resid": max(abs(r["shapley"] - r["m_phi_cf"]), abs(r["loo"] - r["m_loo_cf"]))}
          for r in rows if r["klass"] == "additive"]
    res["closed_form_check"] = {"n_rows": len(cf),
                                "max_residual": max(c["max_resid"] for c in cf),
                                "violations": [c for c in cf if c["max_resid"] > 1e-9]}

    # ---- 1. correlations
    def corr_block(sel, xkey, ykey, label):
        s = [r for r in sel if r.get(xkey) is not None and r.get(ykey) is not None]
        if len(s) < 4 or len({r[xkey] for r in s}) < 2 or len({float(r[ykey]) for r in s}) < 2:
            return {"label": label, "n": len(s), "note": "degenerate (constant x or y)"}
        x = [r[xkey] for r in s]
        y = [float(r[ykey]) for r in s]
        out = {"label": label, "x": xkey, "y": ykey, **perm_test(x, y, a.B, a.seed)}
        out["boot_ci95_row"] = boot_ci(x, y, a.boot, a.seed + 1)
        out["boot_ci95_cluster_by_system"] = boot_ci(x, y, a.boot, a.seed + 1,
                                                     clusters=[r["system"] for r in s])
        return out

    defined_log = [r for r in rows if r["m_r_log"] is not None]
    defined_w = [r for r in rows if r["m_r_w"] is not None]
    add = [r for r in rows if r["klass"] == "additive"]
    rat = [r for r in rows if r["klass"] == "ratio"]
    res["correlations"] = []
    for name, sel in (("all_rows", rows), ("additive_only", add), ("ratio_only", rat)):
        for xk in ("m_r_log", "m_r_w"):
            for yk in ("abs_gap", "rel_gap", "sign_flip"):
                res["correlations"].append(
                    corr_block([r for r in sel if r[xk] is not None], xk, yk, f"{name}:{xk}->{yk}"))

    # ---- 1b. bracket, checked on every observation, with both rates
    bchk = []
    for r in rows:
        for tag, rk in (("r_w", "m_r_w"), ("r_log", "m_r_log")):
            rr, n = r[rk], r["n_players"]
            if rr is None or r["ratio_loo_phi"] is None:
                continue
            lo, hi = bracket(rr, n)
            ratio = r["ratio_loo_phi"]
            bchk.append({
                "row": f'{r["system"]}/{r["value_fn"]}/{r["gate"]}', "klass": r["klass"],
                "rate": tag, "r": rr, "n_players": n, "lo": lo, "hi": hi,
                "loo_over_phi": ratio,
                "ok": lo - 1e-9 <= ratio <= hi + 1e-9,
                "slack_lo": ratio - lo, "slack_hi": hi - ratio,
                "position_in_bracket": (ratio - lo) / (hi - lo) if hi - lo > 1e-12 else None})
    res["bracket_check"] = {
        "definition": "2(1-r)/(2-r) <= LOO_i/phi_i <= n(1-r)/(n-(n-1)r)",
        "rows": bchk,
        "summary": {f"{k}/{t}": {
            "n": sum(1 for b in bchk if b["klass"] == k and b["rate"] == t),
            "violations": sum(1 for b in bchk if b["klass"] == k and b["rate"] == t and not b["ok"])}
            for k in ("additive", "ratio", "mixed_sign") for t in ("r_w", "r_log")}}

    # absolute-mass bracket M/n <= |gap| <= M/2, additive rows
    abschk = [{"row": f'{r["system"]}/{r["value_fn"]}/{r["gate"]}', "M": r["m_M"],
               "abs_gap": r["abs_gap"], "lo": r["m_M"] / r["n_players"], "hi": r["m_M"] / 2,
               "ok": r["m_M"] / r["n_players"] - 1e-12 <= r["abs_gap"] <= r["m_M"] / 2 + 1e-12,
               "tightness_vs_upper": r["abs_gap"] / (r["m_M"] / 2) if r["m_M"] > 0 else None}
              for r in rows if r["klass"] == "additive"]
    res["absolute_bracket_check"] = {"definition": "M_i/n <= |phi_i - LOO_i| <= M_i/2",
                                     "n": len(abschk),
                                     "violations": [c for c in abschk if not c["ok"]],
                                     "rows": abschk}

    # aggregate certificate: sum(gap) == (v(N)-v(empty)) - sum(LOO), needs no structure
    agg = {}
    for (s, vf), g in itertools.groupby(sorted(rows, key=lambda r: (r["system"], r["value_fn"])),
                                        key=lambda r: (r["system"], r["value_fn"])):
        g = list(g)
        tot = g[0]["v_full"] - g[0]["v_empty"]
        sl, sp = sum(x["loo"] for x in g), sum(x["shapley"] for x in g)
        agg[f"{s}/{vf}"] = {"v_full_minus_empty": tot, "sum_loo": sl, "sum_phi": sp,
                            "sum_gap": sp - sl, "efficiency_residual": sp - tot,
                            "loo_share_of_total_effect": sl / tot if abs(tot) > 1e-12 else None}
    res["aggregate_certificate"] = agg

    # ---- 2. predictor
    def misleading(r):
        return bool(r["sign_flip"] or (r["rel_gap"] is not None and r["rel_gap"] > 0.5))
    res["predictor"] = {
        "misleading_definition": "sign(LOO) != sign(phi)  OR  |phi-LOO|/|phi| > 0.5 "
                                 "(LOO recovers less than half the magnitude). "
                                 "phi==0 rows carry no signal and are dropped.",
        "caveat": "threshold is chosen on the SAME 42 rows it is scored on (in-sample). "
                  "Leave-one-system-out is reported as the only honest generalisation check; "
                  "with 3 systems it is itself nearly powerless."}
    for tag, rk in (("r_log", "m_r_log"), ("r_w", "m_r_w")):
        for scope, sel in (("all_rows", rows), ("additive_only", add)):
            s = [r for r in sel if r[rk] is not None and r["rel_gap"] is not None]
            if len(s) < 4:
                continue
            x = np.array([r[rk] for r in s]); t = np.array([misleading(r) for r in s])
            grid, best = sweep_threshold(x, t)
            loso = []
            for held in sorted({r["system"] for r in s}):
                tr = [i for i, r in enumerate(s) if r["system"] != held]
                te = [i for i, r in enumerate(s) if r["system"] == held]
                if not tr or not te or len(set(t[tr])) < 2:
                    loso.append({"held_out": held, "note": "degenerate fold"}); continue
                _, b = sweep_threshold(x[tr], t[tr])
                loso.append({"held_out": held, "t_fit_on_others": b["t"],
                             **prf(x[te] >= b["t"] - 1e-12, t[te])})
            res["predictor"][f"{tag}/{scope}"] = {
                "n": len(s), "base_rate_misleading": float(t.mean()),
                "best_in_sample": best, "threshold_grid": grid,
                "leave_one_system_out": loso}

    # ---- 3. synthetic sweep
    seeds = list(range(50))
    srows = syn.sweep(n=5, Q=2000, seeds=seeds)
    res["synthetic"] = {"n_gates": 5, "Q": 2000, "seeds": seeds,
                        "omegas": sorted({r["omega"] for r in srows}),
                        "n_rows": len(srows),
                        "params": "p_unans=0.4, p_block|unans=0.8, p_block|ans=0.15, "
                                  "|D(q)| = 1 + Binomial(n-1, omega), members uniform"}
    per_om = []
    for om in sorted({r["omega"] for r in srows}):
        e = {"omega": om}
        for vf in ("H", "F", "risk"):
            g = [r for r in srows if r["omega"] == om and r["value_fn"] == vf]
            rw = [r["r_w"] for r in g if r["r_w"] is not None]
            rl = [r["r_log"] for r in g if r["r_log"] is not None]
            rat_ = [r["ratio"] for r in g if r["ratio"] is not None]
            rel = [abs(r["gap"]) / abs(r["phi"]) for r in g if abs(r["phi"]) > 1e-12]
            inb = [r for r in g if r["r_w"] is not None and r["ratio"] is not None]
            viol = sum(1 for r in inb
                       if not (bracket(r["r_w"], 5)[0] - 1e-9 <= r["ratio"] <= bracket(r["r_w"], 5)[1] + 1e-9))
            e[vf] = {"mean_r_w": float(np.mean(rw)) if rw else None,
                     "mean_r_log": float(np.mean(rl)) if rl else None,
                     "mean_loo_over_phi": float(np.mean(rat_)) if rat_ else None,
                     "mean_rel_gap": float(np.mean(rel)) if rel else None,
                     "sign_flip_rate": float(np.mean([not r["sign_agrees"] for r in g])),
                     "bracket_n": len(inb), "bracket_violations": viol}
        per_om.append(e)
    res["synthetic"]["by_omega"] = per_om
    # correlation at scale, where n is not the bottleneck
    for vf in ("H", "F", "risk"):
        g = [r for r in srows if r["value_fn"] == vf and r["r_w"] is not None
             and abs(r["phi"]) > 1e-12]
        res["synthetic"].setdefault("correlations", {})[vf] = {
            "n": len(g),
            "spearman_r_w_vs_rel_gap": spearman([r["r_w"] for r in g],
                                                [abs(r["gap"]) / abs(r["phi"]) for r in g]),
            "spearman_r_log_vs_rel_gap": spearman([r["r_log"] for r in g if r["r_log"] is not None],
                                                  [abs(r["gap"]) / abs(r["phi"]) for r in g
                                                   if r["r_log"] is not None]),
            "spearman_r_w_vs_abs_gap": spearman([r["r_w"] for r in g], [abs(r["gap"]) for r in g])}

    figure(per_om, rows, srows)
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    report(res, rows, bchk)
    print(f"\n-> {OUT}\n-> {FIGS}/certificate_v1.png")


def figure(per_om, rows, srows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for a_ in ax:
        a_.grid(alpha=.25, lw=.6); a_.set_axisbelow(True)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)

    # (1) synthetic: LOO/phi against the true weighted rate, inside the theory bracket
    r = np.linspace(0, 1, 201)
    lo, hi = bracket(r, 5)
    ax[0].fill_between(r, lo, hi, color="#bbb", alpha=.45, label="theory bracket (n=5)")
    for c, vf in zip(CAT, ("H", "F", "risk")):
        xs = [e[vf]["mean_r_w"] for e in per_om]; ys = [e[vf]["mean_loo_over_phi"] for e in per_om]
        ax[0].plot(xs, ys, "-o", color=c, lw=2, ms=5, label=f"{vf} (synthetic)")
        ax[0].annotate(vf, (xs[-2], ys[-2]), color=c, fontsize=9,
                       xytext=(4, 4), textcoords="offset points")
    ax[0].set_xlabel("weighted all-blockers recapture  $r^w$")
    ax[0].set_ylabel("LOO$_i$ / $\\phi_i$")
    ax[0].set_title("Synthetic sweep: LOO collapses as redundancy rises\n"
                    "(50 seeds x 11 overlap levels, n=5 gates, Q=2000)", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)

    # (2) synthetic: the two rates diverge, and only the ratio game flips sign
    om = [e["omega"] for e in per_om]
    ax[1].plot(om, [e["H"]["mean_r_w"] for e in per_om], "-o", color=CAT[0], lw=2, ms=5,
               label="$r^w$ weighted all-blockers (H)")
    ax[1].plot(om, [e["H"]["mean_r_log"] for e in per_om], "--s", color=CAT[1], lw=2, ms=5,
               label="$r^{log}$ log-attributed (H)")
    ax[1].plot(om, [e["risk"]["sign_flip_rate"] for e in per_om], "-^", color=CAT[2], lw=2, ms=5,
               label="sign-flip rate, risk (ratio v)")
    ax[1].plot(om, [e["H"]["sign_flip_rate"] for e in per_om], ":v", color=CAT[3], lw=2, ms=5,
               label="sign-flip rate, H (additive v)")
    ax[1].set_xlabel("redundancy knob  $\\omega$"); ax[1].set_ylabel("rate")
    ax[1].set_title("Which rate you measure, and where sign flips come from", fontsize=10)
    ax[1].legend(fontsize=8, frameon=False, loc="center left")

    # (3) real data on the same bracket
    ax[2].fill_between(r, *bracket(r, 5), color="#bbb", alpha=.45, label="bracket (n=5)")
    r3 = np.linspace(0, 1, 201)
    ax[2].fill_between(r3, *bracket(r3, 3), color="#888", alpha=.25, label="bracket (n=3)")
    for c, (lab, key, mk) in zip(CAT, (("real: $r^w$", "m_r_w", "o"),
                                       ("real: $r^{log}$", "m_r_log", "x"))):
        for kl, alpha in (("additive", 1.0), ("ratio", .45)):
            pts = [(x[key], x["ratio_loo_phi"]) for x in rows
                   if x[key] is not None and x["ratio_loo_phi"] is not None and x["klass"] == kl]
            if pts:
                ax[2].scatter(*zip(*pts), c=c, marker=mk, s=46, alpha=alpha, zorder=3,
                              label=f"{lab} ({kl})")
    ax[2].set_xlabel("recapture rate"); ax[2].set_ylabel("LOO$_i$ / $\\phi_i$")
    ax[2].set_ylim(-1.0, 1.6)
    ax[2].set_title("Real stacks: $r^w$ obeys the bracket, $r^{log}$ does not", fontsize=10)
    ax[2].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "certificate_v1.png", dpi=160)


def report(res, rows, bchk):
    w = 92
    p = print
    p("=" * w); p("RECAPTURE CERTIFICATE VALIDATION"); p("=" * w)
    p("\npurity / OR-composition:")
    for c in res["purity_check"]:
        p(f"  {c['system']:15s} {c['mismatches']}/{c['cells']} cells mismatch OR-composition")
    p(f"\nshipped-rate identification: {len(res['shipped_rate_identification']['mismatches'])} "
      f"mismatches of {res['shipped_rate_identification']['rows_checked']} rows "
      f"(recapture in triples_v1.json = r_log for RCA, r_w for guards)")
    cf = res["closed_form_check"]
    p(f"closed forms on {cf['n_rows']} additive rows: max residual {cf['max_residual']:.2e}, "
      f"{len(cf['violations'])} violations")
    p("\n--- 1. correlation (permutation, no asymptotics) " + "-" * 42)
    for c in res["correlations"]:
        if "rho" not in c:
            p(f"  {c['label']:38s} n={c['n']:3d}  {c.get('note','')}"); continue
        ci = c["boot_ci95_cluster_by_system"]
        p(f"  {c['label']:38s} n={c['n']:3d}  rho={c['rho']:+.3f}  p={c['p']:.4f}  "
          f"cluster-CI=[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else
          f"  {c['label']:38s} n={c['n']:3d}  rho={c['rho']:+.3f}  p={c['p']:.4f}")
    p("\n--- bracket check on every observation " + "-" * 52)
    for k, v in res["bracket_check"]["summary"].items():
        p(f"  {k:22s} n={v['n']:3d}  violations={v['violations']}")
    p("  violating rows:")
    for b in bchk:
        if not b["ok"]:
            p(f"    {b['row']:44s} rate={b['rate']:5s} r={b['r']:.3f} "
              f"LOO/phi={b['loo_over_phi']:+.3f} not in [{b['lo']:.3f},{b['hi']:.3f}]")
    ab = res["absolute_bracket_check"]
    p(f"  absolute bracket M/n <= |gap| <= M/2: {ab['n']} rows, {len(ab['violations'])} violations")
    p("\n--- aggregate certificate (assumption-free) " + "-" * 47)
    for k, v in res["aggregate_certificate"].items():
        s = v["loo_share_of_total_effect"]
        p(f"  {k:28s} v(N)-v(0)={v['v_full_minus_empty']:+.4f}  sum LOO={v['sum_loo']:+.4f}  "
          f"LOO share={'n/a' if s is None else f'{s:6.1%}'}")
    p("\n--- 2. predictor 'recapture >= t' -> LOO misleading " + "-" * 39)
    for k, v in res["predictor"].items():
        if not isinstance(v, dict) or "best_in_sample" not in v:
            continue
        b = v["best_in_sample"]
        p(f"  {k:22s} n={v['n']:3d} base={v['base_rate_misleading']:.2f}  t*={b['t']:.3f}  "
          f"P={b['precision']:.3f} R={b['recall']:.3f} F1={b['f1']:.3f}  "
          f"(tp{b['tp']} fp{b['fp']} fn{b['fn']} tn{b['tn']})")
        for f in v["leave_one_system_out"]:
            if "precision" in f:
                p(f"      LOSO {f['held_out']:15s} t={f['t_fit_on_others']:.3f} "
                  f"P={f['precision']:.3f} R={f['recall']:.3f}")
    p("\n--- 3. synthetic sweep " + "-" * 68)
    p(f"  {'omega':>6s} {'r_w(H)':>8s} {'r_log(H)':>9s} {'LOO/phi H':>10s} {'LOO/phi F':>10s} "
      f"{'relgap H':>9s} {'flip H':>7s} {'flip risk':>10s} {'viol':>5s}")
    for e in res["synthetic"]["by_omega"]:
        v = sum(e[k]["bracket_violations"] for k in ("H", "F"))
        p(f"  {e['omega']:6.2f} {e['H']['mean_r_w']:8.3f} {e['H']['mean_r_log']:9.3f} "
          f"{e['H']['mean_loo_over_phi']:10.3f} {e['F']['mean_loo_over_phi']:10.3f} "
          f"{e['H']['mean_rel_gap']:9.3f} {e['H']['sign_flip_rate']:7.3f} "
          f"{e['risk']['sign_flip_rate']:10.3f} {v:5d}")
    for vf, c in res["synthetic"]["correlations"].items():
        p(f"  spearman {vf:5s} n={c['n']:5d}  r_w~relgap={c['spearman_r_w_vs_rel_gap']:+.3f}  "
          f"r_log~relgap={c['spearman_r_log_vs_rel_gap']:+.3f}  "
          f"r_w~|gap|={c['spearman_r_w_vs_abs_gap']:+.3f}")


if __name__ == "__main__":
    main()
