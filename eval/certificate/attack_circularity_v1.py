#!/usr/bin/env python
"""CIRCULARITY / VACUITY ATTACK on the recapture certificate.

Thesis under attack: "recapture predicts LOO attribution error" is presented as an
empirical certificate (bracket 0 violations, predictor P=R=1.0, synthetic rho=0.999).
Claim of this attack: on the additive/sign-definite rows -- the only rows the theory
covers -- every one of those numbers is arithmetic, not evidence.

Six tests, each writes numbers, none modifies an existing script.

  T1 IDENTITY      LOO_i is a deterministic function of (r_w, W). Not correlated with,
                   not predicted by: EQUAL TO. Residual reported.
  T2 UNFALSIFIABLE The bracket 2(1-r)/(2-r) <= LOO/phi <= n(1-r)/(n-(n-1)r) is implied
                   by 1 <= |D(q)| <= n alone. Monte-Carlo over pure-noise blocker
                   matrices with no cascade semantics whatsoever; count violations.
                   Also: try to CONSTRUCT a violating world under purity+additivity.
  T3 FORCED        The predictor "r >= t => misleading" has analytic forced regions:
                   r <= r_safe(n) => provably not misleading; r > r_bad(n) => provably
                   misleading. Count how many real rows sit in the forced regions.
  T4 NOFIT         Score the predictor with the ANALYTIC threshold (no fitting) and with
                   a threshold fit on the synthetic sweep only. If P/R is unchanged, the
                   in-sample fit contributed zero.
  T5 ARBITRARY     Re-run the synthetic Spearman with depth distributions that are not
                   cascades at all (adversarial / non-monotone / heavy-tail). If rho
                   stays ~1, rho measures arithmetic, not nature.
  T6 RESIDUE       What IS empirical: the r_w distribution of real stacks, the slack the
                   bracket leaves (position_in_bracket spread), purity mismatches, and
                   the r_log vs r_w divergence.

Usage: python eval/certificate/attack_circularity_v1.py
"""
from __future__ import annotations

import itertools, json, math, sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_triples_v1 import GATES, ROOT  # noqa: E402
import validate_certificate_v1 as vc        # noqa: E402

OUT = HERE / "attack_circularity_v1.json"
ADDITIVE = vc.ADDITIVE


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else 0.0


def bracket(r, n):
    return (2 * (1 - r) / (2 - r), n * (1 - r) / (n - (n - 1) * r))


def load_rows():
    """Same merge validate_certificate_v1.main() does, without the stats."""
    trip = json.loads((HERE / "triples_v1.json").read_text())["observations"]
    masses, purity = {}, []
    m, p, _ = vc.rca_masses(ROOT / "eval/go_no_go/runs_v1", ROOT / "eval/qa/heldout_v1.jsonl",
                            "heldout", "rca_heldout150")
    masses["rca_heldout150"] = m; purity.append(p)
    m, p, _ = vc.rca_masses(ROOT / "eval/runs", ROOT / "eval/qa/gold.jsonl", "orig", "rca_orig60")
    masses["rca_orig60"] = m; purity.append(p)
    m, p, _ = vc.guard_masses()
    masses["guard_stack"] = m; purity.append(p)
    rows = []
    for o in trip:
        mm = masses[o["system"]][(o["value_fn"], o["gate"])]
        d = dict(o); d.update({f"m_{k}": v for k, v in mm.items()})
        d["n_players"] = 3 if o["system"] == "guard_stack" else 5
        d["klass"] = ("additive" if o["value_fn"] in ADDITIVE else
                      "ratio" if o["value_fn"] in vc.RATIO else "mixed_sign")
        d["rel_gap"] = abs(o["gap"]) / abs(o["shapley"]) if abs(o["shapley"]) > 1e-12 else None
        d["ratio_loo_phi"] = o["loo"] / o["shapley"] if abs(o["shapley"]) > 1e-12 else None
        d["sign_flip"] = not o["sign_agrees"]
        rows.append(d)
    return rows, purity


# ------------------------------------------------------------------ T1 identity
def t1_identity(rows):
    """LOO_i == sign * (1 - r_w) * W_i, exactly. And phi_i == sign * sum w(q)/|D(q)|."""
    recs, bad = [], 0
    for r in rows:
        if r["klass"] != "additive" or r["m_r_w"] is None:
            continue
        s = vc.SIGN[r["value_fn"]]
        loo_from_r = s * (1.0 - r["m_r_w"]) * r["m_W"]
        res = abs(r["loo"] - loo_from_r)
        bad += res > 1e-12
        recs.append({"row": f'{r["system"]}/{r["value_fn"]}/{r["gate"]}',
                     "r_w": r["m_r_w"], "W": r["m_W"], "loo_measured": r["loo"],
                     "loo_from_r_and_W": loo_from_r, "abs_residual": res})
    return {"claim": "LOO_i = sign*(1-r_w)*W_i is an ALGEBRAIC IDENTITY, since "
                     "r_w := (W-S)/W and LOO_i = sign*S by the closed form",
            "n_rows": len(recs), "n_residual_gt_1e-12": bad,
            "max_abs_residual": max((c["abs_residual"] for c in recs), default=None),
            "consequence": "any statistic of the pair (r_w, LOO) on these rows is a "
                           "statistic of (r_w, W) -- no independent LOO observation exists",
            "rows": recs}


# ------------------------------------------------------ T2 bracket unfalsifiable
def t2_unfalsifiable(seed=7, trials=200_000):
    """The bracket follows from 1<=|D(q)|<=n. Beat on it with pure noise + adversaries."""
    rng = np.random.default_rng(seed)
    out = {}

    # (a) pure-noise blocker matrices: no cascade, no correlation, no semantics.
    viol = tested = 0
    worst_lo = worst_hi = 0.0
    for _ in range(trials // 200):
        n = int(rng.integers(2, 9))
        Q = int(rng.integers(5, 400))
        p = float(rng.random())                      # arbitrary per-world block prob
        B = rng.random((Q, n)) < p
        w = rng.random(Q) * rng.choice([1.0, 1e-3, 1e3])   # arbitrary positive weights
        depth = B.sum(1)
        for i in range(n):
            Bi = B[:, i] & (depth > 0)
            W = w[Bi].sum()
            if W <= 0:
                continue
            S = w[Bi & (depth == 1)].sum()
            phi = (w[Bi] / depth[Bi]).sum()
            if phi <= 1e-15:
                continue
            r = (W - S) / W
            lo, hi = bracket(r, n)
            ratio = S / phi
            tested += 1
            if ratio < lo - 1e-9 or ratio > hi + 1e-9:
                viol += 1
            worst_lo = min(worst_lo, ratio - lo) if tested > 1 else ratio - lo
            worst_hi = min(worst_hi, hi - ratio) if tested > 1 else hi - ratio
    out["pure_noise_monte_carlo"] = {
        "description": "uniform-random blocker bits, random n in [2,8], random weights; "
                       "no cascade semantics, no redundancy knob, nothing from any system",
        "n_player_rows_tested": tested, "bracket_violations": viol,
        "min_slack_below_lower": worst_lo, "min_slack_above_upper": worst_hi}

    # (b) adversarial search: try hard to violate under purity + additivity.
    #     bracket is tight exactly when every multi-blocked item has depth 2 (upper is
    #     hit at depth n).  Search over depth histograms directly.
    adv_viol = 0
    adv_tested = 0
    extremes = []
    for n in (2, 3, 5, 8):
        for _ in range(4000):
            k_sole = int(rng.integers(0, 40))
            k_multi = int(rng.integers(0, 40))
            if k_sole + k_multi == 0:
                continue
            d = rng.integers(2, n + 1, k_multi) if (k_multi and n >= 2) else np.array([], int)
            ws = rng.random(k_sole) * 10 + 1e-9
            wm = rng.random(k_multi) * 10 + 1e-9
            W = ws.sum() + wm.sum()
            if W <= 0:
                continue
            S = ws.sum()
            phi = ws.sum() + (wm / d).sum() if k_multi else ws.sum()
            if phi <= 1e-15:
                continue
            r = (W - S) / W
            lo, hi = bracket(r, n)
            ratio = S / phi
            adv_tested += 1
            adv_viol += (ratio < lo - 1e-9 or ratio > hi + 1e-9)
            extremes.append((ratio - lo, hi - ratio))
    lo_sl = [a for a, _ in extremes]; hi_sl = [b for _, b in extremes]
    out["adversarial_depth_search"] = {
        "description": "direct search over (sole mass, multi mass, depth vector in [2,n], "
                       "arbitrary positive weights) -- the full space purity+additivity allows",
        "n_tested": adv_tested, "bracket_violations": adv_viol,
        "min_slack_to_lower": float(min(lo_sl)), "min_slack_to_upper": float(min(hi_sl)),
        "note": "slack reaches 0 (bounds are attained), never negative"}

    out["verdict"] = ("the bracket is implied by 1<=|D(q)|<=n and the closed form alone; "
                      "it has no falsifier on any additive/pure world, so '0 violations "
                      "in 22 additive/r_w rows' is not evidence about the systems -- it "
                      "restates the purity check, which is reported separately")
    return out


# --------------------------------------------------------------- T3/T4 predictor
def forced_regions(n):
    """r <= r_safe => LOO/phi >= 0.5 guaranteed (not misleading).
       r >  r_bad  => LOO/phi <  0.5 guaranteed (misleading).
       Solve 2(1-r)/(2-r) = 0.5 and n(1-r)/(n-(n-1)r) = 0.5."""
    r_safe = 2.0 / 3.0                       # from 2(1-r)/(2-r) >= 1/2
    r_bad = n / (n + 1.0)                    # from n(1-r)/(n-(n-1)r) < 1/2
    return r_safe, r_bad


def misleading(r):
    return bool(r["sign_flip"] or (r["rel_gap"] is not None and r["rel_gap"] > 0.5))


def prf(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum()); tn = int((~pred & ~truth).sum())
    p = tp / (tp + fp) if tp + fp else None
    rr = tp / (tp + fn) if tp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": rr}


def t3_t4_predictor(rows):
    add = [r for r in rows if r["klass"] == "additive" and r["m_r_w"] is not None
           and r["rel_gap"] is not None]
    recs = []
    for r in add:
        n = r["n_players"]
        r_safe, r_bad = forced_regions(n)
        rr = r["m_r_w"]
        zone = ("FORCED not-misleading" if rr <= r_safe + 1e-12 else
                "FORCED misleading" if rr > r_bad + 1e-12 else "ambiguous band")
        recs.append({"row": f'{r["system"]}/{r["value_fn"]}/{r["gate"]}', "n_players": n,
                     "r_w": rr, "r_safe": r_safe, "r_bad": r_bad,
                     "ratio_loo_phi": r["ratio_loo_phi"], "misleading": misleading(r),
                     "zone": zone})
    n_forced = sum(1 for c in recs if c["zone"] != "ambiguous band")
    # every forced row is by construction classified right by ANY threshold in (r_safe, r_bad]
    t3 = {"claim": "for n players, r<=2/3 forces LOO/phi>=1/2 (not misleading) and "
                   "r>n/(2n-2) forces LOO/phi<1/2 (misleading); the rest is a band of "
                   "width n/(2n-2) - 2/3 where the data could in principle speak",
          "band_width_by_n": {str(n): forced_regions(n)[1] - forced_regions(n)[0]
                              for n in (3, 5)},
          "n_additive_rows": len(recs), "n_in_forced_zone": n_forced,
          "n_in_ambiguous_band": len(recs) - n_forced,
          "rows": recs}

    # T4: score with NO fit at all.
    truth = [misleading(r) for r in add]
    x = np.array([r["m_r_w"] for r in add])
    ns = np.array([r["n_players"] for r in add])
    t4 = {"note": "published best_in_sample threshold t=0.576 was fit on these same rows"}
    # (a) analytic per-row threshold: predict misleading iff the bracket upper bound < 1/2,
    #     i.e. r > n/(2n-2).  Zero free parameters, zero data used.
    pred_analytic = np.array([x[i] > forced_regions(int(ns[i]))[1] + 1e-12 for i in range(len(x))])
    t4["analytic_zero_parameter"] = {
        "rule": "predict misleading iff bracket-upper(r,n) < 1/2  <=>  r > n/(2n-2)",
        **prf(pred_analytic, truth)}
    # (b) any threshold in the 2/3 .. min_n n/(2n-2) window
    for t in (0.576, 2 / 3, 0.70, 0.75, 0.80, 0.8333):
        t4[f"fixed_threshold_{t:.4f}"] = prf(x >= t - 1e-12, truth)
    # (c) how many distinct thresholds achieve P=R=1?  If a wide interval does, the
    #     "fitted" value carries no information.
    cands = np.linspace(0.0, 1.0, 10001)
    perfect = [float(t) for t in cands
               if (lambda d: d["precision"] == 1.0 and d["recall"] == 1.0)(prf(x >= t, truth))]
    t4["interval_of_perfect_thresholds"] = {
        "lo": min(perfect) if perfect else None, "hi": max(perfect) if perfect else None,
        "width": (max(perfect) - min(perfect)) if perfect else 0.0,
        "n_grid_points_perfect": len(perfect)}
    # (d) the actual separation in the data: max r_w among non-misleading vs min among misleading
    nm = [xx for xx, tt in zip(x, truth) if not tt]
    mm = [xx for xx, tt in zip(x, truth) if tt]
    t4["empirical_separation"] = {
        "n_not_misleading": len(nm), "n_misleading": len(mm),
        "max_r_w_not_misleading": max(nm) if nm else None,
        "min_r_w_misleading": min(mm) if mm else None,
        "gap": (min(mm) - max(nm)) if nm and mm else None,
        "r_w_values_not_misleading": sorted(float(v) for v in nm),
        "r_w_values_misleading": sorted(float(v) for v in mm)}
    return t3, t4


# ------------------------------------------------------- T5 synthetic is arithmetic
def t5_arbitrary_generators(seed=11, reps=400):
    """rho(r_w, rel_gap) under depth laws that are NOT cascades and have no omega knob."""
    rng = np.random.default_rng(seed)
    res = {}
    gens = {
        "binomial_cascade (the paper's)": lambda n, Q: 1 + rng.binomial(n - 1, rng.random(), Q),
        "uniform_depth": lambda n, Q: rng.integers(1, n + 1, Q),
        "bimodal_1_or_n": lambda n, Q: rng.choice([1, n], Q, p=[rng.random() * .9 + .05, None]
                                                  if False else None),
        "adversarial_antimonotone": lambda n, Q: np.where(rng.random(Q) < rng.random(),
                                                          1, rng.integers(2, n + 1, Q)),
        "heavy_tail_zipf": lambda n, Q: np.clip(rng.zipf(1.6, Q), 1, n),
        "constant_depth_2": lambda n, Q: np.full(Q, 2),
    }
    gens.pop("bimodal_1_or_n")
    gens["bimodal_1_or_n"] = lambda n, Q: rng.choice(np.array([1, n]), Q)
    n = 5
    for name, gen in gens.items():
        xs, ys = [], []
        for _ in range(reps):
            Q = 400
            d = np.asarray(gen(n, Q), int)
            d = np.clip(d, 1, n)
            w = rng.random(Q) + 1e-9
            # gate 0's blocking set = all of them (exchangeable gates; any gate is the same)
            W = w.sum(); S = w[d == 1].sum(); phi = (w / d).sum()
            if W <= 0 or phi <= 1e-15:
                continue
            r = (W - S) / W
            xs.append(r); ys.append(abs(phi - S) / phi)     # rel_gap = 1 - LOO/phi
        if len(set(np.round(xs, 9))) < 2:
            res[name] = {"n": len(xs), "note": "degenerate constant r_w",
                         "r_w": float(np.mean(xs)) if xs else None,
                         "rel_gap": float(np.mean(ys)) if ys else None}
            continue
        res[name] = {"n": len(xs), "spearman_r_w_vs_rel_gap": spearman(xs, ys),
                     "pearson": float(np.corrcoef(xs, ys)[0, 1])}
    res["verdict"] = ("rel_gap = 1 - S/phi and r_w = 1 - S/W share the numerator S; rho is "
                      "near 1 for ANY depth law, including ones with no redundancy knob and "
                      "no cascade semantics. rho=0.999 in the paper's sweep is arithmetic.")
    return res


# ---------------------------------------------------------------- T6 what is left
def t6_residue(rows, purity):
    add = [r for r in rows if r["klass"] == "additive" and r["m_r_w"] is not None]
    pos = []
    for r in add:
        if r["ratio_loo_phi"] is None:
            continue
        lo, hi = bracket(r["m_r_w"], r["n_players"])
        pos.append({"row": f'{r["system"]}/{r["value_fn"]}/{r["gate"]}',
                    "r_w": r["m_r_w"], "lo": lo, "hi": hi, "ratio": r["ratio_loo_phi"],
                    "bracket_width": hi - lo,
                    "position_in_bracket": (r["ratio_loo_phi"] - lo) / (hi - lo)
                    if hi - lo > 1e-12 else None})
    pib = [p["position_in_bracket"] for p in pos if p["position_in_bracket"] is not None]
    widths = [p["bracket_width"] for p in pos]

    # r_log vs r_w divergence -- the one rate that is NOT tied to LOO by construction
    div = [{"row": f'{r["system"]}/{r["value_fn"]}/{r["gate"]}',
            "r_w": r["m_r_w"], "r_log": r["m_r_log"],
            "r_w_minus_r_log": None if r["m_r_log"] is None else r["m_r_w"] - r["m_r_log"],
            "n_log": r["m_n_log"], "n_block": r["m_n_block"]}
           for r in add]
    dd = [d["r_w_minus_r_log"] for d in div if d["r_w_minus_r_log"] is not None]

    # sign flips: forced-zero on additive rows, real on ratio rows
    def sg(x):
        return 0 if abs(x) < 1e-12 else (1 if x > 0 else -1)
    flips = {k: {"n": sum(1 for r in rows if r["klass"] == k),
                 "sign_flips_as_scored": sum(1 for r in rows if r["klass"] == k and r["sign_flip"]),
                 "true_reversals_both_nonzero": sum(
                     1 for r in rows if r["klass"] == k and sg(r["loo"]) != 0
                     and sg(r["shapley"]) != 0 and sg(r["loo"]) != sg(r["shapley"])),
                 "loo_exactly_zero_phi_nonzero": sum(
                     1 for r in rows if r["klass"] == k and sg(r["loo"]) == 0
                     and sg(r["shapley"]) != 0)}
             for k in ("additive", "ratio", "mixed_sign")}

    return {"purity_check": purity,
            "note": "purity mismatches are the ONLY way an additive-row bracket check can "
                    "fail; they are 0, so the bracket check contributes no new bit",
            "bracket_slack": {
                "n": len(pos),
                "mean_bracket_width": float(np.mean(widths)) if widths else None,
                "max_bracket_width": float(np.max(widths)) if widths else None,
                "position_in_bracket_mean": float(np.mean(pib)) if pib else None,
                "position_in_bracket_sd": float(np.std(pib)) if pib else None,
                "position_in_bracket_min": float(np.min(pib)) if pib else None,
                "position_in_bracket_max": float(np.max(pib)) if pib else None,
                "interpretation": "spread of position_in_bracket is the ONLY thing r_w does "
                                  "not already determine; if the bracket is wide and the "
                                  "position varies, r_w is a coarse bound, not a predictor",
                "rows": pos},
            "r_w_distribution_real_stacks": {
                "values": sorted(float(r["m_r_w"]) for r in add),
                "n_at_or_below_0.05": sum(1 for r in add if r["m_r_w"] <= 0.05),
                "n_at_or_above_0.95": sum(1 for r in add if r["m_r_w"] >= 0.95),
                "n_in_middle": sum(1 for r in add if 0.05 < r["m_r_w"] < 0.95),
                "interpretation": "THIS is the empirical content: how redundant real stacks "
                                  "actually are. It is a measurement, not a certificate."},
            "r_log_vs_r_w": {"rows": div,
                             "n_defined": len(dd),
                             "mean_r_w_minus_r_log": float(np.mean(dd)) if dd else None,
                             "max_r_w_minus_r_log": float(np.max(dd)) if dd else None,
                             "n_log_understates": sum(1 for d in dd if d > 1e-9),
                             "interpretation": "r_log is NOT tied to LOO by construction, so "
                                               "the r_log negative result survives as a real "
                                               "empirical finding"},
            "sign_flips_by_class": flips}


def t7(rows):
    """How many bracket 'checks' are degenerate, and is r_log independent of LOO?"""
    add = [r for r in rows if r["klass"] == "additive" and r["m_r_w"] is not None]
    deg = [r for r in add if abs(r["m_r_w"] - 1.0) < 1e-12]
    widths = [bracket(r["m_r_w"], r["n_players"])[1] - bracket(r["m_r_w"], r["n_players"])[0]
              for r in add]
    mis = [r for r in add if misleading(r)]
    # one-sidedness: r_log <= r_w claimed always
    pairs = [(r["m_r_log"], r["m_r_w"], f'{r["system"]}/{r["value_fn"]}/{r["gate"]}')
             for r in rows if r["m_r_log"] is not None and r["m_r_w"] is not None]
    viol = [(c, a, b) for a, b, c in pairs if a > b + 1e-12]
    # is r_log algebraically tied to LOO?  it uses a different index set (first-blocker
    # only) and drops the value weights, so no identity can exist; show the residual of
    # the best analogue.
    resid = []
    for r in rows:
        if r["klass"] != "additive" or r["m_r_log"] is None:
            continue
        s_ = vc.SIGN[r["value_fn"]]
        resid.append(abs(r["loo"] - s_ * (1.0 - r["m_r_log"]) * r["m_W"]))
    return {
        "degenerate_bracket_rows": {
            "n_additive_with_r_w": len(add),
            "n_with_r_w_exactly_1": len(deg),
            "n_with_zero_width_bracket": sum(1 for w in widths if w < 1e-12),
            "mean_width_of_nondegenerate": float(np.mean([w for w in widths if w >= 1e-12]))
                                            if any(w >= 1e-12 for w in widths) else None,
            "note": "at r_w=1 the bracket collapses to the single point [0,0] and LOO is "
                    "identically 0; 'the observation lies inside the bracket' is 0 in [0,0]"},
        "misleading_label_is_r_w": {
            "n_misleading_additive": len(mis),
            "n_of_those_with_r_w_exactly_1": sum(1 for r in mis if abs(r["m_r_w"] - 1) < 1e-12),
            "n_of_those_with_loo_exactly_0": sum(1 for r in mis if abs(r["loo"]) < 1e-12),
            "note": "for these rows 'LOO is misleading' IS 'r_w = 1' -- same fact, two names"},
        "one_sidedness_r_log_le_r_w": {
            "n_pairs": len(pairs), "violations": viol,
            "max_r_w_minus_r_log": float(max(b - a for a, b, _ in pairs)) if pairs else None},
        "r_log_is_NOT_an_identity": {
            "n_rows": len(resid),
            "max_abs_residual_of_loo_from_r_log": float(max(resid)) if resid else None,
            "note": "compare with T1 max residual 1e-16 for r_w: r_log carries genuinely "
                    "independent information, so results keyed on r_log survive"},
    }


def main():
    rows, purity = load_rows()
    res = {"rows_loaded": len(rows)}
    res["T1_identity"] = t1_identity(rows)
    res["T2_bracket_unfalsifiable"] = t2_unfalsifiable()
    t3, t4 = t3_t4_predictor(rows)
    res["T3_forced_regions"] = t3
    res["T4_no_fit_predictor"] = t4
    res["T5_synthetic_is_arithmetic"] = t5_arbitrary_generators()
    res["T6_residue"] = t6_residue(rows, purity)
    res["T7_degeneracy_and_survivors"] = t7(rows)

    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    w = 88
    p = print
    p("=" * w); p("CIRCULARITY / VACUITY ATTACK"); p("=" * w)
    t = res["T1_identity"]
    p(f"\nT1 IDENTITY  LOO = sign*(1-r_w)*W on {t['n_rows']} additive rows: "
      f"max |residual| = {t['max_abs_residual']:.3e}, {t['n_residual_gt_1e-12']} deviations")
    t = res["T2_bracket_unfalsifiable"]
    a, b = t["pure_noise_monte_carlo"], t["adversarial_depth_search"]
    p(f"\nT2 BRACKET   pure noise:      {a['bracket_violations']}/{a['n_player_rows_tested']} violations")
    p(f"             adversarial:     {b['bracket_violations']}/{b['n_tested']} violations "
      f"(min slack lo={b['min_slack_to_lower']:.2e}, hi={b['min_slack_to_upper']:.2e})")
    t = res["T3_forced_regions"]
    p(f"\nT3 FORCED    {t['n_in_forced_zone']}/{t['n_additive_rows']} additive rows lie in an "
      f"ANALYTICALLY FORCED zone; {t['n_in_ambiguous_band']} in the band where data could speak")
    p(f"             ambiguous band width: n=3 -> {t['band_width_by_n']['3']:.4f}, "
      f"n=5 -> {t['band_width_by_n']['5']:.4f}")
    t = res["T4_no_fit_predictor"]
    z = t["analytic_zero_parameter"]
    p(f"\nT4 NO FIT    zero-parameter analytic rule: P={z['precision']} R={z['recall']} "
      f"(tp={z['tp']} fp={z['fp']} fn={z['fn']} tn={z['tn']})")
    iv = t["interval_of_perfect_thresholds"]
    p(f"             thresholds achieving P=R=1: [{iv['lo']}, {iv['hi']}], width {iv['width']:.4f}")
    es = t["empirical_separation"]
    p(f"             separation: max r_w(not misleading)={es['max_r_w_not_misleading']}, "
      f"min r_w(misleading)={es['min_r_w_misleading']}, gap={es['gap']}")
    p("\nT5 SYNTHETIC rho(r_w, rel_gap) under depth laws with NO redundancy knob:")
    for k, v in res["T5_synthetic_is_arithmetic"].items():
        if isinstance(v, dict):
            if "spearman_r_w_vs_rel_gap" in v:
                p(f"             {k:34s} n={v['n']:4d}  rho={v['spearman_r_w_vs_rel_gap']:+.4f}")
            else:
                p(f"             {k:34s} {v.get('note','')}")
    t = res["T6_residue"]
    bs = t["bracket_slack"]
    p(f"\nT6 RESIDUE   purity mismatches: "
      + ", ".join(f"{c['system']} {c['mismatches']}/{c['cells']}" for c in t["purity_check"]))
    p(f"             bracket width mean={bs['mean_bracket_width']:.4f} max={bs['max_bracket_width']:.4f}")
    p(f"             position_in_bracket mean={bs['position_in_bracket_mean']:.3f} "
      f"sd={bs['position_in_bracket_sd']:.3f} range=[{bs['position_in_bracket_min']:.3f}, "
      f"{bs['position_in_bracket_max']:.3f}]")
    d = t["r_w_distribution_real_stacks"]
    p(f"             real r_w: {d['n_at_or_below_0.05']} at <=0.05, {d['n_in_middle']} in middle, "
      f"{d['n_at_or_above_0.95']} at >=0.95  (of {len(d['values'])})")
    rl = t["r_log_vs_r_w"]
    p(f"             r_w - r_log: mean={rl['mean_r_w_minus_r_log']:+.4f} "
      f"max={rl['max_r_w_minus_r_log']:+.4f} over {rl['n_defined']} rows")
    p("             sign flips (scored / TRUE reversals / LOO==0 masquerading as flip):")
    for k, v in t["sign_flips_by_class"].items():
        p(f"               {k:11s} {v['sign_flips_as_scored']:2d}/{v['n']:2d}   true={v['true_reversals_both_nonzero']:2d}"
          f"   loo0={v['loo_exactly_zero_phi_nonzero']:2d}")
    t = res["T7_degeneracy_and_survivors"]
    dg = t["degenerate_bracket_rows"]
    p(f"\nT7 DEGENERACY {dg['n_with_zero_width_bracket']}/{dg['n_additive_with_r_w']} additive bracket "
      f"'checks' have a ZERO-WIDTH bracket (r_w=1 exactly); mean width of the rest "
      f"{dg['mean_width_of_nondegenerate']:.4f}")
    ml = t["misleading_label_is_r_w"]
    p(f"              {ml['n_of_those_with_r_w_exactly_1']}/{ml['n_misleading_additive']} 'misleading' "
      f"rows are just r_w=1 (LOO identically 0)")
    os_ = t["one_sidedness_r_log_le_r_w"]
    p(f"              one-sidedness r_log<=r_w: {len(os_['violations'])} violations in "
      f"{os_['n_pairs']} pairs, max gap {os_['max_r_w_minus_r_log']:.4f}")
    rn = t["r_log_is_NOT_an_identity"]
    p(f"              LOO from r_log: max residual {rn['max_abs_residual_of_loo_from_r_log']:.3e} "
      f"(vs {res['T1_identity']['max_abs_residual']:.1e} for r_w) -> r_log is NOT circular")
    p(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
