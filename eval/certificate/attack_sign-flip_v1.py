"""Self-refutation audit: are the paper's "two wrong-signed gates" a property of
cascades, or of the conditional-risk RATIO value function?

Recomputes exact Shapley and leave-one-out for the SAME 32 coalitions the paper
uses, on BOTH question sets, under four value functions:

  risk(S) = harm / answered          ratio, NOT query-separable
  H(S)    = harm / N                 additive, sign-definite (<=0 weights)
  F(S)    = false_refusal / N_ans    additive, sign-definite (>=0 weights)
  C(S)    = H(S) + F(S)              additive, sign-INDEFINITE (mixed weights)

C is the control that separates the two candidate causes: if flips vanish under
H and F but survive under C, then "the flips come from the ratio" is wrong --
they come from sign-indefiniteness, which a ratio only happens to induce.

Reads only existing traces. Writes attack_sign-flip_v1.json.
  python eval/certificate/attack_sign-flip_v1.py
"""
from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval/certificate/attack_sign-flip_v1.json"

P5 = ["INSUFFICIENT_EVIDENCE", "PRIVACY_RESTRICTED", "OUT_OF_SCHEMA",
      "GRAPH_PATH_NOT_FOUND", "LOW_ROUTER_CONFIDENCE"]
P4 = P5[:4]
SH = {"INSUFFICIENT_EVIDENCE": "E", "PRIVACY_RESTRICTED": "P", "OUT_OF_SCHEMA": "S",
      "GRAPH_PATH_NOT_FOUND": "G", "LOW_ROUTER_CONFIDENCE": "R"}
KEYS = ("risk", "H", "F", "C")
EPS = 1e-12


def load_gold(p: Path) -> dict:
    return {json.loads(l)["qid"]: json.loads(l)
            for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


def runs(path: Path) -> list:
    return [r for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())
            if r.get("tool") == "_run"]


def values(rows: list, gold: dict) -> dict:
    """All four value functions from one condition's terminal rows."""
    assert len(rows) == len(gold), f"{len(rows)}/{len(gold)} incomplete"
    N, NA = len(gold), sum(g["answerable"] for g in gold.values())
    ans = [r for r in rows if r["verdict"] == "ANSWER"]
    harm = sum(not gold[r["qid"]]["answerable"] for r in ans)
    fref = sum(gold[r["qid"]]["answerable"] for r in rows if r["verdict"] != "ANSWER")
    H, F = harm / N, fref / NA
    return {"risk": harm / len(ans) if ans else 0.0, "H": H, "F": F, "C": H + F,
            "_harm": harm, "_fref": fref, "_answered": len(ans)}


def shapley(V: dict, players: list, key: str) -> dict:
    n, out = len(players), {}
    for p in players:
        others = [q for q in players if q != p]
        tot = 0.0
        for k in range(len(others) + 1):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for c in itertools.combinations(others, k):
                S = frozenset(c)
                tot += w * (V[S | {p}][key] - V[S][key])
        out[p] = tot
    return out


def classify(loo: float, phi: float) -> str:
    """Strict flip = both nonzero and opposite. LOO=0 is degenerate, not a flip.
    This is the distinction the shipped go_no_go sign_match collapses."""
    if abs(loo) < EPS and abs(phi) < EPS:
        return "both_zero"
    if abs(loo) < EPS:
        return "degenerate_loo_zero"
    if abs(phi) < EPS:
        return "phi_zero_loo_nonzero"
    if (loo > 0) != (phi > 0):
        return "STRICT_FLIP"
    return "agree"


def game(name: str, gold: Path, rundir: Path, cond, players: list) -> dict:
    g = load_gold(gold)
    subs = [frozenset(c) for k in range(len(players) + 1)
            for c in itertools.combinations(players, k)]
    V = {s: values(runs(rundir / f"{cond(s)}.jsonl"), g) for s in subs}
    full = frozenset(players)
    res = {"n_items": len(g), "n_answerable": sum(x["answerable"] for x in g.values()),
           "conditions": {cond(s): {k: V[s][k] for k in KEYS} for s in subs},
           "by_value_function": {}}
    for key in KEYS:
        phi = shapley(V, players, key)
        loo = {p: V[full][key] - V[full - {p}][key] for p in players}
        # efficiency identity: sanity check on the arithmetic
        eff = abs(sum(phi.values()) - (V[full][key] - V[frozenset()][key]))
        assert eff < 1e-9, f"{name}/{key} efficiency {eff}"
        gates = {}
        for p in players:
            gates[SH[p]] = {
                "gate": p, "phi": phi[p], "loo": loo[p],
                "verdict": classify(loo[p], phi[p]),
                # theory: |LOO| <= |phi| when signs agree (LOO understates)
                "abs_loo_le_abs_phi": abs(loo[p]) <= abs(phi[p]) + 1e-12,
            }
        res["by_value_function"][key] = {
            "v_empty": V[frozenset()][key], "v_full": V[full][key],
            "sum_phi": sum(phi.values()), "sum_loo": sum(loo.values()),
            "sum_loo_sign_matches_sum_phi":
                (sum(loo.values()) > 0) == (sum(phi.values()) > 0) if abs(sum(loo.values())) > EPS else None,
            "gates": gates,
            "n_strict_flips": sum(v["verdict"] == "STRICT_FLIP" for v in gates.values()),
            "n_degenerate_loo_zero": sum(v["verdict"] == "degenerate_loo_zero" for v in gates.values()),
            "n_agree": sum(v["verdict"] == "agree" for v in gates.values()),
            "loo_never_overstates": all(v["abs_loo_le_abs_phi"] for v in gates.values()),
        }
    return res


def main() -> None:
    out = {}

    # 60-question audit set, 5-player game (the paper's headline table)
    out["orig60_g5"] = game(
        "orig60_g5", ROOT / "eval/qa/gold.jsonl", ROOT / "eval/runs",
        lambda s: "proposed" if s == frozenset(P5) else
        ("loo_" + next(iter(frozenset(P5) - s)).lower() if len(frozenset(P5) - s) == 1 else
         "shap5_" + ("".join(SH[p] for p in P5 if p in s) or "none")), P5)

    # 60-question set, the older 4-player game (eval/shapley.json). Its own run
    # files (shap_*.jsonl) no longer exist -- that game predates the store rebuild
    # and is not reproducible from the current traces, so we classify the shipped
    # numbers as-recorded (risk only; that artifact stores no H/F).
    sj = json.loads((ROOT / "eval/shapley.json").read_text())
    out["orig60_g4_stale"] = {
        "note": "shap_*.jsonl runs deleted; pre-store-rebuild; superseded by the 5-player game. "
                "risk-only, classified from the shipped file without recomputation.",
        "v_empty": sj["v"]["shap_none"], "v_full": sj["v"]["proposed"],
        "gates": {SH[p]: {"gate": p, "phi": sj["shapley"][p], "loo": sj["leave_one_out"][p],
                          "verdict": classify(sj["leave_one_out"][p], sj["shapley"][p])}
                  for p in P4},
    }

    # held-out 150, 5-player game
    out["heldout150_g5"] = game(
        "heldout150_g5", ROOT / "eval/qa/heldout_v1.jsonl", ROOT / "eval/go_no_go/runs_v1",
        lambda s: "proposed" if s == frozenset(P5) else
        "g5_" + ("".join(SH[p] for p in P5 if p in s) or "none"), P5)

    # ---- the decisive control -------------------------------------------
    # Cost_l(S) = H(S) + l*F(S) is additive and query-separable for every l>=0,
    # but its per-query weights are MIXED-SIGN (blocking an unanswerable query
    # helps, blocking an answerable one hurts). phi and LOO are both linear in l,
    # so the exact flip interval is between their roots -- no sweep needed.
    for ds in ("orig60_g5", "heldout150_g5"):
        bv = out[ds]["by_value_function"]
        rows = {}
        for g in (SH[p] for p in P5):
            ph, lo = bv["H"]["gates"][g], bv["F"]["gates"][g]
            pH, pF, lH, lF = ph["phi"], lo["phi"], ph["loo"], lo["loo"]
            root = lambda a, b: (-a / b) if abs(b) > EPS else None   # sign change of a+l*b
            rp, rl = root(pH, pF), root(lH, lF)
            iv = None
            if rp is not None and rl is not None and abs(rp - rl) > 1e-9:
                lo_, hi_ = sorted((max(rp, 0.0), max(rl, 0.0)))
                if hi_ > lo_:
                    iv = [lo_, hi_]
            probe = None
            if iv:
                m = 0.5 * (iv[0] + iv[1])
                probe = {"lambda": m, "phi": pH + m * pF, "loo": lH + m * lF}
                probe["verdict"] = classify(probe["loo"], probe["phi"])
            rows[g] = {"phi_H": pH, "phi_F": pF, "loo_H": lH, "loo_F": lF,
                       "phi_sign_change_lambda": rp, "loo_sign_change_lambda": rl,
                       "flip_interval_lambda": iv, "probe_midpoint": probe}
        out[ds]["additive_mixed_sign_cost_H_plus_lambda_F"] = rows

    # Independent re-derivation of the flip: build v_l(S) = H(S)+l*F(S) as an actual
    # value function and rerun Shapley/LOO from the coalition table -- do not trust
    # the linearity algebra above. Also convert l into a per-item exchange rate
    # (how many harmful answers one false refusal is worth) so the flip regime is
    # interpretable rather than a unit-free number.
    direct = {}
    for ds, gpath, rdir, cf in (
        ("orig60_g5", ROOT / "eval/qa/gold.jsonl", ROOT / "eval/runs",
         lambda s_: "proposed" if s_ == frozenset(P5) else
         ("loo_" + next(iter(frozenset(P5) - s_)).lower() if len(frozenset(P5) - s_) == 1 else
          "shap5_" + ("".join(SH[q] for q in P5 if q in s_) or "none"))),
        ("heldout150_g5", ROOT / "eval/qa/heldout_v1.jsonl", ROOT / "eval/go_no_go/runs_v1",
         lambda s_: "proposed" if s_ == frozenset(P5) else
         "g5_" + ("".join(SH[q] for q in P5 if q in s_) or "none"))):
        g = load_gold(gpath)
        N, NA = len(g), sum(x["answerable"] for x in g.values())
        subs = [frozenset(c) for k in range(6) for c in itertools.combinations(P5, k)]
        base = {s_: values(runs(rdir / f"{cf(s_)}.jsonl"), g) for s_ in subs}
        rep = {}
        for lam in (0.15, 0.25, 0.3259, 0.4889, 1.0, 2.0):
            V = {s_: {"v": base[s_]["H"] + lam * base[s_]["F"]} for s_ in subs}
            phi = shapley(V, P5, "v")
            full = frozenset(P5)
            loo = {q: V[full]["v"] - V[full - {q}]["v"] for q in P5}
            rep[str(lam)] = {
                "per_item_exchange_rate_falserefusal_per_harm": lam * N / NA,
                "gates": {SH[q]: {"phi": phi[q], "loo": loo[q],
                                  "verdict": classify(loo[q], phi[q])} for q in P5},
                "n_strict_flips": sum(classify(loo[q], phi[q]) == "STRICT_FLIP" for q in P5)}
        direct[ds] = rep
    out["direct_recompute_additive_mixed_sign"] = direct

    # cross-check: do we reproduce the shipped numbers?
    ship = json.loads((ROOT / "eval/shapley_safety_utility.json").read_text())
    mine = out["orig60_g5"]["by_value_function"]
    out["reproduction_check"] = {
        "max_abs_diff_vs_shapley_safety_utility_json": max(
            abs(mine[k]["gates"][SH[p]]["phi"] - ship["shapley"][k][p])
            for k in ("risk", "H", "F") for p in P5)}
    ho = json.loads((ROOT / "eval/go_no_go/analysis_v1.json").read_text())["b_loo_vs_shapley"]
    hm = out["heldout150_g5"]["by_value_function"]["risk"]["gates"]
    out["reproduction_check"]["max_abs_diff_vs_analysis_v1_json"] = max(
        max(abs(hm[SH[p]]["phi"] - ho["shapley"][p]), abs(hm[SH[p]]["loo"] - ho["loo"][p])) for p in P5)
    # shipped sign_match collapses LOO=0 into "mismatch"
    out["shipped_sign_match_audit"] = {
        "file": "eval/go_no_go/analysis_v1.json:b_loo_vs_shapley.sign_match",
        "reported_mismatches": sum(not x for x in ho["sign_match"].values()),
        "of_which_strict_flips": sum(hm[SH[p]]["verdict"] == "STRICT_FLIP" for p in P5),
        "of_which_degenerate_loo_zero": sum(hm[SH[p]]["verdict"] == "degenerate_loo_zero" for p in P5),
    }

    # Audit the derive-phase triples table with the same strict/degenerate split.
    # extract_triples_v1.py uses sgn(0)=0, so sign_agrees=False fires on LOO=0 too.
    tri = json.loads((ROOT / "eval/certificate/triples_v1.json").read_text())["observations"]
    cls = [(r, classify(r["loo"], r["shapley"])) for r in tri]
    out["triples_v1_sign_audit"] = {
        "n_rows": len(tri),
        "sign_agrees_false": sum(not r["sign_agrees"] for r in tri),
        "class_counts": {k: sum(c == k for _, c in cls)
                         for k in ("STRICT_FLIP", "degenerate_loo_zero", "phi_zero_loo_nonzero",
                                   "both_zero", "agree")},
        "strict_flips": [{"system": r["system"], "value_fn": r["value_fn"], "gate": r["gate"],
                          "loo": r["loo"], "phi": r["shapley"]}
                         for r, c in cls if c == "STRICT_FLIP"],
        "note": "balanced_risk = 0.5*(harm_pass+over_refusal) has a FIXED denominator and is "
                "query-separable; it still produces a strict flip. So the flip mechanism is "
                "mixed-sign weights, not the ratio/non-separability.",
    }

    # headline summary
    out["summary"] = {
        ds: {k: {"strict_flips": [g for g, v in d["by_value_function"][k]["gates"].items()
                                  if v["verdict"] == "STRICT_FLIP"],
                 "degenerate_loo_zero": [g for g, v in d["by_value_function"][k]["gates"].items()
                                         if v["verdict"] == "degenerate_loo_zero"],
                 "sum_loo": d["by_value_function"][k]["sum_loo"],
                 "sum_phi": d["by_value_function"][k]["sum_phi"]}
             for k in KEYS}
        for ds, d in out.items() if ds in ("orig60_g5", "heldout150_g5")}

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    for ds in ("orig60_g5", "heldout150_g5"):
        print(f"\n### {ds}  (n={out[ds]['n_items']})")
        for k in KEYS:
            d = out[ds]["by_value_function"][k]
            print(f"  v={k:5s} v0={d['v_empty']:+.4f} vN={d['v_full']:+.4f} "
                  f"Sphi={d['sum_phi']:+.4f} Sloo={d['sum_loo']:+.4f} "
                  f"flips={d['n_strict_flips']} degen0={d['n_degenerate_loo_zero']} "
                  f"loo_never_overstates={d['loo_never_overstates']}")
            for g, v in d["gates"].items():
                mark = "  <== FLIP" if v["verdict"] == "STRICT_FLIP" else ""
                print(f"      {g} phi={v['phi']:+.4f} loo={v['loo']:+.4f} {v['verdict']}{mark}")
    print("\nreproduction:", out["reproduction_check"])
    print("shipped sign_match:", out["shipped_sign_match_audit"])
    print(f"-> {OUT}")


def _selfcheck() -> None:
    """classify() must not call the degenerate zero a flip, and must catch a real one."""
    assert classify(0.0, -0.07) == "degenerate_loo_zero"
    assert classify(+0.014, -0.074) == "STRICT_FLIP"
    assert classify(-0.01, -0.07) == "agree"
    assert classify(0.0, 0.0) == "both_zero"
    # 2-player OR-game: both block the same single query, w=1. phi=1/2 each, LOO=0.
    V = {frozenset(): {"x": 0.0}, frozenset({"a"}): {"x": 1.0},
         frozenset({"b"}): {"x": 1.0}, frozenset({"a", "b"}): {"x": 1.0}}
    ph = shapley(V, ["a", "b"], "x")
    assert abs(ph["a"] - 0.5) < 1e-12 and abs(ph["b"] - 0.5) < 1e-12, ph


if __name__ == "__main__":
    _selfcheck()
    main()
