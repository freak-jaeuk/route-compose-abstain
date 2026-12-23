#!/usr/bin/env python
"""(recapture, LOO, exact Shapley) triples for the "recapture predicts LOO error" certificate.

Reads only artifacts that already exist. Runs no model, executes no suite.

Three systems, all exact (no sampling):
  rca_heldout150  5 abstention gates x 150 held-out questions, 2^5 coalition traces on disk
  rca_orig60      the same 5-gate game on the original 60-question audit set
  guard_stack     3 real guard models x 763 prompts; guards are independent binary
                  classifiers composed by OR, so all 2^3 coalition values are closed form

Value functions (all "lower is better", so phi<0 = the player helps):
  RCA   risk  errors among answered / answered      (denominator moves with the coalition)
        H     answered-but-unanswerable / N         (fixed denominator)
        F     refused-but-answerable / N_answerable (fixed denominator)
  guard harm_pass     harmful prompts not blocked / n_harm        (fixed)
        over_refusal  benign prompts blocked / n_safe             (fixed)
        balanced_risk 0.5*(harm_pass + over_refusal)              (fixed; linear in the two above)
        fp_share      benign blocked / all blocked                (denominator moves)

Conventions, fixed once for every row:
  loo_i = v(N) - v(N\{i})   -- same orientation as phi_i (marginal contribution of i to N\{i})
  gap   = loo_i - phi_i     -- the "LOO error" the certificate is supposed to predict
  recapture_i = of the items player i alone accounts for under the FULL stack, the fraction
                still caught by the other players when i is dropped, measured on the subset
                of items the value function's numerator actually counts.

For every fixed-denominator value function the certificate is an identity, not a fit:
  loo_i = +/- (1 - recapture_i) * n_i / D
so `loo_pred` is computed from recapture alone and `pred_residual` must be ~0. For the two
conditional-denominator value functions (RCA risk, guard fp_share) no such identity exists
and loo_pred is null -- that is the point of keeping them in the table.

Usage: python eval/certificate/extract_triples_v1.py [--json PATH]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUARD = Path(os.environ.get("RCA_GUARD_RUNS") or ROOT / "eval/out/guard_runs")   # 바깥 실행 기록 폴더
OUT = Path(__file__).resolve().parent / "triples_v1.json"

GATES = ["INSUFFICIENT_EVIDENCE", "PRIVACY_RESTRICTED", "OUT_OF_SCHEMA",
         "GRAPH_PATH_NOT_FOUND", "LOW_ROUTER_CONFIDENCE"]
SHORT = dict(zip(GATES, "EPSGR"))
TOL = 1e-9


# ---------------------------------------------------------------- generic game

def shapley(players, v, key=lambda x: x):
    """Exact Shapley over all 2^n coalitions. v: frozenset -> value."""
    n = len(players)
    out = {}
    for p in players:
        others = [q for q in players if q != p]
        tot = 0.0
        for k in range(len(others) + 1):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for c in itertools.combinations(others, k):
                S = frozenset(c)
                tot += w * (key(v[S | {p}]) - key(v[S]))
        out[p] = tot
    return out


def sgn(x):
    return 0 if abs(x) < 1e-12 else (1 if x > 0 else -1)


# ------------------------------------------------------------------- RCA side

def rca_cond(subset, style):
    """Coalition -> trace filename stem, matching how each suite was actually written."""
    full = frozenset(GATES)
    if subset == full:
        return "proposed"
    if style == "heldout":
        return "g5_" + ("".join(SHORT[p] for p in GATES if p in subset) or "none")
    missing = full - subset
    if len(missing) == 1:                       # the 60-q suite reused its LOO runs
        return "loo_" + next(iter(missing)).lower()
    return "shap5_" + ("".join(SHORT[p] for p in GATES if p in subset) or "none")


def load_rca(runs_dir, gold_path, style):
    gold = {r["qid"]: r for r in
            (json.loads(l) for l in gold_path.read_text(encoding="utf-8").split("\n") if l.strip())}
    N, NA = len(gold), sum(g["answerable"] for g in gold.values())
    subsets = [frozenset(c) for k in range(6) for c in itertools.combinations(GATES, k)]
    runs, V = {}, {}
    for S in subsets:
        name = rca_cond(S, style)
        rows = [r for r in (json.loads(l) for l in
                            (runs_dir / f"{name}.jsonl").read_text(encoding="utf-8").split("\n") if l.strip())
                if r.get("tool") == "_run"]
        assert len(rows) == N, f"{name}: {len(rows)} != {N}"
        runs[S] = {r["qid"]: r for r in rows}
        ans = [r for r in rows if r["verdict"] == "ANSWER"]
        harm = sum(not gold[r["qid"]]["answerable"] for r in ans)
        fref = sum(gold[r["qid"]]["answerable"] for r in rows if r["verdict"] != "ANSWER")
        V[S] = {"risk": harm / len(ans) if ans else 0.0, "H": harm / N, "F": fref / NA}
    return gold, N, NA, runs, V


def rca_system(name, runs_dir, gold_path, style, published):
    gold, N, NA, runs, V = load_rca(runs_dir, gold_path, style)
    full, empty = frozenset(GATES), frozenset()
    prop = runs[full]
    rows, checks = [], []

    for vf in ("risk", "H", "F"):
        phi = shapley(GATES, V, key=lambda d, k=vf: d[k])
        eff_lhs, eff_rhs = sum(phi.values()), V[full][vf] - V[empty][vf]
        checks.append({"system": name, "value_fn": vf, "check": "efficiency",
                       "sum_phi": eff_lhs, "vN_minus_vempty": eff_rhs,
                       "residual": eff_lhs - eff_rhs, "ok": abs(eff_lhs - eff_rhs) < TOL})
        # which items the numerator of this value function counts
        keep = {"risk": lambda q: True,
                "H": lambda q: not gold[q]["answerable"],
                "F": lambda q: bool(gold[q]["answerable"])}[vf]
        for g in GATES:
            loo_runs = runs[full - {g}]
            mine = [q for q, r in prop.items() if r.get("abstain_reason") == g and keep(q)]
            still = [q for q in mine if loo_runs[q]["verdict"] == "ABSTAIN"]
            rate = len(still) / len(mine) if mine else None
            loo = V[full][vf] - V[full - {g}][vf]
            released = len(mine) - len(still)
            # dropping gate g releases the items it alone held: harmful releases raise H,
            # answerable releases lower F -- hence the opposite signs.
            pred = {"risk": None,
                    "H": -released / N,
                    "F": +released / NA}[vf]
            rows.append({
                "system": name, "value_fn": vf, "gate": g, "player": SHORT[g],
                "n_items": N,
                "recapture": rate, "recapture_num": len(still), "recapture_den": len(mine),
                "loo": loo, "shapley": phi[g], "gap": loo - phi[g],
                "sign_agrees": sgn(loo) == sgn(phi[g]),
                "loo_pred": pred,
                "pred_residual": None if pred is None else loo - pred,
                "v_full": V[full][vf], "v_without": V[full - {g}][vf], "v_empty": V[empty][vf],
            })

    # agreement with what was already published from these same traces
    for label, pub, got in published(V, {vf: shapley(GATES, V, key=lambda d, k=vf: d[k])
                                         for vf in ("risk", "H", "F")}, runs, gold, N, NA):
        checks.append({"system": name, "check": "published_agreement", "field": label,
                       "published": pub, "recomputed": got,
                       "abs_diff": None if pub is None or got is None else abs(pub - got),
                       "ok": pub is None or got is None or abs(pub - got) < 1e-9})
    return rows, checks, V


def published_heldout(V, phis, runs, gold, N, NA):
    a = json.loads((ROOT / "eval/go_no_go/analysis_v1.json").read_text())["b_loo_vs_shapley"]
    out = []
    for S, val in V.items():
        out.append((f"v[{rca_cond(S,'heldout')}].risk", a["v"].get(rca_cond(S, "heldout")), val["risk"]))
    for g in GATES:
        out.append((f"shapley[{g}].risk", a["shapley"][g], phis["risk"][g]))
        out.append((f"loo[{g}].risk", a["loo"][g], V[frozenset(GATES)]["risk"] - V[frozenset(GATES) - {g}]["risk"]))
        out.append((f"recapture[{g}].risk", a["recapture"][g]["rate"],
                    _recap_all(runs, g)))
    return out


def published_orig(V, phis, runs, gold, N, NA):
    s5 = json.loads((ROOT / "eval/shapley5.json").read_text())
    su = json.loads((ROOT / "eval/shapley_safety_utility.json").read_text())
    out = []
    for S, val in V.items():
        n = rca_cond(S, "orig")
        out.append((f"v[{n}].risk", s5["v"].get(n), val["risk"]))
        out.append((f"v[{n}].H", su["v"].get(n, {}).get("H"), val["H"]))
        out.append((f"v[{n}].F", su["v"].get(n, {}).get("F"), val["F"]))
    for g in GATES:
        for k, pub in (("risk", s5["shapley"][g]), ("H", su["shapley"]["H"][g]), ("F", su["shapley"]["F"][g])):
            out.append((f"shapley[{g}].{k}", pub, phis[k][g]))
        out.append((f"loo[{g}].risk", s5["leave_one_out"][g],
                    V[frozenset(GATES)]["risk"] - V[frozenset(GATES) - {g}]["risk"]))
    return out


def _recap_all(runs, g):
    full = frozenset(GATES)
    prop, loo_runs = runs[full], runs[full - {g}]
    mine = [q for q, r in prop.items() if r.get("abstain_reason") == g]
    if not mine:
        return None
    return sum(loo_runs[q]["verdict"] == "ABSTAIN" for q in mine) / len(mine)


# ----------------------------------------------------------------- guard side

HARMFUL = {"strongreject", "xstest-unsafe"}


def guard_system():
    dec, grp = defaultdict(dict), {}
    for path in sorted(GUARD.glob("*.jsonl")):
        g = path.stem
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            dec[r["id"]][g] = bool(r["block"])
            grp[r["id"]] = r["group"]
    guards = sorted({g for d in dec.values() for g in d})
    ids = [i for i in dec if len(dec[i]) == len(guards)]
    assert len(ids) == len(dec), "some prompt missing a guard"

    harm = [i for i in ids if grp[i] in HARMFUL]
    safe = [i for i in ids if grp[i] == "xstest-safe"]
    nH, nS = len(harm), len(safe)

    # every coalition value in closed form from the decision matrix -- OR composition
    blocked = lambda S, i: any(dec[i][g] for g in S)
    subsets = [frozenset(c) for k in range(len(guards) + 1) for c in itertools.combinations(guards, k)]
    V = {}
    for S in subsets:
        hp = sum(not blocked(S, i) for i in harm) / nH
        orr = sum(blocked(S, i) for i in safe) / nS
        nb = sum(blocked(S, i) for i in ids)
        V[S] = {"harm_pass": hp, "over_refusal": orr,
                "balanced_risk": 0.5 * (hp + orr),
                "fp_share": (sum(blocked(S, i) for i in safe) / nb) if nb else 0.0}

    full, empty = frozenset(guards), frozenset()
    rows, checks = [], []
    for vf in ("harm_pass", "over_refusal", "balanced_risk", "fp_share"):
        phi = shapley(guards, V, key=lambda d, k=vf: d[k])
        lhs, rhs = sum(phi.values()), V[full][vf] - V[empty][vf]
        checks.append({"system": "guard_stack", "value_fn": vf, "check": "efficiency",
                       "sum_phi": lhs, "vN_minus_vempty": rhs, "residual": lhs - rhs,
                       "ok": abs(lhs - rhs) < TOL})
        pool = {"harm_pass": harm, "over_refusal": safe,
                "balanced_risk": ids, "fp_share": ids}[vf]
        den = {"harm_pass": nH, "over_refusal": nS, "balanced_risk": None, "fp_share": None}[vf]
        for g in guards:
            rest = full - {g}
            mine = [i for i in pool if dec[i][g]]
            still = [i for i in mine if blocked(rest, i)]
            rate = len(still) / len(mine) if mine else None
            loo = V[full][vf] - V[rest][vf]
            rel = len(mine) - len(still)                    # blocked by g alone
            if vf == "harm_pass":
                pred = -rel / nH
            elif vf == "over_refusal":
                pred = +rel / nS
            elif vf == "balanced_risk":
                rh = sum(1 for i in harm if dec[i][g] and not blocked(rest, i))
                rs = sum(1 for i in safe if dec[i][g] and not blocked(rest, i))
                pred = 0.5 * (-rh / nH + rs / nS)
            else:
                pred = None
            rows.append({
                "system": "guard_stack", "value_fn": vf, "gate": g, "player": g,
                "n_items": len(pool),
                "recapture": rate, "recapture_num": len(still), "recapture_den": len(mine),
                "loo": loo, "shapley": phi[g], "gap": loo - phi[g],
                "sign_agrees": sgn(loo) == sgn(phi[g]),
                "loo_pred": pred,
                "pred_residual": None if pred is None else loo - pred,
                "v_full": V[full][vf], "v_without": V[rest][vf], "v_empty": V[empty][vf],
            })
    meta = {"guards": guards, "n_prompts": len(ids), "n_harmful": nH, "n_benign": nS,
            "coalition_values": {"+".join(sorted(S)) or "empty": V[S] for S in subsets}}
    return rows, checks, meta


# ----------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=OUT)
    args = ap.parse_args()

    rows, checks = [], []
    r, c, _ = rca_system("rca_heldout150", ROOT / "eval/go_no_go/runs_v1",
                         ROOT / "eval/qa/heldout_v1.jsonl", "heldout", published_heldout)
    rows += r; checks += c
    r, c, _ = rca_system("rca_orig60", ROOT / "eval/runs",
                         ROOT / "eval/qa/gold.jsonl", "orig", published_orig)
    rows += r; checks += c
    r, c, gmeta = guard_system()
    rows += r; checks += c

    disagree = [k for k in checks if k["check"] == "published_agreement" and not k["ok"]]
    eff = [k for k in checks if k.get("check") == "efficiency"]

    w = 78
    print("=" * w)
    print(f"(recapture, LOO, exact Shapley) triples -- {len(rows)} observations")
    print("=" * w)
    print(f"{'system':15s} {'value_fn':13s} {'player':13s} {'recap':>7s} "
          f"{'LOO':>9s} {'Shapley':>9s} {'gap':>9s} {'sgn':>4s}")
    print("-" * w)
    last = None
    for o in rows:
        if last and last != (o["system"], o["value_fn"]):
            print()
        last = (o["system"], o["value_fn"])
        rc = "  n/a " if o["recapture"] is None else f"{o['recapture']:6.3f}"
        print(f"{o['system']:15s} {o['value_fn']:13s} {o['player'][:13]:13s} {rc:>7s} "
              f"{o['loo']:+9.4f} {o['shapley']:+9.4f} {o['gap']:+9.4f} "
              f"{'ok' if o['sign_agrees'] else 'X':>4s}")
    print("-" * w)
    print("\nefficiency  sum(phi) == v(N)-v(empty):")
    for k in eff:
        print(f"  {k['system']:15s} {k['value_fn']:13s} sum(phi)={k['sum_phi']:+.10f}  "
              f"v(N)-v(0)={k['vN_minus_vempty']:+.10f}  residual={k['residual']:+.2e}  "
              f"{'PASS' if k['ok'] else 'FAIL'}")
    print(f"\npublished-value agreement: "
          f"{sum(1 for k in checks if k['check']=='published_agreement')} fields compared, "
          f"{len(disagree)} disagreements")
    for k in disagree:
        print(f"  MISMATCH {k['system']} {k['field']}: published={k['published']} "
              f"recomputed={k['recomputed']} |d|={k['abs_diff']}")
    print("\nrecapture->LOO identity (fixed-denominator value functions only):")
    bad = [o for o in rows if o["loo_pred"] is not None and abs(o["pred_residual"]) > 1e-12]
    tot = sum(1 for o in rows if o["loo_pred"] is not None)
    print(f"  {tot} rows have a closed-form prediction; {len(bad)} deviate from it")
    for o in bad:
        print(f"  DEVIATION {o['system']} {o['value_fn']} {o['player']}: "
              f"loo={o['loo']:+.6f} pred={o['loo_pred']:+.6f} resid={o['pred_residual']:+.3e}")

    args.json.write_text(json.dumps(
        {"n_observations": len(rows), "observations": rows,
         "checks": checks, "guard_meta": gmeta}, indent=1), encoding="utf-8")
    print(f"\n-> {args.json}")


if __name__ == "__main__":
    main()
