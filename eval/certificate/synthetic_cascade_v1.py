#!/usr/bin/env python
"""Controlled cascade simulator: dial redundancy, watch LOO break.

n pure OR-composed refusal gates over Q queries. The redundancy knob is omega:
for a query that is blocked at all, the number of gates that would block it is
    |D(q)| = 1 + Binomial(n-1, omega)
so omega=0 gives a fully COMPLEMENTARY stack (every block is sole-authored,
recapture 0, the regime prior work calls "LOO suffices") and omega=1 a fully
REDUNDANT one (every gate blocks every blocked query, recapture 1). The k
blocking gates are then drawn uniformly at random, so gates are exchangeable.

Value functions, same three as the real RCA system:
  H     unanswerable-but-answered / Q          additive, w <= 0
  F     answerable-but-refused / n_answerable  additive, w >= 0
  risk  unanswerable-answered / answered       RATIO (denominator moves with S)

Everything is exact: Shapley enumerates all 2^n coalitions, no sampling.

Usage: python eval/certificate/synthetic_cascade_v1.py            # sweep + json
       python eval/certificate/synthetic_cascade_v1.py --selftest
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VALUE_FNS = ("H", "F", "risk")
ADDITIVE = ("H", "F")


def draw_world(n, Q, omega, rng, p_unans=0.4, p_block_unans=0.8, p_block_ans=0.15):
    """-> (blockers[Q,n] bool, unans[Q] bool). blockers[q,i] = gate i refuses q."""
    unans = rng.random(Q) < p_unans
    blocked = rng.random(Q) < np.where(unans, p_block_unans, p_block_ans)
    k = 1 + rng.binomial(n - 1, omega, Q)
    # uniform random k-subset per row: rank the columns by iid noise, keep the top k
    rank = rng.random((Q, n)).argsort(1).argsort(1)
    B = (rank < k[:, None]) & blocked[:, None]
    return B, unans


def values(B, unans, n):
    """Exact v(S) for all 2^n coalitions, all three value functions."""
    Q = len(unans)
    n_ans = int((~unans).sum())
    V = {}
    for r in range(n + 1):
        for c in itertools.combinations(range(n), r):
            S = frozenset(c)
            refused = B[:, list(c)].any(1) if c else np.zeros(Q, bool)
            answered = ~refused
            harm = int((answered & unans).sum())
            V[S] = {
                "H": harm / Q,
                "F": int((refused & ~unans).sum()) / n_ans,
                "risk": harm / int(answered.sum()) if answered.any() else 0.0,
            }
    return V


def shapley_loo(V, n, vf):
    """Exact Shapley and leave-one-out, both as marginal contributions to N."""
    full = frozenset(range(n))
    phi, loo = {}, {}
    for i in range(n):
        others = [j for j in range(n) if j != i]
        tot = 0.0
        for k in range(n):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for c in itertools.combinations(others, k):
                S = frozenset(c)
                tot += w * (V[S | {i}][vf] - V[S][vf])
        phi[i] = tot
        loo[i] = V[full][vf] - V[full - {i}][vf]
    return phi, loo


def rates(B, unans, n, vf):
    """Per gate: weighted all-blockers recapture r_w, log-derived r_log, masses.

    w(q) is the value function's own per-query weight (|w| only; sign is
    irrelevant to every ratio here). H counts unanswerable queries, F answerable.
    r_log is what a deployment log affords: pipeline order 0..n-1, a refusal is
    attributed to the FIRST gate in D(q).
    """
    Q = len(unans)
    n_ans = max(int((~unans).sum()), 1)
    if vf == "H":                      # numerator counts unanswerable queries only
        keep, unit = unans, 1.0 / Q
    elif vf == "F":                    # ... answerable only
        keep, unit = ~unans, 1.0 / n_ans
    else:                              # ratio game: no separable weights exist;
        keep, unit = np.ones(Q, bool), 1.0 / Q   # rate over all items (RCA convention)
    w = np.where(keep, unit, 0.0)
    depth = B.sum(1)
    first = np.where(depth > 0, B.argmax(1), -1)
    out = {}
    for i in range(n):
        Bi = B[:, i] & keep
        Wi = float(w[Bi].sum())
        sole = Bi & (depth == 1)
        Si = float(w[sole].sum())
        Ri = keep & (first == i)
        out[i] = {
            "r_w": (Wi - Si) / Wi if Wi > 0 else None,
            "r_log": float((Ri & (depth >= 2)).sum() / Ri.sum()) if Ri.sum() else None,
            "W": Wi, "S": Si, "M": Wi - Si,
            "n_block": int(Bi.sum()), "n_sole": int(sole.sum()), "n_log": int(Ri.sum()),
        }
    return out


def bracket(r, n):
    """[lower, upper] on LOO_i/phi_i given the weighted all-blockers rate r."""
    return (2 * (1 - r) / (2 - r), n * (1 - r) / (n - (n - 1) * r))


def one_run(n, Q, omega, seed, **kw):
    rng = np.random.default_rng(seed)
    B, unans = draw_world(n, Q, omega, rng, **kw)
    V = values(B, unans, n)
    rows = []
    for vf in VALUE_FNS:
        phi, loo = shapley_loo(V, n, vf)
        rt = rates(B, unans, n, vf)
        for i in range(n):
            d = dict(rt[i])
            d.update(n_gates=n, Q=Q, omega=omega, seed=seed, value_fn=vf, gate=i,
                     phi=phi[i], loo=loo[i], gap=phi[i] - loo[i],
                     sign_agrees=(phi[i] > 0) == (loo[i] > 0) if abs(phi[i]) > 1e-12
                     and abs(loo[i]) > 1e-12 else (abs(phi[i]) < 1e-12) == (abs(loo[i]) < 1e-12))
            d["ratio"] = loo[i] / phi[i] if abs(phi[i]) > 1e-12 else None
            if d["r_w"] is not None:
                d["lo"], d["hi"] = bracket(d["r_w"], n)
            else:
                d["lo"] = d["hi"] = None
            rows.append(d)
    return rows


def sweep(n=5, Q=2000, seeds=range(50), omegas=None, **kw):
    omegas = [round(x, 3) for x in np.linspace(0, 1, 11)] if omegas is None else omegas
    rows = []
    for om in omegas:
        for s in seeds:
            rows += one_run(n, Q, om, s, **kw)
    return rows


# ------------------------------------------------------------------ self-check

def selftest():
    n, Q = 4, 800
    # omega=0 => every block is sole-authored => LOO is EXACT on additive games
    for s in range(5):
        for r in one_run(n, Q, 0.0, s):
            if r["value_fn"] in ADDITIVE:
                assert r["r_w"] in (0.0, None), r
                assert abs(r["gap"]) < 1e-12, ("omega=0 must give zero gap", r)
    # omega=1 => every blocked query is blocked by all n => LOO is exactly 0
    for s in range(5):
        for r in one_run(n, Q, 1.0, s):
            if r["value_fn"] in ADDITIVE:
                assert r["r_w"] == 1.0 and abs(r["loo"]) < 1e-12, r
                assert abs(abs(r["gap"]) - r["M"] / n) < 1e-12, r
    # efficiency, every value function including the ratio one
    rng = np.random.default_rng(7)
    B, unans = draw_world(n, Q, 0.5, rng)
    V = values(B, unans, n)
    for vf in VALUE_FNS:
        phi, _ = shapley_loo(V, n, vf)
        assert abs(sum(phi.values()) - (V[frozenset(range(n))][vf] - V[frozenset()][vf])) < 1e-12
    # closed forms: phi_i = sum_{B_i} w/|D|, LOO_i = sum_{O_i} w   (additive games only)
    depth = B.sum(1)
    for vf in ADDITIVE:
        keep = unans if vf == "H" else ~unans
        w = (1.0 / Q if vf == "H" else 1.0 / int((~unans).sum())) * keep
        sgn = -1.0 if vf == "H" else 1.0
        phi, loo = shapley_loo(V, n, vf)
        for i in range(n):
            cf = sgn * float((w[B[:, i]] / depth[B[:, i]]).sum())
            cl = sgn * float(w[B[:, i] & (depth == 1)].sum())
            assert abs(phi[i] - cf) < 1e-12, (vf, i, phi[i], cf)
            assert abs(loo[i] - cl) < 1e-12, (vf, i, loo[i], cl)
    print("selftest OK: omega=0 gap==0, omega=1 LOO==0 and |gap|==M/n, efficiency, closed forms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "synthetic_rows_v1.json")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        rows = sweep()
        a.out.write_text(json.dumps(rows), encoding="utf-8")
        print(f"{len(rows)} rows -> {a.out}")
