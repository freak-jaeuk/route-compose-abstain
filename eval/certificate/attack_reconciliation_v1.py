#!/usr/bin/env python
"""RECONCILIATION ATTACK on the synthetic sweep vs arXiv 2605.27621.

Two charges:
 (a) Prior work claims LOO *ranks* bottleneck agents as well as combinatorial
     methods.  Our sweep only ever reported magnitudes (loo/phi, rel_gap,
     sign flips).  Does the sweep show the RANKING failing?
 (b) Is the simulator rigged / can it represent their game at all?  Their
     agents are complementary capability providers with continuous quality
     degradation; ours are binary OR-blockers.

Everything here is new analysis; nothing in synthetic_cascade_v1.py is touched
(it is imported, read-only).

  python attack_reconciliation_v1.py             # full run -> json
  python attack_reconciliation_v1.py --selftest
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, kendalltau

import synthetic_cascade_v1 as sc

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- rank helpers

def rank_agree(phi, loo, use_abs=True):
    """Rank agreement between the exact and the cheap attribution over gates.

    Bottleneck identification is about magnitude of influence, so the default
    compares |phi| against |loo|.  Returns spearman, kendall, top1 hit
    (ties in loo broken by expectation), and the loo tie fraction.
    """
    a = np.abs(np.asarray(phi, float)) if use_abs else np.asarray(phi, float)
    b = np.abs(np.asarray(loo, float)) if use_abs else np.asarray(loo, float)
    n = len(a)
    out = {}
    # degenerate: either side constant -> rho undefined
    out["loo_all_tied"] = bool(np.ptp(b) < 1e-12)
    out["phi_all_tied"] = bool(np.ptp(a) < 1e-12)
    if out["loo_all_tied"] or out["phi_all_tied"]:
        out["spearman"] = None
        out["kendall"] = None
    else:
        out["spearman"] = float(spearmanr(a, b).statistic)
        out["kendall"] = float(kendalltau(a, b).statistic)
    # top-1: expected hit rate under uniform tie-breaking in loo
    truth = int(np.argmax(a))
    top = np.flatnonzero(b >= b.max() - 1e-12)
    out["top1_hit"] = float((truth in top) / len(top))
    out["n"] = n
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else None


# ------------------------------------------------- (a1) ranking on OUR sweep

def ranking_on_shipped_sweep(rows):
    """Group the shipped 8250 rows by (omega, seed, value_fn) and rank-score."""
    g = {}
    for r in rows:
        g.setdefault((r["omega"], r["seed"], r["value_fn"]), []).append(r)
    per = []
    for (om, seed, vf), rs in g.items():
        rs.sort(key=lambda r: r["gate"])
        per.append(dict(omega=om, seed=seed, value_fn=vf,
                        **rank_agree([r["phi"] for r in rs], [r["loo"] for r in rs])))
    agg = {}
    for p in per:
        k = (p["omega"], p["value_fn"])
        agg.setdefault(k, []).append(p)
    return [
        {"omega": om, "value_fn": vf, "n_runs": len(ps),
         "mean_spearman_abs": _mean([p["spearman"] for p in ps]),
         "n_spearman_defined": sum(p["spearman"] is not None for p in ps),
         "mean_kendall_abs": _mean([p["kendall"] for p in ps]),
         "mean_top1_hit": _mean([p["top1_hit"] for p in ps]),
         "frac_runs_loo_all_tied": float(np.mean([p["loo_all_tied"] for p in ps]))}
        for (om, vf), ps in sorted(agg.items())
    ]


# ------------------- (a2) is there any true ranking to recover?  split-half phi

def split_half_reliability(n=5, Q=2000, omega=0.5, seeds=range(30), vf="H", **kw):
    """Recompute exact phi on two disjoint halves of the query stream.

    If the gates are exchangeable there is no stable bottleneck: the two halves
    disagree about the ordering, and any 'LOO recovers the ranking' result is
    recovering sampling noise, not a property of the stack.
    """
    rhos, spreads = [], []
    for s in seeds:
        rng = np.random.default_rng(1000 + s)
        B, unans = sc.draw_world(n, Q, omega, rng, **kw)
        h = Q // 2
        ph = []
        for sl in (slice(0, h), slice(h, Q)):
            V = sc.values(B[sl], unans[sl], n)
            phi, _ = sc.shapley_loo(V, n, vf)
            ph.append(np.abs([phi[i] for i in range(n)]))
        if np.ptp(ph[0]) > 1e-12 and np.ptp(ph[1]) > 1e-12:
            rhos.append(float(spearmanr(ph[0], ph[1]).statistic))
        full = sc.values(B, unans, n)
        phi, _ = sc.shapley_loo(full, n, vf)
        a = np.abs([phi[i] for i in range(n)])
        spreads.append(float((a.max() - a.min()) / a.mean()))
    return {"value_fn": vf, "omega": omega, "n_seeds": len(list(seeds)),
            "mean_split_half_spearman_phi": _mean(rhos),
            "mean_within_run_phi_spread_over_mean": float(np.mean(spreads))}


# --------------- (a3) heterogeneous-redundancy simulator: where ranking breaks

def draw_hetero(n, Q, shadow, het, rng, mass=None):
    """Blocker matrix with per-gate mass AND per-gate shadow rate.

    Gate i blocks mass[i]*Q queries.  A fraction f_i of those are SHARED (some
    other gate also blocks them); the rest are sole-authored.
        f_i = clip(shadow * (1 + het * z_i), 0, 1),  z_i spread evenly in [-1,1]
    het=0 reproduces the shipped sweep's assumption (redundancy identical
    across gates); het=1 makes one gate almost fully shadowed and another
    almost fully unique at the same mean shadow rate.
    """
    mass = np.full(n, 0.30) if mass is None else np.asarray(mass, float)
    z = np.linspace(-1, 1, n)
    f = np.clip(shadow * (1 + het * z), 0.0, 1.0)
    B = np.zeros((Q, n), bool)
    cur = 0
    # sole blocks: private, non-overlapping query slices
    for i in range(n):
        k = int(round(mass[i] * (1 - f[i]) * Q))
        B[cur:cur + k, i] = True
        cur += k
    # shared blocks: each gate's shared quota lands in a common pool, and every
    # shared query is forced to have >=2 blockers by pairing consecutive picks
    pool = np.arange(cur, Q)
    assert len(pool) > 0, "shared pool empty; lower mass"
    for i in range(n):
        k = int(round(mass[i] * f[i] * Q))
        if k:
            B[rng.choice(pool, size=min(k, len(pool)), replace=False), i] = True
    depth = B.sum(1)
    lone = np.flatnonzero((depth == 1) & (np.arange(Q) >= cur))
    for q in lone:                       # promote pool singletons to depth 2
        j = rng.choice(np.flatnonzero(~B[q]))
        B[q, j] = True
    unans = np.zeros(Q, bool)            # value fn F over all queries: pure mass game
    return B, unans


def hetero_sweep(n=5, Q=4000, shadows=(0.0, 0.25, 0.5, 0.75, 0.9), hets=(0.0, 0.25, 0.5, 0.75, 1.0),
                 seeds=range(20)):
    """Rank recovery as a function of (mean redundancy, redundancy heterogeneity)."""
    out = []
    rng_mass = np.random.default_rng(0)
    masses = 0.04 + 0.12 * rng_mass.random((max(seeds) + 1, n))   # gates differ in mass; sum<0.8
    for sh in shadows:
        for het in hets:
            per = []
            for s in seeds:
                rng = np.random.default_rng(500 + s)
                B, unans = draw_hetero(n, Q, sh, het, rng, mass=masses[s])
                V = sc.values(B, unans, n)
                phi, loo = sc.shapley_loo(V, n, "F")
                per.append(rank_agree([phi[i] for i in range(n)], [loo[i] for i in range(n)]))
            out.append({"shadow": sh, "het": het, "n_seeds": len(per),
                        "mean_spearman_abs": _mean([p["spearman"] for p in per]),
                        "n_spearman_defined": sum(p["spearman"] is not None for p in per),
                        "mean_kendall_abs": _mean([p["kendall"] for p in per]),
                        "mean_top1_hit": _mean([p["top1_hit"] for p in per]),
                        "frac_runs_loo_all_tied": float(np.mean([p["loo_all_tied"] for p in per]))})
    return out


def inversion_witness():
    """Smallest hand-built OR-stack where LOO ranks the gates backwards."""
    n, Q = 3, 1000
    B = np.zeros((Q, n), bool)
    B[:600, 0] = True; B[:600, 1] = True     # A and B: big, always co-firing
    B[600:700, 2] = True                     # C: small, always alone
    unans = np.zeros(Q, bool)
    V = sc.values(B, unans, n)
    phi, loo = sc.shapley_loo(V, n, "F")
    return {"phi": [phi[i] for i in range(n)], "loo": [loo[i] for i in range(n)],
            "phi_rank_desc": list(map(int, np.argsort(-np.abs([phi[i] for i in range(n)])))),
            "loo_rank_desc": list(map(int, np.argsort(-np.abs([loo[i] for i in range(n)])))),
            "note": "gates 0,1 carry 0.6 mass each but zero sole mass; gate 2 carries 0.1 sole"}


# ------------------------------------------------------ (a4) the real systems

def real_systems(triples):
    out = []
    g = {}
    for o in triples["observations"]:
        g.setdefault((o["system"], o["value_fn"]), []).append(o)
    for (sysname, vf), os_ in sorted(g.items()):
        os_.sort(key=lambda o: o["player"])
        phi = [o["shapley"] for o in os_]
        loo = [o["loo"] for o in os_]
        r = rank_agree(phi, loo)
        r_signed = rank_agree(phi, loo, use_abs=False)
        out.append({"system": sysname, "value_fn": vf, "n_gates": len(os_),
                    "players": [o["player"] for o in os_],
                    "phi": phi, "loo": loo,
                    "spearman_abs": r["spearman"], "kendall_abs": r["kendall"],
                    "top1_hit": r["top1_hit"],
                    "spearman_signed": r_signed["spearman"],
                    "n_loo_exactly_zero": int(sum(abs(x) < 1e-12 for x in loo))})
    return out


# ------------------------------------------- (b) can an OR sweep model THEIR game?

def capability_game(n, Q, gamma, kappa, rng):
    """Complementary CAPABILITY agents with continuous quality degradation.

    Task q needs a skill set R(q), |R| = 1 + Bin(n-1, kappa).  Quality of a
    coalition S on q is (|R(q) & S| / |R(q)|) ** gamma:
        gamma -> 0   any single required skill suffices     (OR-like)
        gamma  = 1   linear / additive, LOO is exact
        gamma -> inf all skills needed, quality collapses   (AND-like)
    v(S) = mean quality.  This is exactly the family our OR sweep cannot reach.
    """
    R = []
    for _ in range(Q):
        k = 1 + rng.binomial(n - 1, kappa)
        R.append(set(rng.choice(n, size=k, replace=False).tolist()))
    V = {}
    for r in range(n + 1):
        for c in itertools.combinations(range(n), r):
            S = frozenset(c)
            V[S] = {"q": float(np.mean([(len(Rq & S) / len(Rq)) ** gamma for Rq in R]))}
    phi, loo = sc.shapley_loo(V, n, "q")
    return phi, loo


def capability_sweep(n=5, Q=400, gammas=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
                     kappas=(0.0, 0.5, 1.0), seeds=range(10)):
    out = []
    for kap in kappas:
        for gam in gammas:
            ratios, rhos, tops = [], [], []
            for s in seeds:
                rng = np.random.default_rng(900 + s)
                phi, loo = capability_game(n, Q, gam, kap, rng)
                p = np.array([phi[i] for i in range(n)])
                l = np.array([loo[i] for i in range(n)])
                ratios += [l[i] / p[i] for i in range(n) if abs(p[i]) > 1e-12]
                r = rank_agree(p, l)
                if r["spearman"] is not None:
                    rhos.append(r["spearman"])
                tops.append(r["top1_hit"])
            out.append({"kappa": kap, "gamma": gam,
                        "mean_loo_over_phi": float(np.mean(ratios)),
                        "min_loo_over_phi": float(np.min(ratios)),
                        "max_loo_over_phi": float(np.max(ratios)),
                        "mean_spearman_abs": _mean(rhos),
                        "mean_top1_hit": _mean(tops)})
    return out


def and_game_closed_form(n=5, Q=4000, kappa=0.5, seeds=range(10)):
    """Pure AND (unanimity) composition: the exact dual of our OR family."""
    res = []
    for s in seeds:
        rng = np.random.default_rng(300 + s)
        phi, loo = capability_game(n, Q, 1e9, kappa, rng)   # gamma huge == indicator
        p = np.array([phi[i] for i in range(n)]); l = np.array([loo[i] for i in range(n)])
        res += [l[i] / p[i] for i in range(n) if abs(p[i]) > 1e-12]
    return {"kappa": kappa, "n_gates": n, "mean_loo_over_phi": float(np.mean(res)),
            "min": float(np.min(res)), "max": float(np.max(res)),
            "or_family_range": [0.0, 1.0],
            "note": "AND composition puts LOO/phi ABOVE 1; the shipped sweep only spans [0,1]"}



def omega0_is_additive(n=5, Q=2000, seeds=range(10)):
    """At omega=0 every |D(q)|=1, so v is INESSENTIAL (purely additive), not
    'complementary'.  Max superadditivity gap over all disjoint S,T."""
    worst = 0.0
    for s in seeds:
        rng = np.random.default_rng(77 + s)
        B, unans = sc.draw_world(n, Q, 0.0, rng)
        V = sc.values(B, unans, n)
        e = V[frozenset()]["F"]
        for r1 in range(n + 1):
            for c1 in itertools.combinations(range(n), r1):
                rest = [j for j in range(n) if j not in c1]
                for r2 in range(len(rest) + 1):
                    for c2 in itertools.combinations(rest, r2):
                        S, T = frozenset(c1), frozenset(c2)
                        worst = max(worst, abs(V[S | T]["F"] - V[S]["F"] - V[T]["F"] + e))
    return {"n_gates": n, "max_interaction_|v(S+T)-v(S)-v(T)+v(0)|": worst,
            "verdict": "omega=0 is an ADDITIVE (inessential) game, i.e. NO interaction "
                       "at all; it is not a model of complementary capability agents"}


def real_zero_loo_mass(triples):
    """How much true Shapley mass does LOO silently rank as exactly zero?"""
    g = {}
    for o in triples["observations"]:
        g.setdefault((o["system"], o["value_fn"]), []).append(o)
    out = []
    for (sysname, vf), os_ in sorted(g.items()):
        tot = sum(abs(o["shapley"]) for o in os_)
        z = [o for o in os_ if abs(o["loo"]) < 1e-12]
        out.append({"system": sysname, "value_fn": vf, "n_gates": len(os_),
                    "n_loo_zero": len(z),
                    "share_of_|phi|_mass_ranked_zero_by_loo": (
                        sum(abs(o["shapley"]) for o in z) / tot) if tot > 0 else None,
                    "players_ranked_zero": [o["player"] for o in z]})
    return out


# --------------------------------------------------------------------- driver

def main(out_path):
    rows = json.loads((HERE / "synthetic_rows_v1.json").read_text())
    triples = json.loads((HERE / "triples_v1.json").read_text())
    res = {
        "shipped_sweep_ranking": ranking_on_shipped_sweep(rows),
        "split_half_reliability": [split_half_reliability(omega=om, vf=vf)
                                   for om in (0.0, 0.3, 0.6, 0.9) for vf in ("H", "F")],
        "hetero_sweep": hetero_sweep(),
        "inversion_witness": inversion_witness(),
        "real_systems": real_systems(triples),
        "capability_sweep": capability_sweep(),
        "and_game": and_game_closed_form(),
        "omega0_is_additive": omega0_is_additive(),
        "real_zero_loo_mass": real_zero_loo_mass(triples),
    }
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"-> {out_path}")
    return res


def selftest():
    # rank_agree sanity
    r = rank_agree([1, 2, 3], [1, 2, 3]);  assert abs(r["spearman"] - 1) < 1e-12
    r = rank_agree([1, 2, 3], [3, 2, 1]);  assert abs(r["spearman"] + 1) < 1e-12
    r = rank_agree([1, 2, 3], [5, 5, 5]);  assert r["spearman"] is None and abs(r["top1_hit"] - 1/3) < 1e-9
    # inversion witness really inverts
    w = inversion_witness()
    assert w["phi_rank_desc"][0] in (0, 1) and w["loo_rank_desc"][0] == 2, w
    # capability game with gamma=1 is additive => LOO == Shapley
    rng = np.random.default_rng(1)
    phi, loo = capability_game(4, 200, 1.0, 0.5, rng)
    assert max(abs(phi[i] - loo[i]) for i in range(4)) < 1e-12
    # hetero draw at het=0 gives equal shadow rates
    B, _ = draw_hetero(5, 2000, 0.5, 0.0, np.random.default_rng(2))
    d = B.sum(1); fr = [(B[:, i] & (d >= 2)).sum() / max(B[:, i].sum(), 1) for i in range(5)]
    assert max(fr) - min(fr) < 0.08, fr
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "attack_reconciliation_v1.json")
    a = ap.parse_args()
    selftest() if a.selftest else main(a.out)
