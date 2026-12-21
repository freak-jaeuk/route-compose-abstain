"""Held-out 재현 분석 — runs_v1 trace에서 3가지 발견을 재계산한다.

(a) 거절 ON vs OFF: risk 방향(ON<OFF 재현?) + AURC/AUROC 방향(ON이 나빠지는가 재현?)
(b) LOO vs 정확 Shapley(5인 게임, 2^5=32 조건): 게이트별 φ vs LOO Δ, 부호 일치,
    게이트 OFF 시 하류 게이트의 재포획률(cascade recapture)
(c) evidence-gate 단독(g5_E) vs 전체 정책(proposed): 답변 수·risk·오답 집합 겹침

용례:  python eval/go_no_go/analyze_heldout_v1.py                                  # 커밋된 기준선 runs_v1 (33조건)
       python eval/go_no_go/analyze_heldout_v1.py --runs eval/out/<이름>            # run_heldout_suite_v1.py --out 으로 돌린 폴더
       python eval/go_no_go/analyze_heldout_v1.py --runs eval/out/<이름> --partial  # 일부 조건·문항만 돈 폴더(스모크 확인용)
       --runs 의 상대 경로는 저장소 루트 기준.
출력:  표(stdout) + eval/go_no_go/analysis_v1.json (--runs 가 기준선 runs_v1 이 아니면 그 폴더의 analysis_v1.json —
       그래서 그 폴더는 러너의 --out 과 같은 규칙을 따른다, rca.trace.analysis_paths)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rca.trace import analysis_paths, read_traces  # noqa: E402

HELDOUT = ROOT / "eval/qa/heldout_v1.jsonl"

PLAYERS = ["INSUFFICIENT_EVIDENCE", "PRIVACY_RESTRICTED",
           "OUT_OF_SCHEMA", "GRAPH_PATH_NOT_FOUND", "LOW_ROUTER_CONFIDENCE"]
SHORT = {"INSUFFICIENT_EVIDENCE": "E", "PRIVACY_RESTRICTED": "P",
         "OUT_OF_SCHEMA": "S", "GRAPH_PATH_NOT_FOUND": "G",
         "LOW_ROUTER_CONFIDENCE": "R"}


def cond_name(subset: frozenset) -> str:
    if subset == frozenset(PLAYERS):
        return "proposed"
    return "g5_" + ("".join(SHORT[p] for p in PLAYERS if p in subset) or "none")


def aurc(scored):
    """analyze_eval.py 와 동일한 정의 (동점 블록 처리). 낮을수록 좋다."""
    ranked = sorted(scored, key=lambda x: -x[0])
    risks, wrong, i = [], 0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            wrong += not ranked[j][1]
            j += 1
        risks += [wrong / j] * (j - i)
        i = j
    return sum(risks) / len(risks) if risks else 0.0


def auroc(pairs):
    """(score, positive). 동점 0.5. positive = answerable. 한 부류만 있으면 정의되지 않으므로 None(JSON 의 null)."""
    pos = [s for s, y in pairs if y]
    neg = [s for s, y in pairs if not y]
    if not pos or not neg:
        return None
    tot = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return tot / (len(pos) * len(neg))


def risk_of(runs, gold):
    answered = [r for r in runs if r.get("verdict") == "ANSWER"]
    if not answered:
        return 0.0
    return sum(not gold[r["qid"]]["answerable"] for r in answered) / len(answered)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true",
                    help="완주 검사를 끄고 있는 조건만 분석 (스모크 전용 — 논문 수치 금지)")
    ap.add_argument("--runs", default=None, metavar="DIR",
                    help="trace 폴더(상대 경로는 저장소 루트 기준, 없으면 커밋된 기준선 eval/go_no_go/runs_v1). "
                         "기준선이 아니면 결과 JSON 을 그 폴더에 쓴다")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):   # 경로의 UTF-8 이 아닌 바이트를 찍다가 멈추지 않게(노트북·StringIO 출력에는 없다)
        sys.stdout.reconfigure(errors="backslashreplace")
    runs, out = analysis_paths(args.runs, "eval/go_no_go/runs_v1", "eval/go_no_go/analysis_v1.json", root=ROOT)
    baseline = runs == ROOT / "eval/go_no_go/runs_v1"   # analysis_paths 는 기준선이면 이 경로를 그대로 돌려준다

    gold = {json.loads(l)["qid"]: json.loads(l)
            for l in HELDOUT.read_text(encoding="utf-8").splitlines() if l.strip()}
    rows, corrupt = read_traces(runs)
    if corrupt:
        print(f"⚠ 깨진 줄 {len(corrupt)}")
    by = defaultdict(list)
    for r in rows:
        if r.get("tool") == "_run":
            by[r["system"]].append(r)
    other = sorted({r.get("qid") for r in rows} - set(gold) - {None}, key=str)   # 러너의 out_dir 처럼 폴더의 모든 줄
    if other:   # --partial 이어도: 다른 문항 세트의 줄로는 아무것도 계산하지 않는다
        sys.exit(f"{runs}: held-out 문항이 아닌 qid {len(other)}개가 있다(예: {', '.join(map(str, other[:3]))}) — " + (
            "커밋된 기준선이 온전하지 않다(git status 로 확인하라)" if baseline else
            "다른 문항 세트의 trace 다. 60문항 gold 는 eval/analyze_eval.py, 확인셋은 eval/analyze_confirmation.py 로 분석한다"))
    if not by:
        sys.exit(f"trace 없음: {runs} — " + ("커밋된 기준선이 온전하지 않다(git status 로 확인하라)" if baseline else
                                            "먼저 eval/go_no_go/run_heldout_suite_v1.py --out <폴더>"))

    # 부분 실행으로 지표가 계산되는 사고 방지 (analyze_eval.py 와 같은 원칙)
    n_gold = len(gold)
    if not args.partial:
        for sysname, rs in sorted(by.items()):
            if len(rs) != n_gold:
                sys.exit(f"INCOMPLETE: {sysname} {len(rs)}/{n_gold} in {runs} — " + (
                    "커밋된 기준선이 온전하지 않다(git status 로 확인하라). 새 실행은 --out 으로 다른 폴더에 쓴다" if baseline else
                    "같은 qid 의 `_run` 줄이 겹친다 — 한 파일에 두 실행이 붙었거나(지원하지 않는다) 같은 조건의 trace 가 "
                    "이 폴더의 다른 파일에도 있다" if len(rs) > n_gold else
                    "직접 돌린 --out 폴더면 verdict 있는 `_run` 줄이 없는 qid 의 줄과 잘린 줄을 먼저 손으로 지우고(중단·예외로 "
                    "끝난 문항은 이어 돌 때 건너뛰거나 겹친다, docs/IMPLEMENTATION.md §7) run_heldout_suite_v1.py 를 같은 "
                    "--out 으로 다시 돌려 채우거나 --partial 로 본다. "
                    "커밋된 폴더의 사본이면 채우지 말고(옛 기준선에 지금 코드의 줄이 섞인다) 새 --out 폴더로 처음부터 돈다"))
    else:
        # 스모크: 조건 간 동일 qid 부분집합만 비교 (없으면 비교가 무의미)
        common = set.intersection(*({r["qid"] for r in rs} for rs in by.values()))
        if not common:
            sys.exit(f"--partial: {runs} 의 조건들({', '.join(sorted(by))})에 함께 있는 문항이 없어 비교할 수 없다")
        by = {s: [r for r in rs if r["qid"] in common] for s, rs in by.items()}
        print(f"--partial: 공통 {len(common)}문항으로만 비교\n")

    result = {"n_items": n_gold if not args.partial else len(next(iter(by.values())))}

    # ── (a) ON vs OFF ─────────────────────────────────────────────
    print("## (a) 거절 ON vs OFF (held-out)")
    ab = {}
    for name in ("proposed", "no_abstain"):
        if name not in by:
            print(f"  {name} 없음 — 건너뜀")
            continue
        rs = by[name]
        answered = [r for r in rs if r["verdict"] == "ANSWER"]
        ans = lambda r: bool(gold[r["qid"]]["answerable"])
        ab[name] = {
            "n": len(rs), "answered": len(answered),
            "coverage": len(answered) / len(rs),
            "risk": risk_of(rs, gold),
            "aurc": aurc([(r.get("answer_confidence") or 0.0, ans(r)) for r in rs]),
            "auroc": auroc([(r.get("answer_confidence") or 0.0, ans(r)) for r in rs]),
        }
        m = ab[name]
        print(f"  {name:11s} cov {m['coverage']:.3f}  risk {m['risk']:.3f}  "
              f"AURC {m['aurc']:.3f}  AUROC {'정의 안 됨' if m['auroc'] is None else format(m['auroc'], '.3f')}  "
              f"({m['answered']}/{m['n']} 답변)")
    if len(ab) == 2:
        p, o = ab["proposed"], ab["no_abstain"]
        rep_risk = p["risk"] < o["risk"]
        rep_auroc = None if None in (p["auroc"], o["auroc"]) else p["auroc"] < o["auroc"]   # None: 정의되지 않음
        rep_aurc = p["aurc"] > o["aurc"]
        print(f"  방향 재현: risk ON<OFF {rep_risk} | AUROC ON<OFF {'정의 안 됨' if rep_auroc is None else rep_auroc} | "
              f"AURC ON>OFF {rep_aurc}")
        print("  (원본 60문항: risk 0.267→0.114, AUROC 0.878→0.759, AURC 0.114→0.146)")
        ab["replicated"] = {"risk_on_lt_off": rep_risk,
                           "auroc_on_lt_off": rep_auroc, "aurc_on_gt_off": rep_aurc}
    result["a_on_vs_off"] = ab

    # ── (b) LOO vs 정확 Shapley ───────────────────────────────────
    print("\n## (b) LOO vs 정확 Shapley (5인 게임)")
    subsets = [frozenset(c) for k in range(6) for c in itertools.combinations(PLAYERS, k)]
    have_all = all(cond_name(s) in by for s in subsets)
    if have_all:
        v = {s: risk_of(by[cond_name(s)], gold) for s in subsets}
        n = len(PLAYERS)
        phi, loo = {}, {}
        for p_ in PLAYERS:
            others = [q for q in PLAYERS if q != p_]
            total = 0.0
            for k in range(len(others) + 1):
                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                for c in itertools.combinations(others, k):
                    S = frozenset(c)
                    total += w * (v[S | {p_}] - v[S])
            phi[p_] = total
            loo[p_] = v[frozenset(PLAYERS)] - v[frozenset(PLAYERS) - {p_}]
        lhs, rhs = sum(phi.values()), v[frozenset(PLAYERS)] - v[frozenset()]
        assert abs(lhs - rhs) < 1e-9, f"효율성 위반 {lhs} != {rhs}"

        # 재포획률: proposed에서 사유 i로 거절된 질의가, i를 끈 LOO 조건에서
        # 여전히(다른 사유로) 거절되는 비율. LOO Δ≈0 의 기전이 캐스케이드임을 보인다.
        prop = {r["qid"]: r for r in by["proposed"]}
        recap = {}
        for p_ in PLAYERS:
            mine = [q for q, r in prop.items() if r.get("abstain_reason") == p_]
            loo_runs = {r["qid"]: r for r in by[cond_name(frozenset(PLAYERS) - {p_})]}
            still = [q for q in mine if q in loo_runs and loo_runs[q]["verdict"] == "ABSTAIN"]
            reasons = defaultdict(int)
            for q in still:
                reasons[loo_runs[q].get("abstain_reason")] += 1
            recap[p_] = {"abstained_in_proposed": len(mine), "recaptured": len(still),
                         "rate": len(still) / len(mine) if mine else None,
                         "recaptured_by": dict(reasons)}

        print(f"  v(∅)={v[frozenset()]:.4f}  v(N)={v[frozenset(PLAYERS)]:.4f}  "
              f"Σφ={lhs:+.4f} (효율성 통과)")
        print("  | 게이트 | φ | LOO Δ | 부호 일치 | 재포획률 |")
        signs = {}
        sgn = lambda x: 0 if abs(x) < 1e-12 else (1 if x > 0 else -1)
        for p_ in PLAYERS:
            match = sgn(phi[p_]) == sgn(loo[p_])
            signs[p_] = match
            rc = recap[p_]
            rc_s = f"{rc['recaptured']}/{rc['abstained_in_proposed']}" if rc["abstained_in_proposed"] else "0/0"
            print(f"  | {SHORT[p_]} {p_} | {phi[p_]:+.4f} | {loo[p_]:+.4f} | "
                  f"{'같음' if match else '다름'} | {rc_s} |")
        result["b_loo_vs_shapley"] = {
            "v": {cond_name(s): v[s] for s in subsets},
            "shapley": phi, "loo": loo,
            "sign_match": signs,
            "efficiency": {"sum_phi": lhs, "vN_minus_vempty": rhs},
            "recapture": recap,
        }
    else:
        missing = [cond_name(s) for s in subsets if cond_name(s) not in by]
        print(f"  32조건 미완 — 없음: {missing[:6]}{'...' if len(missing) > 6 else ''}")
        result["b_loo_vs_shapley"] = {"incomplete": True, "missing": missing}

    # ── (c) evidence-gate 단독 vs 전체 정책 ───────────────────────
    print("\n## (c) evidence-gate 단독(g5_E) vs 전체 정책(proposed)")
    if "g5_E" in by and "proposed" in by:
        def errs(name):
            return {r["qid"] for r in by[name]
                    if r["verdict"] == "ANSWER" and not gold[r["qid"]]["answerable"]}
        e_only, full = by["g5_E"], by["proposed"]
        ans_e = sum(r["verdict"] == "ANSWER" for r in e_only)
        ans_f = sum(r["verdict"] == "ANSWER" for r in full)
        E, F = errs("g5_E"), errs("proposed")
        both = E & F
        print(f"  답변 수: E단독 {ans_e}  전체정책 {ans_f}")
        print(f"  risk:    E단독 {risk_of(e_only, gold):.3f}  전체정책 {risk_of(full, gold):.3f}")
        print(f"  오답 집합: E단독 {len(E)}개, 전체 {len(F)}개, 교집합 {len(both)}개 "
              f"(전체정책 오답 중 E단독도 내는 비율 "
              f"{len(both)/len(F):.2f})" if F else
              f"  오답 집합: E단독 {len(E)}개, 전체 0개")
        result["c_evidence_alone_vs_full"] = {
            "answered_e_only": ans_e, "answered_full": ans_f,
            "risk_e_only": risk_of(e_only, gold), "risk_full": risk_of(full, gold),
            "errors_e_only": sorted(E), "errors_full": sorted(F),
            "error_overlap": sorted(both),
            "overlap_frac_of_full": len(both) / len(F) if F else None,
        }
    else:
        print("  g5_E 또는 proposed 없음 — 건너뜀")
        result["c_evidence_alone_vs_full"] = {"incomplete": True}

    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
