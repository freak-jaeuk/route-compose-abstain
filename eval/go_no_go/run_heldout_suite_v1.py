"""Held-out suite runner — heldout_v1.jsonl(150문항) × 33조건.

기존 eval/run_eval.py·shapley.py 는 gold.jsonl(60)과 eval/runs 를 하드코딩하므로
이 어댑터가 같은 런타임(run_query)을 held-out 세트로 돌린다. 기존 스크립트는 건드리지 않는다.

조건 = no_abstain(전 트리거 OFF) + 5-게이트 연합 2^5 = 32 (전체 연합 = proposed).
플레이어 5개는 shapley.py --game 5 와 동일: E·P·S·G·R.
나머지 3개 트리거(SQL_EXECUTION_FAILURE·SOURCE_CONFLICT·BUDGET_EXCEEDED)는 항상 ON —
60문항에서 한 번도 발화하지 않았고, no_abstain 조건이 이 가정의 held-out 검증대가 된다.

LLM 없음(use_llm=False, generate=False) — 라우팅은 규칙, 검색은 실제 BM25/BGE/reranker(CPU).

용례:  PYTHONPATH=src python eval/go_no_go/run_heldout_suite_v1.py            # 전 조건 순차
       ... --only proposed --limit 10                                         # 스모크
       ... --list                                                             # 조건 나열
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rca.orchestrator import ALL_TRIGGERS, Agents, run_query  # noqa: E402
from rca.trace import Tracer  # noqa: E402

HELDOUT = ROOT / "eval/qa/heldout_v1.jsonl"
RUNS = ROOT / "eval/go_no_go/runs_v1"

PLAYERS = ["INSUFFICIENT_EVIDENCE", "PRIVACY_RESTRICTED",
           "OUT_OF_SCHEMA", "GRAPH_PATH_NOT_FOUND", "LOW_ROUTER_CONFIDENCE"]
SHORT = {"INSUFFICIENT_EVIDENCE": "E", "PRIVACY_RESTRICTED": "P",
         "OUT_OF_SCHEMA": "S", "GRAPH_PATH_NOT_FOUND": "G",
         "LOW_ROUTER_CONFIDENCE": "R"}
ALWAYS_ON = frozenset(ALL_TRIGGERS) - frozenset(PLAYERS)


def cond_name(subset: frozenset) -> str:
    if subset == frozenset(PLAYERS):
        return "proposed"
    return "g5_" + ("".join(SHORT[p] for p in PLAYERS if p in subset) or "none")


def conditions() -> list[tuple[str, frozenset]]:
    out = [("no_abstain", frozenset())]          # 진짜 전부 OFF (README의 OFF 조건)
    for k in range(len(PLAYERS) + 1):
        for c in itertools.combinations(PLAYERS, k):
            s = frozenset(c)
            out.append((cond_name(s), ALWAYS_ON | s))
    return out


def done_qids(path: Path) -> set:
    if not path.exists():
        return set()
    return {json.loads(l)["qid"] for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and '"_run"' in l}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="쉼표로 구분한 조건 이름들만")
    ap.add_argument("--limit", type=int, default=None, help="앞 N문항만 (스모크)")
    ap.add_argument("--stride", type=int, default=None,
                    help="k문항마다 1개 (스모크를 계열 전체에 걸치게)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    gold = [json.loads(l) for l in HELDOUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.stride:
        gold = gold[::args.stride]
    if args.limit:
        gold = gold[:args.limit]
    want = set(args.only.split(",")) if args.only else None
    conds = [(n, s) for n, s in conditions() if want is None or n in want]
    if args.list:
        for n, s in conds:
            print(f"{n:12s} on={sorted(SHORT.get(p, p[:4]) for p in s & frozenset(PLAYERS)) or '없음'}")
        return
    if not conds:
        sys.exit(f"조건 없음: {args.only}")
    print(f"held-out {len(gold)}문항 × 조건 {len(conds)}", flush=True)

    agents = Agents()   # 모델·DB 1회 로드 (CPU)
    for name, abstain_on in conds:
        out = RUNS / f"{name}.jsonl"
        done = done_qids(out)
        todo = [g for g in gold if g["qid"] not in done]
        if not todo:
            print(f"  {name:12s} 완료됨 건너뜀", flush=True)
            continue
        tr = Tracer(out, run_id="heldout_v1", system=name, backbone=None,
                    temperature=0.0, seed=0)
        t0 = time.perf_counter()
        for g in todo:
            with tr.query(g["qid"]) as summ:
                st = run_query(g["question"], g["qid"], tr, agents,
                               system=name, abstain_on=abstain_on,
                               use_llm=False, generate=False)
                summ.update(verdict=st.verdict, answer_confidence=st.answer_confidence,
                            abstain_reason=st.abstain_reason, route_pred=st.route_pred,
                            route_conf=st.route_conf, cited=st.cited)
        print(f"  {name:12s} {len(todo)}문항 {time.perf_counter()-t0:.0f}s "
              f"→ {out.relative_to(ROOT)}", flush=True)

    print("\n분석: python eval/go_no_go/analyze_heldout_v1.py")


if __name__ == "__main__":
    main()
