"""Held-out suite runner — heldout_v1.jsonl(150문항) × 33조건.

기존 eval/run_eval.py·shapley.py 는 gold.jsonl(60)을 하드코딩하므로
이 어댑터가 같은 런타임(run_query)을 held-out 세트로 돌린다. 기존 스크립트는 건드리지 않는다.

조건 = no_abstain(전 트리거 OFF) + 5-게이트 연합 2^5 = 32 (전체 연합 = proposed).
플레이어 5개는 shapley.py --game 5 와 동일: E·P·S·G·R.
나머지 3개 트리거(SQL_EXECUTION_FAILURE·SOURCE_CONFLICT·BUDGET_EXCEEDED)는 항상 ON —
60문항에서 한 번도 발화하지 않았고, no_abstain 조건이 이 가정의 held-out 검증대가 된다.

LLM 없음(use_llm=False, generate=False) — 라우팅은 규칙, 검색은 실제 BM25/BGE/reranker(CPU).

trace 는 --out 폴더에 쓴다. 커밋된 기준선 eval/go_no_go/runs_v1 과 그 안의 폴더는 읽기 전용이라
거부한다(rca.trace.out_dir; 다른 마운트로 닿은 경로처럼 알아보지 못하는 경우는 docs/IMPLEMENTATION.md §2). 같은 폴더에서는 문항 단위로 이어서 돈다(eval/run_eval.py 와 같은 규칙).
다른 문항 세트의 trace 가 이미 든 폴더는 거부한다(rca.trace.out_dir).

용례:  PYTHONPATH=src python eval/go_no_go/run_heldout_suite_v1.py --out eval/out/<이름>   # 전 조건 순차
       ... --out eval/out/<이름> --only proposed --limit 10                               # 스모크
       ... --list                                                                          # 조건 나열
       python eval/go_no_go/analyze_heldout_v1.py --runs eval/out/<이름>
heldout_v2(eval/qa/heldout_v2.jsonl, 동결 세트):
       RCA_DATA_DIR=data_v2 PYTHONHASHSEED=0 PYTHONPATH=src python eval/go_no_go/run_heldout_suite_v1.py \
           --qa eval/qa/heldout_v2.jsonl --only proposed --out eval/out/<이름>   # 수정 후 실행: 다시 지은 저장소, 조건마다 새 폴더
       python eval/go_no_go/analyze_heldout_v2.py --before <폴더> --after <폴더> ...   # 수정 전·후 명령은 그 파일의 docstring
heldout_v2·heldout_v3 은 이어 돌지 않는다(두 manifest 의 run_settings: 조건마다 새 폴더에서 한 번만): 끝난 문항이 든 폴더는 거부한다.
heldout_v3(조건 6개: proposed, g5_E, no_abstain, g5_EPGR, g5_PSGR, g5_ESGR)은 전·후 모두 그 manifest 의 run_settings 대로 돌리고
analyze_heldout_v3.py 로 견준다. RCA_DATA_DIR 은 절대 경로로 주고(예: "$PWD/data_v2". 상대 경로면 기록만 보고 어느 저장소인지 알 수 없어
거부한다), 러너는 run_settings.thp 의 한 줄로 띄운다(커널이 huge page 를 만드느라 멈추면 시간 한도에 걸린다).
다른 세트도 이미 끝난 줄의 실행판(--engine)·저장소(RCA_DATA_DIR)가 지금과 다르면 그 폴더에 이어 쓰지 않는다(rca.trace.out_dir).
--qa 로 다른 세트를 돌릴 때는 PYTHONHASHSEED=0 이어야 한다(heldout_v2 manifest 의 run_settings.env): 수정 전 실행이 쓰는
동결 커밋의 파서는 같은 길이의 질병 이름 둘이 든 질문에서 해시 순서로 하나를 골랐다. 지금 파서는 그런 질문을 거절해 해시와
무관하지만 전후를 같은 설정으로 돌린다. 환경 변수가 아니라 sys.flags.hash_randomization 으로 본다: python -I·-E 는
PYTHONHASHSEED 를 무시하고 해시를 섞는다.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rca.orchestrator import _RERANK_MIN, ALL_TRIGGERS, Agents, get_engine  # noqa: E402
from rca.trace import Tracer, done_qids, out_dir, run_tags, shell_arg  # noqa: E402

HELDOUT = ROOT / "eval/qa/heldout_v1.jsonl"
# 동결 세트: 이어 돌지 않는다. 다른 체크아웃에 있는 같은 세트도 알아보도록 파일 이름으로 견준다
FROZEN = {f"heldout_{v}.jsonl": f"analyze_heldout_{v}.py" for v in ("v2", "v3")}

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", metavar="DIR",
                    help="trace 를 쓸 폴더(--list 가 아니면 필수, 상대 경로는 저장소 루트 기준). 이 저장소 안에서는 "
                         "eval/out 아래만 받는다(커밋된 기준선 eval/go_no_go/runs_v1 은 읽기 전용). 예: eval/out/heldout1")
    ap.add_argument("--only", default=None, help="쉼표로 구분한 조건 이름들만")
    ap.add_argument("--limit", type=int, default=None, help="앞 N문항만 (스모크)")
    ap.add_argument("--stride", type=int, default=None,
                    help="k문항마다 1개 (스모크를 계열 전체에 걸치게)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--qa", type=Path, default=HELDOUT, help="문항 파일(기본 eval/qa/heldout_v1.jsonl)")
    ap.add_argument("--engine", choices=["graph", "loop"], default="graph",
                    help="실행판: graph = LangGraph StateGraph(기본), loop = 반복문 기준판(같은 결과)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):   # 경로의 UTF-8 이 아닌 바이트를 찍다가 멈추지 않게(노트북·StringIO 출력에는 없다)
        sys.stdout.reconfigure(errors="backslashreplace")

    qa = (ROOT / args.qa).resolve()
    if qa != HELDOUT.resolve() and sys.flags.hash_randomization and not args.list:   # PYTHONHASHSEED=0 이 먹었을 때만 0
        sys.exit("--qa 로 다른 세트를 돌릴 때는 PYTHONHASHSEED=0 으로 실행한다(-I·-E 없이): heldout_v2 의 전후 실행 설정이다. "
                 "수정 전 파서는 같은 길이의 질병 이름 둘이 든 질문에서 해시 순서로 하나를 골랐다")
    if qa.name == "heldout_v3.jsonl" and not args.list and not os.path.isabs(os.environ.get("RCA_DATA_DIR", "data")):
        sys.exit("heldout_v3 은 RCA_DATA_DIR 을 절대 경로로 주고 돌린다(상대 경로면 기록만 보고 어느 저장소인지 알 수 없다)")
    gold = [json.loads(l) for l in qa.read_text(encoding="utf-8").split("\n") if l.strip()]
    qids = {g["qid"] for g in gold}   # --limit·--stride 와 무관하게 held-out 전체
    if args.stride is not None and args.stride < 1 or args.limit is not None and args.limit < 1:
        ap.error("--stride 와 --limit 는 1 이상")
    if args.stride is not None:
        gold = gold[::args.stride]
    if args.limit is not None:
        gold = gold[:args.limit]
    want = set(args.only.split(",")) if args.only is not None else None
    unknown = sorted(want - {n for n, _ in conditions()}) if want is not None else []
    if unknown:
        sys.exit(f"조건 없음: {', '.join(map(repr, unknown))} (--list 로 조건을 본다)")
    conds = [(n, s) for n, s in conditions() if want is None or n in want]
    if args.list:
        for n, s in conds:
            print(f"{n:12s} on={sorted(SHORT.get(p, p[:4]) for p in s & frozenset(PLAYERS)) or '없음'}")
        return
    if not args.out:
        ap.error("--out 이 필요하다 (예: --out eval/out/heldout1)")
    runs = out_dir(args.out, qids, root=ROOT, tags=run_tags(args.engine),   # 모델을 올리기 전에 거부한다
                   resume=qa.name not in FROZEN)
    print(f"held-out {len(gold)}문항 × 조건 {len(conds)}", flush=True)

    run_query = get_engine(args.engine)   # 모델을 올리기 전에 실행판을 불러 본다
    agents = Agents()   # 모델·DB 1회 로드 (CPU)
    total = 0
    for name, abstain_on in conds:
        out = runs / f"{name}.jsonl"
        done = done_qids(out)
        todo = [g for g in gold if g["qid"] not in done]
        if not todo:
            print(f"  {name:12s} 완료됨 건너뜀", flush=True)
            continue
        tr = Tracer(out, run_id=qa.stem, system=name, backbone=None,
                    temperature=0.0, seed=0)
        t0 = time.perf_counter()
        for g in todo:
            with tr.query(g["qid"]) as summ:
                st = run_query(g["question"], g["qid"], tr, agents,
                               system=name, abstain_on=abstain_on,
                               use_llm=False, generate=False)
                summ.update(verdict=st.verdict, answer_confidence=st.answer_confidence,
                            abstain_reason=st.abstain_reason, route_pred=st.route_pred,
                            route_conf=st.route_conf, cited=st.cited, engine=args.engine, data=os.environ.get("RCA_DATA_DIR", "data"),
                            reranker_floor=_RERANK_MIN)
        total += len(todo)
        print(f"  {name:12s} 새로 {len(todo)}문항, 이미 있어 건너뜀 {len(gold) - len(todo)}문항 "
              f"{time.perf_counter()-t0:.0f}s → {out}", flush=True)

    print(f"\n새로 실행한 문항 {total}")
    if qa == HELDOUT.resolve():
        print(f"분석: python eval/go_no_go/analyze_heldout_v1.py --runs {shell_arg(runs)}")
    else:
        print(f"분석: python eval/go_no_go/{FROZEN.get(qa.name, 'analyze_heldout_v2.py')} --before <수정 전 폴더> --after {shell_arg(runs)} ...")


if __name__ == "__main__":
    main()
