"""평가 실행 — 60문항 × 6조건. trace를 남기고 지표는 eval/analyze_eval.py 로.

"거절이 오답률을 낮추는가"를 같은 라우터·같은 검색으로 비교한다.
- proposed   : abstention ON  (근거 부족·범위 밖·PII → 거절)
- no_abstain : abstention OFF (같은 시스템에서 거절 관문을 모두 끈 조건 — 예외 없이 끝난 문항은 모두 ANSWER)
- loo_*      : 거절 사유 하나만 끈 leave-one-trigger-out 4조건

LLM 호출은 없다(use_llm=False, generate=False): 라우터는 규칙, 답변 생성은 끈다.
trace 는 --out 폴더에 쓴다. 커밋된 기준선 eval/runs 와 그 안의 폴더는 읽기 전용이라 거부한다(rca.trace.out_dir;
다른 마운트로 닿은 경로처럼 알아보지 못하는 경우는 docs/IMPLEMENTATION.md §2).
SQL·문서·그래프 검색은 실제로 돈다. 같은 --out 폴더에서는 문항 단위로 이어서 돈다: 끝난 문항(verdict 가 있는 `_run` 줄)은
건너뛴다. 그 줄의 실행판(--engine)·저장소(RCA_DATA_DIR)가 지금과 다르면 폴더를 거부한다(rca.trace.out_dir).
eval/shapley.py 는 같은 60문항이라 같은 --out 을 함께 쓴다(그 폴더의 proposed·loo_* trace 를 재사용한다). 문항 세트가 다른 러너의 trace 가
든 폴더는 거부한다(rca.trace.out_dir).
예외·Ctrl-C 로 끝난 문항(verdict 없는 `_run` 줄), 강제로 죽은 문항(도구 줄만), `_run` 줄이 쓰다 잘린 문항은 끝나지 않은
것으로 보고 다시 돈다. 쓰다 잘린 마지막 줄은 이어 쓰기 전에 줄바꿈으로 닫는다. 분석 스크립트(모두 rca.trace.read_traces 로
읽는다)는 끝난 시도의 줄만 쓰고, 뺀 시도와 잘린 줄은 '⚠ 깨진 줄' 수로 알린다. 같은 문항이 두 번 끝난 폴더(두 실행이
섞였다)는 러너가 모델을 올리기 전에, 분석은 계산 전에 멈춘다. 스크립트는 아무 줄도 지우지 않고, 손으로 지울 줄도 없다.

용례:  PYTHONPATH=src python eval/run_eval.py --out eval/out/<이름>
       python eval/analyze_eval.py eval/out/<이름>
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rca.orchestrator import Agents, get_engine  # noqa: E402
from rca.trace import Tracer, done_qids, out_dir, run_tags, shell_arg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "eval/qa/gold.jsonl"

from rca.orchestrator import ALL_TRIGGERS  # noqa: E402

# 주 비교 2조건 + leave-one-trigger-out 4조건.
# LOO는 counterfactual 추정을 실측으로 대체한다: 트리거를 실제로 끄고 다시 돌리면
# 거절되던 질의가 어느 경로를 타는지, 정말 답이 나오는지가 로그에 남는다.
LOO_TRIGGERS = ["INSUFFICIENT_EVIDENCE", "PRIVACY_RESTRICTED",
                "OUT_OF_SCHEMA", "GRAPH_PATH_NOT_FOUND"]

CONDITIONS = [
    {"name": "proposed", "abstain_on": ALL_TRIGGERS},
    {"name": "no_abstain", "abstain_on": frozenset()},
] + [
    {"name": f"loo_{t.lower()}", "abstain_on": ALL_TRIGGERS - {t}}
    for t in LOO_TRIGGERS
]


def main() -> None:
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, metavar="DIR",
                    help="trace 를 쓸 폴더(상대 경로는 저장소 루트 기준). 이 저장소 안에서는 eval/out 아래만 받는다"
                         "(커밋된 기준선 eval/runs 는 읽기 전용). 예: eval/out/run1")
    ap.add_argument("--engine", choices=["graph", "loop"], default="graph",
                    help="실행판: graph = LangGraph StateGraph(기본), loop = 반복문 기준판(같은 결과)")
    ap.add_argument("--only", default=None,
                    help="이 조건 하나만 실행. 셸에서 조건별로 순차 호출하면 "
                         "동시 실행에서 생기는 done-체크 경쟁 조건을 원천 차단한다.")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):   # 경로의 UTF-8 이 아닌 바이트를 찍다가 멈추지 않게(노트북·StringIO 출력에는 없다)
        sys.stdout.reconfigure(errors="backslashreplace")
    conds = [c for c in CONDITIONS if args.only is None or c["name"] == args.only]
    if not conds:
        sys.exit(f"조건 없음: {args.only} (있는 조건: {', '.join(c['name'] for c in CONDITIONS)})")
    gold = [json.loads(l) for l in GOLD.read_text(encoding="utf-8").split("\n") if l.strip()]
    runs = out_dir(args.out, {g["qid"] for g in gold}, root=ROOT, tags=run_tags(args.engine))   # 모델을 올리기 전에 거부한다
    run_query = get_engine(args.engine)   # 모델을 올리기 전에 실행판을 불러 본다(graph 는 langgraph 가 필요하다)
    agents = Agents()   # 모델·DB 1회 로드
    print(f"문항 {len(gold)} × 조건 {len(conds)}")

    total = 0
    for cfg in conds:
        out = runs / f"{cfg['name']}.jsonl"
        # 이어가기: 끝난 문항(verdict 가 있는 `_run` 줄)은 건너뛴다. 예외·Ctrl-C·죽은 프로세스로 끝난 문항은 다시 돈다.
        done = done_qids(out)
        tr = Tracer(out, run_id="eval", system=cfg["name"], backbone=None,   # use_llm=False, generate=False — 이 실행에는 LLM 이 없다
                    temperature=0.0, seed=0)
        t0 = time.perf_counter()
        n = 0
        for g in gold:
            if g["qid"] in done:
                continue
            n += 1
            with tr.query(g["qid"]) as summ:
                st = run_query(g["question"], g["qid"], tr, agents,
                               system=cfg["name"], abstain_on=cfg["abstain_on"],
                               use_llm=False, generate=False)
                summ.update(verdict=st.verdict, answer_confidence=st.answer_confidence,
                            abstain_reason=st.abstain_reason, route_pred=st.route_pred,
                            route_conf=st.route_conf, cited=st.cited, engine=args.engine, data=os.environ.get("RCA_DATA_DIR", "data"))
        total += n
        print(f"  {cfg['name']:11s} 새로 {n}문항, 이미 있어 건너뜀 {len(gold) - n}문항 "
              f"{time.perf_counter()-t0:.0f}s → {out}")

    print(f"\n새로 실행한 문항 {total}")
    print(f"지표: python eval/analyze_eval.py {shell_arg(runs)}")


if __name__ == "__main__":
    main()
