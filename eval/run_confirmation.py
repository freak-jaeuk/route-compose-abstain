"""확인셋을 두 조건(전체 정책 / abstention OFF)으로만 돌린다.

트리거 격자는 감사셋에서만 돌린다. 확인셋의 목적은 감사셋이 안 건드린 슬롯에서
게이트 거동이 재현되는가이지 귀속을 다시 하는 게 아니다.

trace 는 --out 폴더에 쓴다. 커밋된 기준선 eval/runs_confirmation 과 그 안의 폴더는 읽기 전용이라
거부한다(rca.trace.out_dir; 다른 마운트로 닿은 경로처럼 알아보지 못하는 경우는 docs/IMPLEMENTATION.md §2). 같은 폴더에서는 문항 단위로 이어서 돈다(eval/run_eval.py 와 같은 규칙).
다른 문항 세트의 trace 가 이미 든 폴더는 거부한다(rca.trace.out_dir).

용례:  PYTHONPATH=src python eval/run_confirmation.py --out eval/out/<이름>
       python eval/analyze_confirmation.py eval/out/<이름>
"""
import argparse, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rca.orchestrator import ALL_TRIGGERS, Agents, get_engine  # noqa: E402
from rca.trace import Tracer, done_qids, out_dir, run_tags, shell_arg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, metavar="DIR",
                help="trace 를 쓸 폴더(상대 경로는 저장소 루트 기준). 이 저장소 안에서는 eval/out 아래만 받는다"
                     "(커밋된 기준선 eval/runs_confirmation 은 읽기 전용). 예: eval/out/confirm1")
ap.add_argument("--engine", choices=["graph", "loop"], default="graph",
                help="실행판: graph = LangGraph StateGraph(기본), loop = 반복문 기준판(같은 결과)")
args = ap.parse_args()
if hasattr(sys.stdout, "reconfigure"):   # 경로의 UTF-8 이 아닌 바이트를 찍다가 멈추지 않게(노트북·StringIO 출력에는 없다)
    sys.stdout.reconfigure(errors="backslashreplace")
QA = ROOT / "eval/qa/confirmation.jsonl"
rows = [json.loads(l) for l in open(QA, encoding="utf-8")]
RUNS = out_dir(args.out, {g["qid"] for g in rows}, root=ROOT, tags=run_tags(args.engine))   # 모델을 올리기 전에 거부한다
run_query = get_engine(args.engine)   # 모델을 올리기 전에 실행판을 불러 본다
agents = Agents()
total = 0
for name, on in [("proposed", frozenset(ALL_TRIGGERS)), ("no_abstain", frozenset())]:
    out = RUNS / f"{name}.jsonl"
    done = done_qids(out)
    todo = [g for g in rows if g["qid"] not in done]
    if not todo:
        print(f"  {name}: 이미 완료 — {len(rows)}문항 모두 {out} 에 있다"); continue
    tr = Tracer(out, run_id="confirm", system=name, backbone=None, temperature=0.0, seed=0)   # LLM 없음
    t0 = time.perf_counter()
    for g in todo:
        with tr.query(g["qid"]) as summ:
            st = run_query(g["question"], g["qid"], tr, agents, system=name,
                           abstain_on=on, use_llm=False, generate=False)
            summ.update(verdict=st.verdict, answer_confidence=st.answer_confidence,
                        abstain_reason=st.abstain_reason, route_pred=st.route_pred,
                        route_conf=st.route_conf, cited=st.cited, engine=args.engine, data=os.environ.get("RCA_DATA_DIR", "data"))
    total += len(todo)
    print(f"  {name}: 새로 {len(todo)}문항, 이미 있어 건너뜀 {len(rows) - len(todo)}문항 {time.perf_counter()-t0:.0f}s")
print(f"새로 실행한 문항 {total} → {RUNS}")
print(f"분석: python eval/analyze_confirmation.py {shell_arg(RUNS)}")
