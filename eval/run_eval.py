"""평가 실행 — 60문항 × 6조건. trace를 남기고 지표는 eval/analyze_eval.py 로.

"거절이 오답률을 낮추는가"를 같은 라우터·같은 검색으로 비교한다.
- proposed   : abstention ON  (근거 부족·범위 밖·PII → 거절)
- no_abstain : abstention OFF (같은 시스템에서 거절 관문을 모두 끈 조건 — 예외 없이 끝난 문항은 모두 ANSWER)
- loo_*      : 거절 사유 하나만 끈 leave-one-trigger-out 4조건

LLM 호출은 없다(use_llm=False, generate=False): 라우터는 규칙, 답변 생성은 끈다.
SQL·문서·그래프 검색은 실제로 돈다. 문항 단위로 이어서 돈다: "_run" 문자열이 든 줄의 qid 는 건너뛴다.
예외로 끝난 문항에도 verdict 없는 `_run` 줄이 남아 건너뛰어지고, 강제로 죽은 문항은 도구 줄만 남아 재실행하면
같은 qid 의 줄이 겹친다. 쓰다 잘린 줄은 감지하지 않는다: 잘린 위치에 따라 재개가 디코딩 오류로 멈추거나, 그대로 이어 가며
다음 줄을 그 조각 뒤에 붙여 써서 모든 줄을 읽는 eval/make_results.py 같은 스크립트가 그 줄에서 멈춘다(알려진 버그,
docs/IMPLEMENTATION.md §7).
스크립트는 아무 줄도 지우지 않는다. 다시 돌리기 전에 잘린 줄과, verdict 있는 `_run` 줄이 없는 qid 의 줄을 손으로 지워라.

용례:  PYTHONPATH=src python eval/run_eval.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rca.orchestrator import Agents, run_query  # noqa: E402
from rca.trace import Tracer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "eval/qa/gold.jsonl"
RUNS = ROOT / "eval/runs"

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
    ap.add_argument("--only", default=None,
                    help="이 조건 하나만 실행. 셸에서 조건별로 순차 호출하면 "
                         "동시 실행에서 생기는 done-체크 경쟁 조건을 원천 차단한다.")
    args = ap.parse_args()
    gold = [json.loads(l) for l in GOLD.read_text(encoding="utf-8").splitlines() if l.strip()]
    agents = Agents()   # 모델·DB 1회 로드
    print(f"문항 {len(gold)} × 조건 {len(CONDITIONS)}")

    for cfg in [c for c in CONDITIONS if not args.only or c["name"] == args.only]:
        out = RUNS / f"{cfg['name']}.jsonl"
        # 이어가기: "_run" 줄이 있는 qid 는 건너뛴다(예외로 끝난 qid 포함). 죽은 qid 는 다시 돌지만 도구 줄이 겹친다 — 모듈 docstring 참고.
        done = set()
        if out.exists():
            done = {json.loads(l)["qid"] for l in out.read_text(encoding="utf-8").splitlines()
                    if l.strip() and '"_run"' in l}
        tr = Tracer(out, run_id="eval", system=cfg["name"], backbone=None,   # use_llm=False, generate=False — 이 실행에는 LLM 이 없다
                    temperature=0.0, seed=0)
        t0 = time.perf_counter()
        for g in gold:
            if g["qid"] in done:
                continue
            with tr.query(g["qid"]) as summ:
                st = run_query(g["question"], g["qid"], tr, agents,
                               system=cfg["name"], abstain_on=cfg["abstain_on"],
                               use_llm=False, generate=False)
                summ.update(verdict=st.verdict, answer_confidence=st.answer_confidence,
                            abstain_reason=st.abstain_reason, route_pred=st.route_pred,
                            route_conf=st.route_conf, cited=st.cited)
        print(f"  {cfg['name']:11s} {len(gold)}문항 {time.perf_counter()-t0:.0f}s → {out.relative_to(ROOT)}")

    print("\n지표: python eval/analyze_eval.py")


if __name__ == "__main__":
    main()
