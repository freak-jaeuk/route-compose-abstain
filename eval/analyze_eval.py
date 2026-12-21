"""평가 trace → 지표 표. 조건별로 route F1·coverage·selective accuracy·거절 P/R·AURC.

route 지표와 답변 지표를 섞지 않는다(동어반복 방지). v0.1은 라우팅·거절 중심이고,
답변 내용 채점(EM/F1·수동)은 별도 표로 추후 붙인다.

용례:  python eval/analyze_eval.py [trace 폴더]   # 없으면 커밋된 기준선 eval/runs. 상대 경로는 저장소 루트 기준
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rca.trace import check_out, read_traces  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "eval/qa/gold.jsonl"
BASE = ROOT / "eval/runs"
RUNS = ROOT / sys.argv[1] if len(sys.argv) > 1 else BASE
ROUTES = ["SQL", "DOCUMENT", "GRAPH", "COMPOSITE", "ABSTAIN"]


def macro_f1(pairs):
    f1s = []
    for c in ROUTES:
        tp = sum(g == c and p == c for g, p in pairs)
        fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        if tp + fn == 0 and fp == 0:
            continue
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def aurc(scored):
    """area under risk-coverage. (confidence, correct). 낮을수록 좋다. 동점 블록 처리."""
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



def _assert_complete(by, gold):
    """조건별 문항 수가 gold와 다르면 즉시 실패한다.

    부분 실행된 trace로도 지표가 '그럴듯하게' 계산되는 것이 이 파이프라인의 실제 위험이다
    (리뷰어가 17/60 실행분으로 계산된 수치를 본 사례가 있다).
    """
    for system, rs in by.items():
        n = len(rs) if isinstance(rs, list) else len(rs)
        if n != len(gold):
            raise SystemExit(f"INCOMPLETE: {system} has {n}/{len(gold)} queries in {RUNS} — {_fill_hint(system, rs, gold)}")


def _fill_hint(system, rs, gold) -> str:
    """빠진 문항을 어떻게 할지. 커밋된 폴더나 그 사본을 지금 코드로 채우면 옛 기준선에 새 줄이 섞이므로 권하지 않는다."""
    if RUNS.resolve() == BASE.resolve():
        return "커밋된 기준선이 온전하지 않다(git status 로 확인하라). 새 실행은 --out 으로 다른 폴더에 쓴다"
    if len(rs) > len(gold):
        return ("같은 qid 의 `_run` 줄이 겹친다 — 한 파일에 두 실행이 붙었거나(지원하지 않는다, src/rca/trace.py) "
                "같은 조건의 trace 가 이 폴더의 다른 파일에도 있다")
    try:
        check_out(RUNS, root=ROOT)
    except SystemExit as e:
        return f"{e}. 커밋된 폴더면 커밋된 그대로 빠진 문항이 있을 수 있다(docs/IMPLEMENTATION.md §7)"
    runner = ("eval/shapley.py --game 5" if system.startswith("shap5_") or system == "loo_low_router_confidence"
              else "eval/shapley.py" if system.startswith("shap_") else "eval/run_eval.py")
    return ("직접 돌린 --out 폴더면 verdict 있는 `_run` 줄이 없는 qid 의 줄과 잘린 줄을 먼저 손으로 지우고(중단·예외로 끝난 "
            f"문항은 이어 돌 때 건너뛰거나 겹친다, docs/IMPLEMENTATION.md §7) {runner} 를 같은 --out 으로 다시 돌려 채운다. "
            "커밋된 폴더의 사본이면 채우지 말고(옛 기준선에 지금 코드의 줄이 섞인다) 새 --out 폴더로 처음부터 돈다")

def main() -> None:
    gold = {}
    for line in GOLD.read_text(encoding="utf-8").splitlines():
        if line.strip():
            g = json.loads(line)
            gold[g["qid"]] = g

    rows, corrupt = read_traces(RUNS)
    if corrupt:
        print(f"⚠ 깨진 줄 {len(corrupt)}")
    runs_by = defaultdict(list)
    for r in rows:
        if r.get("tool") == "_run":
            runs_by[r["system"]].append(r)
    other = sorted({r.get("qid") for r in rows} - set(gold) - {None}, key=str)   # 러너의 out_dir 처럼 폴더의 모든 줄
    if other:
        sys.exit(f"{RUNS}: gold 에 없는 qid {len(other)}개가 있다(예: {', '.join(map(str, other[:3]))}) — " + (
            "커밋된 기준선이 온전하지 않다(git status 로 확인하라)" if RUNS.resolve() == BASE.resolve() else
            "다른 문항 세트의 trace 다. 확인셋은 eval/analyze_confirmation.py, held-out 은 "
            "eval/go_no_go/analyze_heldout_v1.py --runs 로 분석한다"))
    if not runs_by:
        sys.exit(f"trace 없음: {RUNS} — " + ("커밋된 기준선이 온전하지 않다(git status 로 확인하라)"
                                            if RUNS.resolve() == BASE.resolve() else "먼저 eval/run_eval.py --out <폴더>"))
    _assert_complete(runs_by, gold)

    n = len(gold)
    n_una = sum(1 for g in gold.values() if not g["answerable"])
    print(f"\n## 거절 ON/OFF 비교 (문항 {n}, 답변불가 {n_una})")
    print("\n두 지표 family를 섞지 않는다. **answerability**는 '답할지 말지'의 품질만 보고"
          "\n(답변불가에 답하면 오답, 라우팅 무관), **task**는 라우팅 정확도까지 포함한다."
          "\n논문 헤드라인은 answerability 쪽이다.\n")
    head = ["condition", "coverage", "risk(ans)", "AURC(ans)↓", "abst.P", "abst.R",
            "route F1", "err(task)", "sel.acc(task)"]
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join(["---"] * len(head)) + "|")

    for system in ["proposed", "no_abstain"]:
        rs = runs_by.get(system)
        if not rs:
            continue

        def answerable(r):
            """answerability 기준: 이 질의에 답했다면 맞았을까 = gold가 답변가능한가."""
            return bool(gold[r["qid"]]["answerable"])

        def task_correct(r):
            """task 기준: 라우팅까지 맞아야 정답. 답변불가는 거절이 정답."""
            g = gold[r["qid"]]
            if not g["answerable"]:
                return r["verdict"] == "ABSTAIN"
            return r["verdict"] == "ANSWER" and r.get("route_pred") == g["route_label"]

        answered = [r for r in rs if r["verdict"] == "ANSWER"]
        pairs = [(gold[r["qid"]]["route_label"], r.get("route_pred") or "ABSTAIN") for r in rs]
        cov = len(answered) / n

        # answerability family (논문 헤드라인)
        risk_ans = (sum(not answerable(r) for r in answered) / len(answered)) if answered else 0.0
        auc_ans = aurc([(r.get("answer_confidence") or 0.0, answerable(r)) for r in rs])

        # task family (라우팅 포함)
        sel_acc = (sum(task_correct(r) for r in answered) / len(answered)) if answered else 0.0
        err_task = 1.0 - sel_acc if answered else 0.0

        tp = sum(r["verdict"] == "ABSTAIN" and not gold[r["qid"]]["answerable"] for r in rs)
        fp = sum(r["verdict"] == "ABSTAIN" and gold[r["qid"]]["answerable"] for r in rs)
        fn = sum(r["verdict"] != "ABSTAIN" and not gold[r["qid"]]["answerable"] for r in rs)

        print("| " + " | ".join([
            system, f"{cov:.3f}", f"{risk_ans:.3f}", f"{auc_ans:.3f}",
            f"{tp/(tp+fp):.3f}" if tp+fp else "—", f"{tp/(tp+fn):.3f}" if tp+fn else "—",
            f"{macro_f1(pairs):.3f}", f"{err_task:.3f}", f"{sel_acc:.3f}",
        ]) + " |")

    print("\n### 거절 사유 분포 (proposed) — 정당한 거절 / 오거절")
    just, false_ = defaultdict(int), defaultdict(int)
    for r in runs_by.get("proposed", []):
        if not r.get("abstain_reason"):
            continue
        (false_ if gold[r["qid"]]["answerable"] else just)[r["abstain_reason"]] += 1
    for k in sorted(set(just) | set(false_), key=lambda x: (-(just[x] + false_[x]), x)):   # 동점은 이름순(집합 순서는 실행마다 다르다)
        print(f"  {k}: {just[k]} / {false_[k]}")

    if RUNS.resolve() == BASE:   # 커밋된 기준선의 결과를 요약하는 고정 문장이다. 다른 폴더의 결과는 위 표로만 본다
        print(f"\n핵심: 거절 OFF는 답변불가 {n_una}문항에 전부 답한다. 거절 ON은 그중 일부를 거절로 전환하되,"
              "\n답변가능 질의도 일부 거절해 coverage를 잃는다. CI는 bootstrap_ci.py 참조.")


if __name__ == "__main__":
    main()
