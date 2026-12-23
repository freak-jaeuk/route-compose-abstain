"""트리거 기여도의 Shapley 값 — leave-one-out이 캐스케이드 때문에 실패하는 자리를 메운다.

`loo_ablation.py`는 트리거를 하나씩 꺼서 기여도를 쟀고, 그 결과 셋 중 셋이 0으로
나왔다. 0인 이유는 기여가 없어서가 아니라 하류 게이트가 그 질의를 대신 잡기 때문이다
(캐스케이드). 즉 leave-one-out은 상호작용이 있는 기여를 분해하지 못한다.

Shapley 값은 그 상호작용을 정면으로 다룬다: 각 트리거의 기여를 **모든 가능한 부분집합에
대해** 한계 기여의 가중 평균으로 정의한다. 트리거가 4개뿐이라 부분집합이 2^4 = 16개,
즉 16 × 60 = 960회 실행이면 근사 없이 **정확한** Shapley 값이 나온다.

  φ_i = Σ_{S ⊆ N\\{i}}  |S|!(n−|S|−1)!/n!  ·  [v(S∪{i}) − v(S)]

v(S) = 트리거 집합 S 와 게임 밖 트리거를 켰을 때의 answerability risk. 게임 밖 트리거는 모든 조건에서 켜 둔다:
기본값인 4인 게임은 4개(router confidence, SQL execution, source conflict, budget), README·eval/RESULTS.md 의
수치인 5인 게임(--game 5, router confidence 까지 분해)은 3개(SQL execution, source conflict, budget)다. φ가 음수면 그 트리거가 Shapley 가중 평균으로 risk를 낮춘다.
특정 조합에서는 올릴 수도 있다: 5인 게임에서 router 는 φ<0 이지만 E 에 더하면 risk 가 0.098 → 0.114 로 오른다.

trace 와 결과 JSON(shapley.json, --game 5 는 shapley5.json)은 --out 폴더에 쓴다. 커밋된 기준선 eval/runs 와
그 안의 폴더는 읽기 전용이라 거부한다(rca.trace.out_dir; 다른 마운트로 닿은 경로처럼 알아보지 못하는 경우는
docs/IMPLEMENTATION.md §2). 커밋된 eval/shapley.json·eval/shapley5.json 은 건드리지 않는다.
eval/run_eval.py 와 같은 60문항이라 같은 --out 을 함께 쓸 수 있다: 그 폴더의 proposed·loo_* trace 를 재사용한다.

용례:  python eval/shapley.py --out eval/out/<이름>            # 그 폴더에 없는 조건은 실행하고, 다 있으면 계산만
                                                              #   (기본값: 대체된 4인 게임, 16조건)
       python eval/shapley.py --game 5 --out eval/out/<이름>  # 5인 게임(32조건) — README·eval/RESULTS.md 의 수치
                                                              #   (커밋된 것은 eval/runs 의 trace 와 eval/shapley5.json)
       python eval/shapley.py --dry --out eval/out/<이름>     # 무엇을 실행해야 하는지만 본다
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rca.orchestrator import ALL_TRIGGERS, Agents, get_engine  # noqa: E402
from rca.trace import Tracer, done_qids, out_dir, read_traces, run_tags  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "eval/qa/gold.jsonl"
# main() 이 --out 으로 채운다: trace 와 결과 JSON 을 모두 그 폴더에 쓴다.
RUNS: Path
OUT: Path

# 분해 대상. 순서 고정 — 조건 이름이 이 순서에 의존한다.
#
# game=4 는 실행 게이트 4개만 분해한다. router confidence 게이트가 항상 켜져 있어서
# privacy 질의를 대신 잡기 때문에 privacy 의 φ가 인위적으로 0이 되고, v(∅) 도
# OFF 조건과 일치하지 않는다 — 게임 밖 플레이어가 남아 있다는 뜻이다.
#
# game=5 는 이 벤치마크에서 실제로 발화하는 5개를 전부 넣는다. 나머지 3개
# (SQL_EXECUTION_FAILURE, SOURCE_CONFLICT, BUDGET_EXCEEDED)는 60문항 중 한 번도
# 발화하지 않으므로 켜 두든 끄든 v(S)가 같다. 따라서 v(∅)는 Abstention OFF 와
# 같아야 하고 Σφ 는 논문이 보고하는 위험 감소 전량이어야 한다 — 둘 다 실행 후 검증한다.
_GAMES = {
    4: (["INSUFFICIENT_EVIDENCE", "PRIVACY_RESTRICTED",
         "OUT_OF_SCHEMA", "GRAPH_PATH_NOT_FOUND"], ""),
    5: (["INSUFFICIENT_EVIDENCE", "PRIVACY_RESTRICTED",
         "OUT_OF_SCHEMA", "GRAPH_PATH_NOT_FOUND", "LOW_ROUTER_CONFIDENCE"], "5"),
}
SHORT = {"INSUFFICIENT_EVIDENCE": "E", "PRIVACY_RESTRICTED": "P",
         "OUT_OF_SCHEMA": "S", "GRAPH_PATH_NOT_FOUND": "G",
         "LOW_ROUTER_CONFIDENCE": "R"}

# main() 이 --game 으로 다시 채운다. 모듈 로드 시점 기본값은 4인 게임이다(대체됨 — README·RESULTS 의
# 수치는 --game 5; 커밋된 eval/shapley.json 은 스토어 재구축 전 결과).
PLAYERS, SUFFIX = _GAMES[4][0], _GAMES[4][1]
ALWAYS_ON = frozenset(ALL_TRIGGERS) - frozenset(PLAYERS)


def cond_name(subset: frozenset) -> str:
    """부분집합 → 조건 이름. 이미 있는 조건은 그 이름을 재사용한다(재실행 낭비 방지).

    `proposed` 와 `loo_*` 만 게임 간에 공유된다. 두 경우 모두 켜지는 트리거 집합이
    `ALL_TRIGGERS` 또는 `ALL_TRIGGERS - {하나}` 로 게임 정의와 무관하게 같기 때문이다.

    나머지 부분집합은 반드시 게임별로 분리해야 한다. 4인 게임의 `shap_E` 는 router
    게이트가 켜진 채 실행됐으므로, 5인 게임에서 같은 이름이 가리키는 구성(router 꺼짐)과
    **다른 조건**이다. 접미사 없이 재사용하면 서로 다른 시스템의 risk 를 한 격자에
    섞게 된다 — loo_ablation.py 가 막고 있는 것과 같은 종류의 오염이다.
    """
    if subset == frozenset(PLAYERS):
        return "proposed"
    missing = frozenset(PLAYERS) - subset
    if len(missing) == 1:
        return f"loo_{next(iter(missing)).lower()}"
    return f"shap{SUFFIX}_" + ("".join(SHORT[p] for p in PLAYERS if p in subset) or "none")


def subsets():
    for k in range(len(PLAYERS) + 1):
        for c in itertools.combinations(PLAYERS, k):
            yield frozenset(c)


def load_gold() -> dict:
    return {json.loads(l)["qid"]: json.loads(l)
            for l in GOLD.read_text(encoding="utf-8").split("\n") if l.strip()}


def risk_of(runs, gold) -> float:
    answered = [r for r in runs if r.get("verdict") == "ANSWER"]
    if not answered:
        return 0.0
    return sum(not gold[r["qid"]]["answerable"] for r in answered) / len(answered)


def run_condition(name: str, abstain_on: frozenset, gold_rows: list, agents, run_query, engine: str) -> int:
    """빠진 문항만 돌리고, 새로 돌린 문항 수를 돌려준다."""
    out = RUNS / f"{name}.jsonl"
    done = done_qids(out)   # 끝난 문항(verdict 가 있는 `_run` 줄)만 든다. 예외·Ctrl-C 로 끝난 문항은 다시 돈다
    todo = [g for g in gold_rows if g["qid"] not in done]
    if not todo:
        return 0
    tr = Tracer(out, run_id="shapley", system=name, backbone=None,   # use_llm=False, generate=False — 이 실행에는 LLM 이 없다
                temperature=0.0, seed=0)
    t0 = time.perf_counter()
    for g in todo:
        with tr.query(g["qid"]) as summ:
            st = run_query(g["question"], g["qid"], tr, agents, system=name,
                           abstain_on=abstain_on, use_llm=False, generate=False)
            summ.update(verdict=st.verdict, answer_confidence=st.answer_confidence,
                        abstain_reason=st.abstain_reason, route_pred=st.route_pred,
                        route_conf=st.route_conf, cited=st.cited, engine=engine, data=os.environ.get("RCA_DATA_DIR", "data"))
    print(f"  {name:14s} 새로 {len(todo)}문항, 이미 있어 건너뜀 {len(gold_rows) - len(todo)}문항 "
          f"{time.perf_counter() - t0:.0f}s")
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, metavar="DIR",
                    help="trace 와 결과 JSON 을 쓸 폴더(상대 경로는 저장소 루트 기준). 이 저장소 안에서는 eval/out "
                         "아래만 받는다(커밋된 기준선 eval/runs 는 읽기 전용). 예: eval/out/shap1")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--engine", choices=["graph", "loop"], default="graph",
                    help="실행판: graph = LangGraph StateGraph(기본), loop = 반복문 기준판(같은 결과)")
    ap.add_argument("--game", type=int, choices=sorted(_GAMES), default=4,
                    help="분해할 플레이어 수. 4=실행 게이트 4개(대체된 예전 게임), 5=이 벤치마크에서 발화하는 전부(README·RESULTS 의 수치)")
    ap.add_argument("--shard", default=None, metavar="i/k",
                    help="전체 조건 목록을 k등분한 i번째(0부터 k-1) 몫 중 이 폴더에 아직 없는 조건만 실행하고 종료. "
                         "몫은 이미 끝난 조건과 무관하게 정해지고 조건별로 파일이 갈리므로, 샤드를 언제 시작해도 "
                         "서로 겹치지 않는다(모든 샤드가 같은 --game·같은 k 를 쓰고 같은 i/k 를 둘 돌리지 않는 한. --game 이 "
                         "다른 샤드나 run_eval.py 를 같은 폴더에서 함께 돌리면 둘이 함께 쓰는 proposed·loo_* 를 둘 다 돌려 줄이 "
                         "겹칠 수 있다). 집계는 --shard 없이 한 번 더 "
                         "부르면 된다.")
    args = ap.parse_args()
    if args.shard is not None:   # 빈 값이나 범위 밖의 i 를 '샤드 없음'이나 다른 샤드와 겹치는 몫으로 읽지 않는다
        try:
            i, k = (int(x) for x in args.shard.split("/"))
        except ValueError:
            ap.error("--shard 는 i/k 꼴이다(정수 둘)")
        if not 0 <= i < k:
            ap.error("--shard i/k 는 0 <= i < k 여야 한다")
    if hasattr(sys.stdout, "reconfigure"):   # 경로의 UTF-8 이 아닌 바이트를 찍다가 멈추지 않게(노트북·StringIO 출력에는 없다)
        sys.stdout.reconfigure(errors="backslashreplace")

    global PLAYERS, SUFFIX, ALWAYS_ON, RUNS, OUT
    PLAYERS, SUFFIX = _GAMES[args.game]
    ALWAYS_ON = frozenset(ALL_TRIGGERS) - frozenset(PLAYERS)
    gold = load_gold()
    gold_rows = [json.loads(l) for l in GOLD.read_text(encoding="utf-8").split("\n") if l.strip()]
    qids = {g["qid"] for g in gold_rows}
    RUNS = out_dir(args.out, qids, make=not args.dry, root=ROOT)   # 모델을 올리기 전에 거부한다. --dry 는 폴더를 만들지 않는다
    # 실행판·저장소가 다른 trace 에는 이어 쓰지 않는다 — 이어 쓸 조건이 있을 때만 본다(다 끝난 폴더, 예를 들어 커밋된
    # trace 의 사본은 계산만 하므로 그 칸이 없어도 된다)
    tags_ok = lambda: out_dir(args.out, qids, make=False, root=ROOT, tags=run_tags(args.engine))
    OUT = RUNS / f"shapley{SUFFIX}.json"

    # 파일이 있다고 조건이 끝난 게 아니다. 중단된 실행이 48/60 짜리 파일을 남기면
    # 존재만 보는 판정은 그 조건을 완료로 치고 넘어가고, 마지막 완결성 검사에서야
    # 죽는다 — 그 사이 실행한 나머지 조건은 전부 낭비다. 문항 수로 판정한다.
    # out_dir 가 다른 문항 세트의 qid 가 든 폴더를 거부했으므로, 여기서 세는 qid 는 모두 gold 의 것이다.
    plan = [(s, cond_name(s)) for s in subsets()]
    have = {p.stem for p in RUNS.glob("*.jsonl") if p.is_file() and len(done_qids(p)) >= len(qids)}
    todo = [(s, n) for s, n in plan if n not in have]
    print(f"부분집합 {len(plan)}개, 이미 있음 {len(plan) - len(todo)}, 실행 필요 {len(todo)}")
    if args.dry:
        for s, n in todo:
            print(f"  {n:14s} on={sorted(SHORT[p] for p in s) or '없음'}")
        return

    if args.shard is not None:
        mine = [(s, n) for s, n in plan[i::k] if n not in have]
        print(f"샤드 {i}/{k}: {len(mine)}개 — {[n for _, n in mine]}", flush=True)
        new = 0
        if mine:
            tags_ok()
            run_query = get_engine(args.engine)
            agents = Agents()
            for s, n in mine:
                new += run_condition(n, ALWAYS_ON | s, gold_rows, agents, run_query, args.engine)
        print(f"새로 실행한 문항 {new} → {RUNS}")
        return

    new = 0
    if todo:
        tags_ok()
        run_query = get_engine(args.engine)
        agents = Agents()
        for s, n in todo:
            new += run_condition(n, ALWAYS_ON | s, gold_rows, agents, run_query, args.engine)
    print(f"새로 실행한 문항 {new} → {RUNS}")

    # 조건별 v(S) = risk
    rows, corrupt = read_traces(RUNS)
    if corrupt:
        print(f"⚠ 깨진 줄 {len(corrupt)}")
    by = defaultdict(list)
    for r in rows:
        if r.get("tool") == "_run":
            by[r["system"]].append(r)

    v = {}
    for s, n in plan:
        if n not in by:
            sys.exit(f"조건 {n} 의 trace가 없다 — 먼저 실행하라")
        if len(by[n]) != len(gold):
            sys.exit(f"조건 {n}: {len(by[n])}/{len(gold)} 문항 — 미완이다")
        v[s] = risk_of(by[n], gold)

    # 정확 Shapley
    n_players = len(PLAYERS)
    phi = {}
    for p in PLAYERS:
        others = [q for q in PLAYERS if q != p]
        total = 0.0
        for k in range(len(others) + 1):
            w = math.factorial(k) * math.factorial(n_players - k - 1) / math.factorial(n_players)
            for c in itertools.combinations(others, k):
                S = frozenset(c)
                total += w * (v[S | {p}] - v[S])
        phi[p] = total

    # 효율성 공리 검증: Σφ = v(N) − v(∅). 어긋나면 구현이 틀린 것이다.
    lhs, rhs = sum(phi.values()), v[frozenset(PLAYERS)] - v[frozenset()]
    assert abs(lhs - rhs) < 1e-9, f"효율성 위반: Σφ={lhs} ≠ v(N)−v(∅)={rhs}"

    loo = {p: v[frozenset(PLAYERS)] - v[frozenset(PLAYERS) - {p}] for p in PLAYERS}

    print(f"\nv(∅) = {v[frozenset()]:.4f} ({len(PLAYERS)}개 전부 끔), "
          f"v(N) = {v[frozenset(PLAYERS)]:.4f} (전부 켬)\n")
    print("| 트리거 | Shapley φ | leave-one-out Δ | 차이 |")
    print("|---|---|---|---|")
    for p in PLAYERS:
        print(f"| {p} | {phi[p]:+.4f} | {loo[p]:+.4f} | {phi[p] - loo[p]:+.4f} |")
    print(f"\nΣφ = {lhs:+.4f} = v(N) − v(∅) = {rhs:+.4f}  (효율성 공리 통과)")
    print("φ < 0 = 그 트리거가 risk를 낮춘다. LOO Δ = v(N)−v(N∖{i}) 로 같은 '켜는' 규약이므로")
    print("부호를 뒤집지 않는다. (예전에 여기서 -loo 로 저장해 논문 표의 LOO 열이 반대로 인쇄됐다.)")

    OUT.write_text(json.dumps({
        "players": PLAYERS,
        "v": {cond_name(s): v[s] for s in v},
        "shapley": phi,
        "leave_one_out": loo,
        "efficiency_check": {"sum_phi": lhs, "v_full_minus_empty": rhs},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
