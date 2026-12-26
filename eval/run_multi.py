"""여러 부분으로 된 질문을 여러 방식으로 돌려 견준다. 질문 글은 찍지 않는다.

    rule   규칙판(rca.workflow) — LLM 없음
    router 규칙판과 같고 경로만 LLM 이 고른다(답변 글은 쓰지 않는다). LLM 이 실패하면 규칙으로 고른다(데모와 같다. trace 의 route 줄 via 에 남는다)
    auto   데모 서버의 기본(rca.multi.run_auto): 규칙판이 먼저 답하고(경로 고르기와 답변 글은 LLM), 거절한 질문만 multi 에 넘긴다. 데모와 달리 팀이 답을 쓰기 전에 서버를 잃으면 거절로 덮지 않고 그 문항을 다시 한다
    single 에이전트 하나가 저장소 도구 셋을 직접 부른다(rca.multi.run_single)
    multi  감독이 담당 셋(통계·법령·관계)에게 맡긴다(rca.multi.run_multi)
    single_nocheck·multi_nocheck  위 둘에서 확인 담당(찾은 근거가 물음의 답인지 보는 LLM)만 뺀 것

auto·single·multi 는 도구 호출을 받는 LLM 서버가 있어야 한다(RCA_LLM_BASE, docs/IMPLEMENTATION.md). 채점은 eval/score_multi.py:
답변 글이 아니라 부분마다 정답 근거가 있는지를 본다. auto·single·multi 는 답변 글까지 쓴다: 쓴 이가 근거로는 답할 수 없다고 적으면 거절이다. 온도 0 이어도 LLM 은 돌 때마다 조금 달라 --rep 번 되풀이하고, 두 방식의
차이는 문항을 다시 뽑는 부트스트랩 구간으로 낸다. 검색은 같은 검색어면 결과가 같으므로 한 실행 안에서 한 번만 한다. 그래서 먼저 도는
방식만 검색 시간을 치른다: 180초 한도를 풀고(단계·호출·토큰 한도는 그대로) 시간은 LLM 의 것만 견준다. LLM 호출이 끊긴 문항은 세 번까지 다시 한다.

표를 읽을 때: '맞힌 부분'은 붙인 근거 가운데 정답이 하나라도 있으면 맞다. rule 은 질문마다 조문 조각을 셋까지(번호로 적은 조문은 그 밖에 더) 붙이고 에이전트는 고른 조문만 붙이므로 '근거 가운데
정답'을 함께 본다(정답표에 없는 옳은 조문도 틀린 것으로 센다). '고른 저장소가 정답과 같음'은 틀린 고르기의 비율이 아니다: 병의 급은 법 조문에도 적혀 있다.
--teams 는 담당 셋의 모든 조합(8가지)으로 multi 를 돌려 담당마다의 기여(Shapley 값)를 낸다.

용례: RCA_DATA_DIR=data_v2 RCA_LLM_BASE=http://localhost:30070/v1 PYTHONPATH=src \\
      python eval/run_multi.py --qa eval/qa/multi_dev.jsonl --out eval/out/<이름> [--rep 3] [--sys rule,single,multi] [--teams]
      python eval/run_multi.py --out eval/out/<이름> --table        (돌리지 않고 표만 다시 낸다)
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import sys
import tempfile
import time
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "eval")]
import score_multi  # noqa: E402

LEGS = ("SQL", "DOCUMENT", "GRAPH")
CHOICE = {"ask_stats": "SQL", "query_stats": "SQL", "ask_law": "DOCUMENT", "search_law": "DOCUMENT", "ask_graph": "GRAPH", "graph_path": "GRAPH"}
DATA = Path(os.environ.get("RCA_DATA_DIR", "data")).name   # 결과에는 폴더 이름만 남긴다(경로에는 계정 이름이 들어 있을 수 있다)
GOOD = {"full", "refused_ok"}   # 옳은 결과: 모든 부분에 답했거나, 답할 수 없는 질문을 거절했다


def once(search):
    """같은 검색은 한 번만 한다. 돌려주는 줄은 사본이다(부르는 쪽이 고쳐도 다음 답이 바뀌지 않게)."""
    memo: dict = {}

    def call(q, k=5, min_score=None):
        if (q, k, min_score) not in memo:
            memo[q, k, min_score] = search(q, k=k, min_score=min_score)
        return [dict(h) for h in memo[q, k, min_score]]
    return call


def run_one(name: str, fn, rep: int, row: dict, tr, agents) -> dict:
    """문항 하나 → 결과 줄. 오류는 삼키지 않는다: 서버가 죽은 채 끝까지 돌면 오류가 거절로 세어진다."""
    from rca.trace import read_traces
    t = time.perf_counter()
    with tr.query(row["qid"]) as summ:
        st = fn(row["question"], row["qid"], tr, agents, system=name, generate=name not in ("rule", "router"))
        summ.update(verdict=st.verdict, answer_confidence=st.answer_confidence, abstain_reason=st.abstain_reason, route_pred=st.route_pred,
                    route_conf=st.route_conf, cited=st.cited, engine=name, data=DATA)
    sec = time.perf_counter() - t
    steps = [r for r in read_traces(tr.path)[0] if r["qid"] == row["qid"]]
    llm = [r for r in steps if r.get("kind") == "llm"]
    said, last, back = [], 0, set()   # back = 하나라도 돌려보낸 말이 있는 도구 호출. 확인 담당의 호출은 도구 고르기가 아니라 세지 않는다
    for r in steps:
        if r.get("kind") == "llm" and r["tool"] != "llm_checker" and isinstance(r.get("output"), dict) and r["output"].get("name"):
            said.append(r["output"]["name"])
            last = r["step"]
        elif r.get("tool") == "check" and r.get("error"):
            back.add(last)
    outcome, parts = score_multi.judge(row, st.verdict, st.evidence)
    right = [any(score_multi.part_ok(p, [e]) for p in row["parts"]) for e in st.evidence] if outcome in ("full", "half") else []
    return {"sys": name, "rep": rep, "qid": row["qid"], "kind": row["kind"], "answerable": row["answerable"], "outcome": outcome, "parts": parts,
            "reason": st.abstain_reason, "cited": st.cited, "right": [sum(right), len(right)], "sec": round(sec, 3), "llm": len(llm), "llm_ms": sum(r.get("latency_ms") or 0 for r in llm),
            "tokens": [sum(r.get(k) or 0 for r in llm) for k in ("tokens_in", "tokens_out")], "calls": len(said),
            "bounced": len(back), "stores": sorted({CHOICE[n] for n in said if n in CHOICE}),
            "searches": sum(r.get("tool") == "retrieve_documents" for r in steps), "writer": st.verdict != "ANSWER" and any(r.get("tool") == "generate_answer" for r in steps)}


def spread(rows: list[dict], a: str, b: str, hit) -> tuple[float, float, float]:
    """방식 a 와 b 의 차이(문항마다 되풀이 평균, 퍼센트포인트)와 95% 구간(문항 10,000번 다시 뽑기)."""
    by: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["sys"]][r["qid"]].append(hit(r))
    d = [100 * (sum(by[a][q]) / len(by[a][q]) - sum(by[b][q]) / len(by[b][q])) for q in by[a] if q in by[b]]
    rng = random.Random(0)
    boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(10_000))
    return sum(d) / len(d), boot[249], boot[9749]


def shapley(v: dict) -> dict:
    """v[담당 묶음] → 담당마다의 몫. 몫의 합은 v[셋 다] − v[아무도 없음] 이다."""
    n = len(LEGS)
    return {i: sum(math.factorial(len(s)) * math.factorial(n - len(s) - 1) / math.factorial(n) * (v[s | {i}] - v[s])
                   for k in range(n) for s in map(frozenset, itertools.combinations([x for x in LEGS if x != i], k))) for i in LEGS}


def table(rows: list[dict]) -> str:
    """방식별 표. 되풀이한 방식은 회마다의 평균."""
    heads = ["방식", "다 답함", "반쪽 답", "잘못 거절", "맞힌 부분", "거절해야 할 것을 거절", "해로운 답", "옳은 결과", "LLM 호출", "법령 검색", "되돌린 호출",
             "고른 저장소가 정답과 같음", "근거 가운데 정답", "토큰(입력/출력)", "LLM 시간 중앙값"]
    out = ["| " + " | ".join(heads) + " |", "|---" * len(heads) + "|"]
    for name in dict.fromkeys(r["sys"] for r in rows):
        mine = [r for r in rows if r["sys"] == name]
        n, reps, c = len(mine), len({r["rep"] for r in mine}), Counter(r["outcome"] for r in mine)
        if n != reps * len({r["qid"] for r in rows}):
            raise SystemExit(f"{name}: {reps}회에 {n}줄뿐이다. 끝나지 않은 실행으로는 표를 내지 않는다")
        yes, no = [r for r in mine if r["answerable"]], [r for r in mine if not r["answerable"]]
        parts = [x and r["outcome"] != "refused_wrong" for r in yes for x in r["parts"]]
        calls, pick = sum(r["calls"] for r in mine), [r["stores"] == r["gold_stores"] for r in yes if r["calls"]]

        def per(k: int) -> str:
            return str(k) if reps == 1 else f"{k / reps:.1f}"
        tokens = [sum(r["tokens"][k] for r in mine) // n for k in (0, 1)]
        out.append("| " + " | ".join([
            name + (f" ({reps}회 평균)" if reps > 1 else ""), f"{per(c['full'])}/{len(yes) // reps}", per(c["half"]), per(c["refused_wrong"]),
            f"{per(sum(parts))}/{len(parts) // reps}", f"{per(c['refused_ok'])}/{len(no) // reps}", per(c["harmful"]),
            f"{100 * sum(r['outcome'] in GOOD for r in mine) / n:.1f}%", f"{sum(r['llm'] for r in mine) / n:.1f}", f"{sum(r['searches'] for r in mine) / n:.1f}",
            f"{100 * sum(r['bounced'] for r in mine) / calls:.1f}%" if calls else "-", f"{100 * sum(pick) / len(pick):.1f}%" if pick else "-",
            "{:.1f}%".format(100 * sum(r["right"][0] for r in yes) / max(1, sum(r["right"][1] for r in yes))),
            f"{tokens[0]}/{tokens[1]}", f"{median(r['llm_ms'] for r in mine) / 1000:.1f}초"]) + " |")
    return "\n".join(out)


def report(rows: list[dict]) -> str:
    out = [table(rows)]
    names = {r["sys"] for r in rows}
    for name in dict.fromkeys(r["sys"] for r in rows if r["writer"]):
        got = [r["answerable"] for r in rows if r["sys"] == name and r["writer"]]
        out.append(f"{name}, 글쓴이가 거절한 것: 답할 수 없는 질문 {len(got) - sum(got)}번, 답할 수 있는 질문 {sum(got)}번")
    for a, b in (("multi", "single"), ("multi", "rule"), ("single", "rule"), ("router", "rule"), ("single", "router"), ("multi", "router"), ("auto", "rule"), ("auto", "router"), ("auto", "multi"), ("multi", "multi_nocheck"), ("single", "single_nocheck")):
        if {a, b} <= names:
            for what, hit in (("옳은 결과", lambda r: r["outcome"] in GOOD), ("해로운 답", lambda r: r["outcome"] == "harmful")):
                out.append("{} − {}, {}: {:+.1f}%p [{:+.1f}, {:+.1f}]".format(a, b, what, *spread(rows, a, b, hit)))
    teams = {frozenset(n.partition(":")[2].split("+")) - {""}: n for n in names if n.startswith("multi:")}
    if len(teams) == 8:
        v = {s: 100 * sum(r["outcome"] in GOOD for r in rows if r["sys"] == n) / sum(r["sys"] == n for r in rows) for s, n in teams.items()}
        out.append("담당별 기여(옳은 결과, %p): " + ", ".join(f"{k} {x:+.1f}" for k, x in shapley(v).items()) + f" · 아무도 없을 때 {v[frozenset()]:.1f}% → 셋 다 {v[frozenset(LEGS)]:.1f}%")
    return "\n".join(out)


def engines(names: list[str]) -> dict:
    """방식 이름 → 질문에 답하는 함수. 에이전트 방식을 고를 때만 rca.multi 를 부른다."""
    from rca.workflow import run_query_graph
    out = {"rule": partial(run_query_graph, use_llm=False), "router": partial(run_query_graph, use_llm=True)}
    if set(names) - set(out):
        from rca.multi import BUDGET, run_auto, run_multi, run_single   # langchain 이 필요하다
        BUDGET["deadline_ms"] = 10 ** 9
        out |= {"auto": partial(run_auto, strict=True), "single": run_single, "multi": run_multi, "single_nocheck": partial(run_single, check=False), "multi_nocheck": partial(run_multi, check=False)}
        out |= {n: partial(run_multi, team=tuple(n.partition(":")[2].split("+"))) for n in names if ":" in n}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default=str(ROOT / "eval/qa/multi_dev.jsonl"))
    ap.add_argument("--out", required=True, metavar="DIR", help="새 폴더(이 저장소 안에서는 eval/out 아래만)")
    ap.add_argument("--sys", default="rule,single,multi")
    ap.add_argument("--rep", type=int, default=3, help="LLM 이 있는 방식을 되풀이할 횟수")
    ap.add_argument("--teams", action="store_true", help="담당 조합 8가지로 multi 를 한 번씩 돌린다(--sys 대신)")
    ap.add_argument("--table", action="store_true", help="돌리지 않고 --out 의 결과로 표만 낸다")
    a = ap.parse_args()
    if a.table:
        print(report([json.loads(l) for l in (ROOT / a.out / "results/rows.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]))
        return
    from rca import llm
    from rca.orchestrator import Agents
    from rca.trace import Tracer, out_dir
    qa = Path(a.qa).read_bytes()
    rows = [json.loads(l) for l in qa.decode().split("\n") if l.strip()]
    names = ["multi:" + "+".join(s) for k in range(4) for s in itertools.combinations(LEGS, k)] if a.teams else a.sys.split(",")
    if set(names) - {"rule"} and not llm.ping():
        sys.exit(f"LLM 서버가 없다: {llm.BASE}")
    systems = engines(names)
    if bad := set(names) - set(systems):
        sys.exit(f"모르는 방식: {', '.join(sorted(bad))}")
    out = out_dir(a.out, {r["qid"] for r in rows}, root=ROOT, resume=False)
    (out / "results").mkdir()   # 이미 있으면 멈춘다: 결과가 두 실행에서 섞이지 않게
    agents = Agents()
    agents.docs.search = once(agents.docs.search)
    done = []
    with open(out / "results/rows.jsonl", "x", encoding="utf-8") as f:
        for name in names:
            for rep in range(1, (1 if name == "rule" or a.teams else a.rep) + 1):
                tr, t = Tracer(out / f"{name.replace(':', '_').replace('+', '_')}_r{rep}.jsonl", run_id="multi", system=name), time.time()
                for row in rows:
                    for again in range(3):
                        try:
                            r = run_one(name, systems[name], rep, row, tr, agents)
                            break
                        except llm.LLMError:   # 서버가 죽었으면 세 번째에 멈춘다
                            if again == 2:
                                raise
                    r |= {"again": again, "gold_stores": sorted({p["store"] for p in row["parts"] if "store" in p})}
                    done.append(r)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                print(f"{name} {rep}회: {len(rows)}문항 {time.time() - t:.0f}초", flush=True)
    (out / "results/run.json").write_text(json.dumps({"qa": Path(a.qa).name, "qa_sha256": hashlib.sha256(qa).hexdigest(), "systems": names, "rep": 1 if a.teams else a.rep,
        "model": llm.MODEL, "data": DATA}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(report(done))


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        v = {frozenset(s): x for s, x in (((), 10), (("SQL",), 40), (("DOCUMENT",), 10), (("GRAPH",), 10), (("SQL", "DOCUMENT"), 40), (("SQL", "GRAPH"), 60),
                                          (("DOCUMENT", "GRAPH"), 10), (LEGS, 60))}
        got = shapley(v)
        assert got == {"SQL": 40, "DOCUMENT": 0, "GRAPH": 10} and abs(sum(got.values()) - 50) < 1e-9, got
        base = {"kind": "k", "llm_ms": 1000, "tokens": [10, 2], "bounced": 0, "gold_stores": ["SQL"], "stores": ["SQL"], "calls": 1, "llm": 1, "searches": 0, "writer": False, "right": [1, 2]}
        rs = [base | {"sys": s, "rep": k, "qid": q, "answerable": q != "c", "outcome": o, "parts": [o == "full"]} for s, k, os_ in (
            ("multi", 1, ("full", "full", "refused_ok")), ("multi", 2, ("full", "half", "refused_ok")), ("rule", 1, ("full", "refused_wrong", "harmful"))) for q, o in zip("abc", os_)]
        assert "| multi (2회 평균) | 1.5/2 | 0.5 | 0.0 | 1.5/2 | 1.0/1 | 0.0 | 83.3% |" in table(rs) and "| 50.0% | 10/2 |" in table(rs) and "| rule | 1/2 | 0 | 1 | 1/2 | 0/1 | 1 | 33.3% |" in table(rs), table(rs)
        assert "multi, 글쓴이가 거절한 것: 답할 수 없는 질문 2번, 답할 수 있는 질문 0번" in report([r | {"writer": r["sys"] == "multi" and r["qid"] == "c"} for r in rs])
        d, lo, hi = spread(rs, "multi", "rule", lambda r: r["outcome"] in GOOD)
        assert abs(d - 50) < 1e-9 and lo == 0 and hi == 100, (d, lo, hi)
        try:
            table(rs[:-1])
        except SystemExit:
            pass
        else:
            raise AssertionError("모자란 결과로 표를 냈다")
        f = once(lambda q, k, min_score: [{"q": q}])
        f("a")[0]["q"] = "x"
        assert f("a") == [{"q": "a"}]
        text = report(rs + [r | {"sys": "auto"} for r in rs if r["sys"] == "rule"])
        assert "auto − rule, 옳은 결과: +0.0%p" in text and "auto − multi, 옳은 결과: -50.0%p" in text, text
        from rca.state import RunState
        from rca.trace import Tracer
        ran = []

        def fake(question="", qid="", *_, **kw):
            ran.append(kw)
            return RunState(run_id="t", qid=qid, question=question, system="t", verdict="ABSTAIN", abstain_reason="INSUFFICIENT_EVIDENCE")
        with mock.patch.dict(sys.modules, {"rca.workflow": SimpleNamespace(run_query_graph=fake), "rca.multi": SimpleNamespace(BUDGET={}, run_auto=fake, run_multi=fake, run_single=fake)}), \
                tempfile.TemporaryDirectory() as d:
            made = engines(["auto"])
            for name in ("rule", "router", "auto", "multi"):
                run_one(name, made[name], 1, {"qid": "q", "question": "?", "kind": "k", "answerable": False, "parts": []}, Tracer(Path(d) / f"{name}.jsonl"), None)
        assert ran == [{"system": "rule", "use_llm": False, "generate": False}, {"system": "router", "use_llm": True, "generate": False},
                       {"system": "auto", "strict": True, "generate": True}, {"system": "multi", "generate": True}], ran   # auto 는 답변 글까지 쓰고, 팀이 서버를 잃으면 멈춘다
        print("run_multi.py self-check OK")
    else:
        main()
