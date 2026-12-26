"""LangGraph StateGraph 판 run_query — 같은 서명, 같은 결과, 같은 trace.

orchestrator.run_query(반복문 판, 기준)를 노드 그래프로 옮긴 것이다. 거절 게이트는 LLM 에 맡기지 않고 결정적 코드
노드로 둔다. 노드:
    privacy_gate → router → sql·document·graph(경로 다리, 계획 순서대로; COMPOSITE = document 다음 sql)
                 → evidence_gate → compose,   어느 게이트든 막거나 답을 쓴 뒤의 판정(orchestrator._generate)이 거절하면 → abstain
다리 노드는 다리를 시작하기 전에 180초 시간 한도를 확인하고, 그 다리의 켜진 거절 사유가 나오면 바로 abstain 으로 간다.
다리·라우터·답변 생성의 몸통은 orchestrator 의 함수(_leg·route·_generate)를 그대로 쓴다. 그래서 두 판이 같은
도구를 같은 순서로 부르고 같은 trace 줄을 쓴다. Tracer·도구·켜진 거절 사유는 config["configurable"] 로 들어오므로
게이트 조합(Shapley 의 32조건)마다 다시 컴파일하지 않는다.

recursion_limit 은 예산이 아니다: LangGraph 가 한 실행에서 거치는 단계 수의 안전망이고(가장 긴 경로가 7단계),
넘으면 사유 코드가 아니라 예외로 멈춘다. 예산은 run_query 와 같이 다리 앞의 180초 확인 하나뿐이다.

그림(오프라인, 텍스트):  PYTHONPATH=src python -c "from rca.workflow import APP; print(APP.get_graph().draw_mermaid())"
"""

from __future__ import annotations

import time
from typing import TypedDict

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.context import tracing_v2_callback_var
from langgraph.graph import END, START, StateGraph

from . import orchestrator as O
from .state import Budget, RunState
from .tools import sql as sql_tool

_TOOL = {"SQL": "query_structured_data", "DOCUMENT": "retrieve_documents", "GRAPH": "query_knowledge_graph"}
RECURSION_LIMIT = 25


class S(TypedDict, total=False):
    st: RunState
    i: int          # st.plan 에서 다음에 돌 다리의 번호
    stop: tuple     # 막은 게이트가 정한 (거절 사유, answer_confidence)


def privacy_gate(s: S, config) -> dict:
    """라우팅보다 앞의 개인정보 게이트(run_query 0단계)."""
    try:
        sql_tool.guard_pii(s["st"].question, O.safe_terms(config["configurable"]["agents"]))
    except sql_tool.SqlError as e:
        if e.reason in config["configurable"]["on"]:
            return {"stop": (e.reason, 0.02)}
    return {}


def route(s: S, config) -> dict:
    """라우팅 + 라우터 신뢰도 게이트 + 계획(run_query 1·2단계)."""
    c, st = config["configurable"], s["st"]
    with c["tr"].step("route", {"q": st.question}, kind="llm") as rec:
        r = O.route(st.question, c["agents"], c["use_llm"])
        rec["kind"] = "llm" if r["via"] == "llm" else r["via"]
        rec["output"] = {k: r[k] for k in ("route", "conf", "via", "said") if k in r}
        rec["tokens_in"], rec["tokens_out"] = r["tokens_in"], r["tokens_out"]
        if r["via"] == "llm":
            rec["model"] = r.get("model")
    st.route_pred, st.route_conf, st.abstain_detail = r["route"], r["conf"], r["why"]
    if st.route_pred == "ABSTAIN":
        if "LOW_ROUTER_CONFIDENCE" in c["on"]:
            return {"st": st, "stop": ("LOW_ROUTER_CONFIDENCE", r["conf"])}
        st.route_pred = "DOCUMENT"   # 트리거 꺼짐: 문서 경로로 보낸다(뒤의 관문은 그대로 적용된다)
    if "LOW_ROUTER_CONFIDENCE" in c["on"] and st.route_conf < c["threshold"]:
        return {"st": st, "stop": ("LOW_ROUTER_CONFIDENCE", st.route_conf)}
    st.plan = O.COMPOSITE_PLAN.get(st.route_pred, [st.route_pred])
    return {"st": st, "i": 0}


def leg(s: S, config) -> dict:
    """계획의 다리 하나(run_query 3단계의 한 바퀴): 시간 한도 → 도구 → 켜진 실패 사유면 거절."""
    c, st, i = config["configurable"], s["st"], s["i"]
    elapsed = int((time.perf_counter() - c["t0"]) * 1000)
    if st.budget.exhausted(st.steps, elapsed, next_tool=_TOOL[st.plan[i]]):
        if "BUDGET_EXCEEDED" in c["on"]:
            return {"stop": ("BUDGET_EXCEEDED", 0.1)}
        return {"i": len(st.plan)}   # 트리거 꺼짐: 남은 다리를 건너뛰고 근거 게이트로 간다
    reason = O._leg(st, c["tr"], c["agents"], st.plan[i])
    if reason and reason in c["on"]:
        return {"st": st, "stop": (reason, 0.1)}
    return {"st": st, "i": i + 1}


def evidence_gate(s: S, config) -> dict:
    st = s["st"]
    if not {x.lower() for x in st.plan} <= {e["source_type"] for e in st.evidence} and "INSUFFICIENT_EVIDENCE" in config["configurable"]["on"]:
        return {"stop": ("INSUFFICIENT_EVIDENCE", 0.1)}
    return {}


def compose(s: S, config) -> dict:
    c, st = config["configurable"], s["st"]
    if not c["generate"]:   # 답변 텍스트 없이 verdict·confidence 만(confidence = 근거 수 기반, AURC 용 연속 점수)
        st.verdict, st.answer_confidence = "ANSWER", min(0.9, 0.5 + 0.1 * len(st.evidence))
    else:
        answer, conf = O._generate(st, c["tr"])
        if conf <= 0.1 and "INSUFFICIENT_EVIDENCE" in c["on"]:   # 근거로는 답할 수 없다(_generate)
            return {"st": st, "stop": ("INSUFFICIENT_EVIDENCE", 0.1)}
        st.verdict, st.answer, st.answer_confidence = "ANSWER", answer, conf
    return {"st": st}


def abstain(s: S, config) -> dict:
    st = s["st"]
    st.verdict, (st.abstain_reason, st.answer_confidence) = "ABSTAIN", s["stop"]
    return {"st": st}


def _next(s: S) -> str:
    if s.get("stop"):
        return "abstain"
    st, i = s["st"], s["i"]
    return st.plan[i].lower() if i < len(st.plan) else "evidence_gate"


def build():
    g = StateGraph(S)
    for name, fn in [("privacy_gate", privacy_gate), ("router", route), ("sql", leg), ("document", leg),
                     ("graph", leg), ("evidence_gate", evidence_gate), ("compose", compose), ("abstain", abstain)]:
        g.add_node(name, fn)
    g.add_edge(START, "privacy_gate")
    g.add_conditional_edges("privacy_gate", lambda s: "abstain" if s.get("stop") else "router", ["abstain", "router"])
    # 갈 수 있는 곳만 적는다(그림이 실제 경로대로 그려진다). 계획은 한 다리거나 COMPOSITE = document → sql 뿐이다
    # (orchestrator.COMPOSITE_PLAN). 계획을 바꾸면 여기도 바꿔야 한다 — 적지 않은 곳으로 가면 실행이 멈춘다
    paths = {"router": ["abstain", "sql", "document", "graph"], "document": ["abstain", "sql", "evidence_gate"],
             "sql": ["abstain", "evidence_gate"], "graph": ["abstain", "evidence_gate"]}
    for name, dests in paths.items():
        g.add_conditional_edges(name, _next, dests)
    g.add_conditional_edges("evidence_gate", lambda s: "abstain" if s.get("stop") else "compose", ["abstain", "compose"])
    g.add_conditional_edges("compose", lambda s: "abstain" if s.get("stop") else END, ["abstain", END])
    g.add_edge("abstain", END)
    return g.compile()


APP = build()


def run_query_graph(question: str, qid: str, tr, agents, system: str = "proposed", threshold: float = 0.5,
                    abstention: bool = True, use_llm: bool = True, generate: bool = True,
                    abstain_on: frozenset[str] | None = None) -> RunState:
    """orchestrator.run_query 와 같은 서명·반환값. tr.query(qid) 컨텍스트 안에서 부른다.
    반복문 판처럼 질문과 상태를 밖으로 보내지 않는다: 환경 변수(LANGSMITH_TRACING·LANGCHAIN_TRACING_V2·
    LANGCHAIN_TRACING 등)가 무엇이든 LangSmith 같은 추적 서버에 아무것도 보내지 않는다."""
    on = (O.ALL_TRIGGERS if abstention else frozenset()) if abstain_on is None else abstain_on
    st = RunState(run_id=tr.run_fields.get("run_id", "?"), qid=qid, question=question, system=system,
                  budget=Budget(deadline_ms=180_000))
    cfg = {"recursion_limit": RECURSION_LIMIT,
           "configurable": {"tr": tr, "agents": agents, "on": on, "use_llm": use_llm, "generate": generate,
                            "threshold": threshold, "t0": time.perf_counter()}}
    # langchain_core 는 이 자리에 추적기가 있으면 환경 변수로 LangSmith 추적기를 만들지 않는다. 아무 일도 않는 처리기를
    # 둔다(langsmith.tracing_context(enabled=False) 만으로는 LANGCHAIN_TRACING 이 켜져 있을 때 RuntimeError 로 멈춘다)
    tok = tracing_v2_callback_var.set(BaseCallbackHandler())
    try:
        return APP.invoke({"st": st}, cfg)["st"]
    finally:
        tracing_v2_callback_var.reset(tok)


ENGINES = {"loop": O.run_query, "graph": run_query_graph}


if __name__ == "__main__":   # PYTHONPATH=src python -m rca.workflow — 저장소·모델·LLM 없이 돈다
    import itertools
    import json
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace
    from unittest import mock

    from . import router
    from .tools.statute import Look
    from .trace import Tracer

    # 다리·라우터·개인정보·시간 한도·답변 생성을 각본대로 흉내 내고, 두 판이 같은 RunState 와 같은 trace 를 내는지 본다.
    # 각본: (라우터 경로, 라우터 신뢰도, 개인정보 질의?, {다리: 거절 사유 또는 None(근거 1개)}, 시간 한도에 걸리는 다리 번호)
    SCRIPTS = []
    for route_, conf in [("SQL", 0.9), ("DOCUMENT", 0.7), ("GRAPH", 0.7), ("COMPOSITE", 0.6), ("ABSTAIN", 0.25),
                         ("SQL", 0.4)]:
        legs = O.COMPOSITE_PLAN.get(route_, [route_]) if route_ != "ABSTAIN" else ["DOCUMENT"]
        outcomes = [None, "INSUFFICIENT_EVIDENCE", "OUT_OF_SCHEMA", "GRAPH_PATH_NOT_FOUND", "SQL_EXECUTION_FAILURE", "EMPTY"]
        for res in itertools.product(outcomes, repeat=len(legs)):
            for late in (None, 0, 1):
                if late is not None and late >= len(legs):
                    continue
                SCRIPTS.append((route_, conf, False, dict(zip(legs, res)), late))
        SCRIPTS.append((route_, conf, True, {leg_: None for leg_ in legs}, None))
    ON_SETS = [O.ALL_TRIGGERS, frozenset()] + [O.ALL_TRIGGERS - {t} for t in sorted(O.ALL_TRIGGERS)] + [
        frozenset({"INSUFFICIENT_EVIDENCE", "SQL_EXECUTION_FAILURE", "SOURCE_CONFLICT", "BUDGET_EXCEEDED"})]   # 마지막은 근거 부족만 남긴 평가 조건(g5_E)

    def run(fn, script, on, generate, d, agents=None) -> tuple:
        route_, conf, pii, results, late = script
        calls = {"n": 0}

        def fake_leg(st, tr, agents, leg_):
            with tr.step(_TOOL[leg_], {"leg": leg_}, kind="tool") as rec:
                rec["output"] = {"script": results[leg_]}
            if results[leg_] == "EMPTY":   # 근거 없이 끝난 다리(거절 사유도 없음)
                return None
            if results[leg_] is None:
                st.evidence.append({"source_type": leg_.lower(), "source_id": f"{leg_}#1", "text": "t"})
                st.cited.append(f"{leg_}#1")
            else:
                st.abstain_detail = f"{leg_}: {results[leg_]}"
            return results[leg_]

        def fake_exhausted(self, steps, elapsed_ms, next_tool=None):
            calls["n"] += 1
            return late is not None and calls["n"] == late + 1

        def fake_pii(q, safe_terms=()):
            if pii:
                raise sql_tool.SqlError("PRIVACY_RESTRICTED", "x")

        tr = Tracer(Path(d) / f"{fn.__name__}.jsonl", run_id="selfcheck", system="s")
        with mock.patch.object(O, "_leg", fake_leg), mock.patch.object(Budget, "exhausted", fake_exhausted), \
                mock.patch.object(sql_tool, "guard_pii", fake_pii), \
                mock.patch.object(router, "route", lambda q, use_llm=True: {
                    "route": route_, "conf": conf, "via": "rules", "tokens_in": 0, "tokens_out": 0}), \
                mock.patch.object(O.llm, "ping", lambda timeout=5: False):
            with tr.query("q1") as summ:
                st = fn("질문", "q1", tr, agents=agents, abstain_on=on, use_llm=False, generate=generate)
                summ.update(verdict=st.verdict, abstain_reason=st.abstain_reason, cited=st.cited)
        rows = [{k: v for k, v in json.loads(x).items() if k not in ("latency_ms", "elapsed_ms")}
                for x in tr.path.read_text(encoding="utf-8").split("\n") if x]
        tr.path.unlink()
        return {k: v for k, v in st.__dict__.items() if k != "budget"}, rows   # evidence 는 dict 로 덧붙는다(model_dump 는 경고)

    # 추적 서버: LangSmith 환경 변수가 켜져 있어도(옛 LANGCHAIN_TRACING 포함) run_query_graph 는 아무것도 보내지 않고
    # 멈추지도 않는다. 127.0.0.1 의 기록기를 추적 서버로 두고 한 질문을 돌린 뒤, 보낼 것을 다 보낼 때까지 기다린다
    import os
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from langchain_core.tracers.langchain import wait_for_all_tracers

    seen: list = []

    class Recorder(BaseHTTPRequestHandler):
        def _rec(self):
            seen.append((self.command, self.path))
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")
        do_GET = do_POST = do_PATCH = _rec

        def log_message(self, *a):
            pass

    rec_srv = HTTPServer(("127.0.0.1", 0), Recorder)
    threading.Thread(target=rec_srv.serve_forever, daemon=True).start()
    env = {"LANGSMITH_TRACING": "true", "LANGCHAIN_TRACING": "true", "LANGSMITH_API_KEY": "x",
           "LANGSMITH_ENDPOINT": f"http://127.0.0.1:{rec_srv.server_port}"}
    os.environ.update(env)
    try:
        with tempfile.TemporaryDirectory() as d:
            run(run_query_graph, SCRIPTS[0], O.ALL_TRIGGERS, True, d)
        wait_for_all_tracers()
    finally:
        for k in env:
            os.environ.pop(k)
        rec_srv.shutdown()
    assert not seen, f"추적 서버로 보냈다: {seen}"

    # 두 판이 같은 것만으로는 둘이 함께 틀린 것을 모르므로 뜻도 본다: ① 두 부분 질문은 부분마다 따로 물어 다 답할 때만 답한다
    # ② 근거 부족 장치가 켜져 있으면 답에 계획한 경로의 근거가 다 있다 ③ 장치를 모두 끄면 늘 답한다
    n, alone = 0, {}   # alone = (경로, 결과, 장치) → 그 부분만 물었을 때 답했나
    with tempfile.TemporaryDirectory() as d:
        for script in SCRIPTS:
            route_, conf, pii, results, late = script
            for on in ON_SETS:
                for generate in (False, True):
                    a, b = run(O.run_query, script, on, generate, d), run(run_query_graph, script, on, generate, d)
                    assert a == b, f"두 판이 다르다: {script}, on={sorted(on)}, generate={generate}\n{a}\n{b}"
                    n += 1
                    st, said = a[0], a[0]["verdict"] == "ANSWER"
                    if route_ in results and conf > 0.5 and not pii and late is None:
                        alone[route_, results[route_], on] = said
                    if route_ == "COMPOSITE" and not pii and late is None:
                        assert said == all(alone[x, r, on] for x, r in results.items()), f"① 부분마다의 판정과 다르다: {script}, on={sorted(on)}"
                    if said and "INSUFFICIENT_EVIDENCE" in on:
                        assert {e["source_type"] for e in st["evidence"]} == {x.lower() for x in st["plan"]}, f"② 한 경로만으로 답했다: {script}, on={sorted(on)}"
                    assert on or said, f"③ 장치를 모두 껐는데 거절했다: {script}"
        # 번호로 물은 질문을 문서로 보내는 것(orchestrator.route)도 두 판이 같다
        for look, script, want in ((Look("이 법에 없는 조문: 제112조"), ("ABSTAIN", 0.25, False, {}, None), ("ABSTAIN", "ABSTAIN", "LOW_ROUTER_CONFIDENCE")), (Look(exact=True), ("ABSTAIN", 0.25, False, {"DOCUMENT": None}, None), ("DOCUMENT", "ANSWER", None)), (Look(exact=True), ("DOCUMENT", 0.4, False, {"DOCUMENT": None}, None), ("DOCUMENT", "ANSWER", None)),
                                   (Look(lead=((0,),)), ("ABSTAIN", 0.25, False, {"DOCUMENT": None}, None), ("DOCUMENT", "ANSWER", None)), (Look(lead=((0,),), mixed=True), ("ABSTAIN", 0.25, False, {"DOCUMENT": None}, None), ("ABSTAIN", "ABSTAIN", "LOW_ROUTER_CONFIDENCE"))):
            law = SimpleNamespace(docs=SimpleNamespace(look=lambda q: look))
            a, b = (run(fn, script, O.ALL_TRIGGERS, False, d, law) for fn in ENGINES.values())
            assert a == b and (a[0]["route_pred"], a[0]["verdict"], a[0]["abstain_reason"]) == want and a[0]["abstain_detail"] == look.why, (look, a, b)
        # 답을 쓰는 LLM 이 근거로는 답할 수 없다고 하면 두 판 모두 거절하고 그 글은 어디에도 싣지 않는다. 그 장치를 끄면 그 글이 답이다
        with mock.patch.object(O, "_generate", lambda st, tr: ("근거에 없다", 0.1)):
            for on, want in ((O.ALL_TRIGGERS, ("ABSTAIN", "INSUFFICIENT_EVIDENCE", None, None)), (O.ALL_TRIGGERS - {"INSUFFICIENT_EVIDENCE"}, ("ANSWER", None, None, "근거에 없다"))):
                a, b = (run(fn, ("SQL", 0.9, False, {"SQL": None}, None), on, True, d) for fn in ENGINES.values())
                assert a == b and tuple(a[0][k] for k in ("verdict", "abstain_reason", "abstain_detail", "answer")) == want, (on, a, b)
    assert "privacy_gate" in APP.get_graph().draw_mermaid()
    print(f"workflow.py self-check OK — 각본 {len(SCRIPTS)}개 × 거절 조합 {len(ON_SETS)} × 생성 2 = {n}회 같음")
