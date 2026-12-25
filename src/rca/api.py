"""FastAPI 데모 — 다중 소스 질의응답 엔드포인트.

모델·DB 로드가 비싸므로 Agents를 lifespan에서 1회 로드해 재사용한다.
workers=1로 기동한다 — 워커마다 임베딩·리랭커 모델을 따로 올리지 않도록, 그리고 <저장소>/data/runs/api.jsonl 에
쓰는 프로세스가 하나이도록. 이 경로는 기동한 폴더와 무관하게 저장소 기준이다(그 폴더는 git 이 무시한다).
qid 는 api_ + 무작위 12자리 16진수라 재기동해도 같은 파일 안에서 겹치지 않는다.
trace 의 backbone 은 비워 두고, LLM 응답을 쓴 줄(라우터·답변 생성)에 응답이 밝힌 model 과 토큰 수를 적는다. 읽을 수
없는 응답(JSON 이 아님 등)은 model 없이 토큰 0 으로 남는다(라우터는 규칙 폴백 줄 — 형식이 틀린 응답도 같다, 답변
생성은 ok=false 인 llm 줄). LLM 에 닿지 못해 근거 나열로 대신한 답은 응답과 _run 줄의 degraded=true 로 표시한다.
엔드포인트는 sync def(블로킹 LLM·검색을 threadpool에서). 실행판은 RCA_ENGINE(graph 기본 = LangGraph StateGraph,
loop = 반복문 기준판, multi = LLM 감독과 담당 셋, single = LLM 에이전트 하나)이고 _run 줄의 engine 에 적힌다. multi·single 은
LLM 이 있어야 한다: 서버에 닿지 못하면 503, use_llm=false 면 422 이다(규칙판으로 조용히 바뀌지 않는다).

다른 사이트에서 보낸 요청은 받지 않는다: /query 는 Content-Type 이 application/json 인 요청만 받고(415), 브라우저가
다른 사이트라고 밝힌 요청(Sec-Fetch-Site·Origin)과 읽을 수 없는 Origin('http://[' 등)은 거부한다(403). Host 는
RCA_ALLOWED_HOSTS(쉼표로 구분, 기본 localhost,127.0.0.1)에 있어야 한다(400) — DNS 재바인딩으로 같은 출처가 된 남의
페이지를 막는다. 다른 이름으로 서버에 닿게 하려면 그 이름을 RCA_ALLOWED_HOSTS 에 넣는다. 포트 없이 호스트 이름만
적는다(Host 의 첫 ':' 앞만 비교한다). IPv6 주소로 된 호스트([::1] 등)는 이 목록으로 허용할 수 없다. 질문은 1000자까지
받는다(넘으면 422). 본문이 틀리면(짝 없는 서로게이트 '\\ud800' 이 든 질문, NaN 등) 422 이고 그 응답에 받은 값을 되돌려
쓰지 않는다.

기동:  PYTHONPATH=src uvicorn rca.api:app --port 8000 --workers 1
질의:  curl -s localhost:8000/query -H 'content-type: application/json' -d '{"question":"..."}'
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .llm import LLMError
from .orchestrator import Agents, get_engine
from .trace import Tracer

RUNS = None
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["run"] = get_engine(ENGINE)   # 실행판(RCA_ENGINE: graph 기본, loop 기준판)
    _state["agents"] = Agents()          # 모델·DB 1회 로드
    _state["n"] = 0
    yield
    _state.clear()


app = FastAPI(title="Route·Compose·Abstain", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware,
                   allowed_hosts=[h.strip() for h in os.environ.get("RCA_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
                                  if h.strip()])
TRACE = Path(__file__).resolve().parents[2] / "data/runs/api.jsonl"   # 저장소 기준(.gitignore 의 data/runs/)
ENGINE = os.environ.get("RCA_ENGINE", "graph")   # graph = LangGraph StateGraph, loop = 반복문 기준판(같은 결과), multi·single = rca.multi


def same_site_json(request: Request) -> None:
    """교차 사이트 요청 차단. Content-Type 이 JSON 이 아니면 415(브라우저는 다른 사이트에서 JSON 을 보내려면 사전 요청을
    먼저 보내야 하고, 이 서버는 그것을 허락하지 않는다). 브라우저가 다른 사이트라고 밝히면 403."""
    ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype != "application/json" and not ctype.endswith("+json"):
        raise HTTPException(415, "Content-Type: application/json 요청만 받는다")
    if request.headers.get("sec-fetch-site") not in (None, "same-origin", "none"):
        raise HTTPException(403, "다른 사이트에서 보낸 요청은 받지 않는다")
    origin = request.headers.get("origin")
    if origin:
        try:
            netloc = urlsplit(origin).netloc
        except ValueError:   # 읽을 수 없는 Origin('http://[' 등)은 다른 출처로 친다(500 이 아니라 403)
            netloc = None
        if netloc != request.headers.get("host"):
            raise HTTPException(403, "다른 출처(Origin)에서 보낸 요청은 받지 않는다")


@app.exception_handler(RequestValidationError)
async def invalid_body(request: Request, exc: RequestValidationError) -> JSONResponse:
    """본문이 틀리면 422. FastAPI 기본 처리기와 같되 받은 값(input)을 되돌려 쓰지 않는다 — 기본 처리기는 그 값을 응답
    JSON 에 다시 쓰다가 짝 없는 서로게이트('\\ud800', pydantic 이 이미 거절한 질문)나 NaN 에서 응답을 만들지 못해 500 을 냈다."""
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors(), exclude={"input"})})


@app.exception_handler(LLMError)
async def no_llm(request: Request, exc: LLMError) -> JSONResponse:
    """multi·single 에서만 온다. graph·loop 는 LLM 이 없으면 규칙 라우팅과 근거 나열로 대신한다."""
    return JSONResponse(status_code=503, content={"detail": "LLM 서버에 닿지 않는다"})


class Q(BaseModel):
    question: str = Field(max_length=1000)   # 긴 입력으로 정규식·질문 분리가 오래 돌며 서버를 붙잡지 않게(넘으면 422)
    use_llm: bool = True


@app.post("/query", dependencies=[Depends(same_site_json)])
def query(q: Q) -> dict:
    if ENGINE in ("multi", "single") and not q.use_llm:
        raise HTTPException(422, f"실행판 {ENGINE} 은 LLM 이 있어야 한다(use_llm=false 를 받지 않는다)")
    _state["n"] += 1   # /health 의 요청 수일 뿐 — qid 는 재기동해도 겹치지 않게 따로 만든다
    qid = f"api_{uuid.uuid4().hex[:12]}"
    # 요청당 Tracer 인스턴스 → 동시 요청의 step 번호가 섞이지 않는다(단일 writer 계약).
    tr = Tracer(TRACE, run_id="api", system="proposed", backbone=None)   # 모델은 LLM 이 돈 줄에 적힌다
    t0 = time.perf_counter()
    with tr.query(qid) as summ:
        st = _state["run"](q.question, qid, tr, _state["agents"], use_llm=q.use_llm)
        summ.update(verdict=st.verdict, answer_confidence=st.answer_confidence,
                    abstain_reason=st.abstain_reason, cited=st.cited, degraded=st.degraded, engine=ENGINE)
    return {
        "question": q.question,
        "route": st.route_pred, "route_conf": st.route_conf,
        "verdict": st.verdict,
        "degraded": st.degraded,
        "answer": st.answer,
        "abstain_reason": st.abstain_reason,
        "confidence": st.answer_confidence,
        "cited": st.cited,
        "evidence": [{"type": e["source_type"], "source": e.get("article_no") or e["source_id"]}
                     for e in st.evidence],
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        "disclaimer": "본 응답은 의료·법률 자문이 아니며 공개 통계·법령에 근거한 참고용입니다.",
    }


@app.get("/health")
def health() -> dict:
    return {"ok": True, "requests": _state.get("n", 0)}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _HTML


_HTML = """<!doctype html><html lang=ko><meta charset=utf-8>
<title>Route·Compose·Abstain — 감염병 QA</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}
 h1{font-size:1.3rem} .sub{color:#666;font-size:.9rem;margin-top:-.5rem}
 input{width:100%;padding:.7rem;font-size:1rem;border:1px solid #ccc;border-radius:6px}
 button{margin-top:.5rem;padding:.6rem 1.2rem;font-size:1rem;border:0;border-radius:6px;background:#2563eb;color:#fff;cursor:pointer}
 .ex{margin:.6rem 0;font-size:.85rem} .ex a{color:#2563eb;cursor:pointer;margin-right:.8rem}
 #out{margin-top:1.2rem} .card{border:1px solid #e5e5e5;border-radius:8px;padding:1rem;margin-top:.8rem}
 .tag{display:inline-block;font-size:.75rem;padding:.15rem .5rem;border-radius:4px;background:#eef;color:#224;margin-right:.4rem}
 .abstain{background:#fee;color:#822} .answer{white-space:pre-wrap;line-height:1.5}
 .meta{color:#888;font-size:.8rem;margin-top:.6rem} .disc{color:#999;font-size:.75rem;margin-top:1rem}
</style>
<h1>Route · Compose · Abstain</h1>
<p class=sub>질의를 SQL·법령문서·지식그래프 중 필요한 경로로 라우팅하고, 근거가 없으면 답하지 않습니다.</p>
<input id=q maxlength=1000 placeholder="예: 2023년 시도별 수두 발생 건수" onkeydown="if(event.key=='Enter')go()">
<button onclick=go()>질의</button>
<div class=ex>예시:
 <a onclick="fill('2023년 시도별 수두 발생 건수')">통계(SQL)</a>
 <a onclick="fill('제2급감염병의 신고 기한은?')">조문(문서)</a>
 <a onclick="fill('제8조의2가 시행령에 위임한 세부 사항은?')">위임관계(그래프)</a>
 <a onclick="fill('김철수 확진 여부 알려줘')">거절(PII)</a>
</div>
<div id=out></div>
<script>
function fill(t){document.getElementById('q').value=t;go()}
async function go(){
 const q=document.getElementById('q').value.trim(); if(!q)return;
 const out=document.getElementById('out'); out.innerHTML='<p>조회 중…</p>';
 try{
  const r=await fetch('/query',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({question:q})});
  const d=await r.json();
  if(!r.ok)throw typeof d.detail==='string'?d.detail:'HTTP '+r.status;
  const ab=d.verdict!=='ANSWER';
  out.innerHTML=`<div class=card>
   <span class="tag ${ab?'abstain':''}">${d.verdict}</span>
   <span class=tag>route: ${d.route} (${(d.route_conf||0).toFixed(2)})</span>
   ${d.degraded?`<span class="tag abstain">LLM 없음: 근거만 나열</span>`:''}
   ${d.abstain_reason?`<span class="tag abstain">${d.abstain_reason}</span>`:''}
   <div class=answer style="margin-top:.6rem">${(d.answer||'근거가 부족하여 답변하지 않습니다.').replace(/</g,'&lt;')}</div>
   <div class=meta>근거: ${[...new Set((d.evidence||[]).map(e=>e.type+':'+e.source))].join(', ')||'—'} · ${d.elapsed_ms}ms</div>
   <div class=disc>${d.disclaimer}</div>
  </div>`;
 }catch(e){out.innerHTML='<p>오류: '+e+'</p>'}
}
</script></html>"""


if __name__ == "__main__":   # PYTHONPATH=src python -m rca.api — 모델·GPU·네트워크 없이 돈다
    import json
    import tempfile
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from fastapi.testclient import TestClient

    from . import llm, router
    from .orchestrator import _generate
    from .state import RunState

    assert TRACE == Path(__file__).resolve().parents[2] / "data" / "runs" / "api.jsonl", "trace 경로가 저장소 기준이 아니다"
    replies: list = []   # 가짜 LLM 이 차례로 낼 응답 본문(dict 는 JSON 으로, str 은 그대로)

    class FakeLLM(BaseHTTPRequestHandler):   # 127.0.0.1 의 OpenAI 호환 흉내 — 모델을 돌리지 않는다
        def _send(self, body: bytes) -> None:
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(b'{"data": []}')

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            r = replies.pop(0)
            self._send((r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)).encode())

        def log_message(self, *a):
            pass

    def reply(content: str, **extra) -> dict:
        return {"model": "fake-1", "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2}, **extra}

    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    llm.BASE = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)   # 기동한 폴더 아래에는 아무것도 만들지 않는다(trace 는 저장소 기준 경로에 쓴다)
        # 라우터: 형식이 틀린 응답은 예외가 아니라 규칙 폴백, 정상 응답은 모델 이름을 돌려준다
        for bad in (reply('{"route": "SQL", "conf": "high"}'), reply('{"route": "SQL", "conf": null}'),
                    reply('{"route": "SQL", "conf": "nan"}'), {"model": "x"}, {"choices": []},
                    {"choices": [{"message": None}]}, reply("라우팅 불가")):
            replies.append(bad)
            assert router.route("2023년 시도별 수두 발생 건수")["via"] == "rules", bad
        replies.append(reply('{"route": "SQL", "conf": 0.9}', usage=None))
        r = router.route("2023년 시도별 수두 발생 건수")
        assert (r["via"], r["route"], r["model"], r["tokens_in"]) == ("llm", "SQL", "fake-1", 0), r
        replies.append(json.dumps(reply('{"route": "SQL", "conf": 0.9}', model="\ud800")))   # trace(UTF-8)에 쓸 수 없는 이름
        r = router.route("2023년 시도별 수두 발생 건수")
        assert (r["via"], r["route"], r["model"]) == ("llm", "SQL", None), r

        # 답변 생성: 형식이 틀린 응답은 근거 나열(degraded)로, 'false' 문자열은 거짓으로 읽는다
        def gen(*rs) -> tuple:
            replies.extend(rs)
            st = RunState(run_id="t", qid="q", question="신고 기한은?", system="proposed")
            st.evidence.append({"source_type": "document", "source_id": "idc:11", "text": "24시간 이내",
                                "article_no": "제11조"})   # run_query 처럼 dict 를 덧붙인다
            tr = Tracer(Path(d) / "gen.jsonl", system="proposed")
            with tr.query("q"):
                ans, conf = _generate(st, tr)
            return ans, conf, st.degraded
        for bad in (reply("JSON 아님"), reply('{"answer": ["a"], "confidence": 0.9}'),
                    reply('{"answer": "a", "confidence": "high"}'), reply('{"answer": "a", "confidence": 7}'),
                    reply('{"answer": "", "confidence": 0.9}'), {"choices": [{"message": None}]}):
            ans, conf, deg = gen(bad)
            assert deg and ans.startswith("근거:") and conf == 0.5, (bad, ans, conf)
        assert gen(reply('{"answer": "a", "supported": "false", "confidence": 0.9}')) == ("a", 0.1, False)
        assert gen(reply('{"answer": "a", "supported": true, "confidence": 0.8}')) == ("a", 0.8, False)
        lines = [json.loads(x) for x in (Path(d) / "gen.jsonl").read_text(encoding="utf-8").split("\n") if x]
        assert lines[-2]["model"] == "fake-1", lines[-2]
        # 짝 없는 서로게이트가 든 model 은 None 으로 적는다: trace 를 쓰다 죽어 멀쩡한 답이 근거 나열로 바뀌지 않는다
        assert gen(json.dumps(reply('{"answer": "a", "supported": true, "confidence": 0.8}', model="\ud800"))) \
            == ("a", 0.8, False)
        assert any(x.get("kind") == "fallback" for x in lines), "근거 나열로 대신한 답을 trace 에 적지 않았다"

        # API: 모델 로드 없이(가짜 Agents) 진짜 run_query 를 문서 경로로 돌린다
        class FakeDocs:
            def search(self, q, k=5, min_score=0.0):
                return [{"source_id": "idc:11", "text": "24시간 이내에 신고", "article_no": "제11조"}]

        class FakeAgents:
            def __init__(self):
                self.docs = FakeDocs()

        globals()["Agents"] = FakeAgents
        TRACE = Path(d) / "repo" / "data" / "runs" / "api.jsonl"   # 시험 중에는 저장소 대신 임시 폴더에 쓴다
        srv.shutdown()   # LLM 이 없을 때: 근거 나열 답을 degraded 로 표시한다
        llm.BASE = "http://127.0.0.1:9/v1"
        body = {"question": "제2급감염병의 신고 기한은 며칠 이내인가"}
        qids = []
        for _ in range(2):   # 재기동해도 qid 가 겹치지 않는다
            with TestClient(app, base_url="http://localhost") as c:
                for _ in range(2):
                    res = c.post("/query", json=body)
                    assert res.status_code == 200 and res.json()["degraded"] is True, res.text
                assert c.post("/query", content=json.dumps(body)).status_code == 415, "Content-Type 없는 요청을 받았다"
                assert c.post("/query", content=json.dumps(body),
                              headers={"content-type": "text/plain"}).status_code in (415, 422)
                assert c.post("/query", content=json.dumps(body).encode(),
                              headers={"content-type": "application/json; charset=utf-8"}).status_code == 200
                for h in ({"sec-fetch-site": "cross-site"}, {"origin": "https://evil.example"},
                          {"origin": "http://["}, {"origin": "http://localhost]"}):   # 뒤의 둘은 urlsplit 이 읽지 못한다
                    assert c.post("/query", json=body, headers=h).status_code == 403, f"교차 사이트 요청을 받았다: {h}"
                assert c.post("/query", json=body, headers={"origin": "http://localhost"}).status_code == 200
                assert c.post("/query", json=body, headers={"host": "evil.example"}).status_code == 400, "남의 Host 를 받았다"
                long_q = {"question": "123456" + " " * 40_000 + "x"}   # 돌리면 정규식이 몇 초씩 붙잡던 입력
                assert c.post("/query", json=long_q).status_code == 422, "1000자 넘는 질문을 받았다"
                for bad in (b'{"question": "\\ud800 x"}', b'{"question": NaN}'):   # 되돌려 쓰면 응답을 못 만들던(500) 값
                    res = c.post("/query", content=bad, headers={"content-type": "application/json"})
                    assert res.status_code == 422 and "input" not in res.json()["detail"][0], (bad, res.status_code)
        runs = [json.loads(x) for x in TRACE.read_text(encoding="utf-8").split("\n") if x]
        done = [x for x in runs if x["tool"] == "_run"]
        assert len({x["qid"] for x in done}) == len(done) == 8, [x["qid"] for x in done]   # 받은 요청 4개 × 기동 2번
        assert all(x["degraded"] is True and x["backbone"] is None for x in done), done[0]
        assert not any(Path(d).glob("data")), "기동한 폴더 아래에 trace 를 만들었다"

        # 에이전트 판: LLM 이 없으면 503(규칙판으로 바뀌지 않는다), use_llm=false 는 422
        def dead(*a, **kw):
            raise LLMError("닿지 않는다")
        ENGINE, get_engine = "multi", lambda name: dead
        with TestClient(app, base_url="http://localhost") as c:
            assert c.post("/query", json=body).status_code == 503
            assert c.post("/query", json={**body, "use_llm": False}).status_code == 422
        os.chdir("/")
    print("api.py self-check OK")
