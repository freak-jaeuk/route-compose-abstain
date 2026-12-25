"""Query Router — 질의를 5경로로 분류. LLM few-shot + 규칙 폴백.

경로: SQL(통계 집계) · DOCUMENT(조문 서술) · GRAPH(관계·위계) · COMPOSITE(둘 이상) · ABSTAIN(범위 밖)

LLM이 있으면 few-shot으로, 없거나 실패하면 규칙으로 폴백한다(오프라인 재현성).
반환 (route, confidence). confidence가 임계값 미만이면 오케스트레이터가 거절한다.
"""

from __future__ import annotations

import math
import re

from . import llm

ROUTES = ["SQL", "DOCUMENT", "GRAPH", "COMPOSITE", "ABSTAIN"]

_SYSTEM = """너는 한국 감염병 공공데이터 질의응답의 라우터다. 데이터 소스는 셋이다.
- SQL: 질병관리청 발생통계 (연도 2015~2026 × 시도 × 감염병 × 발생건수). 수치·집계·추이·시도별 비교.
- DOCUMENT: 감염병예방법·시행령 조문 전문. 정의·신고기한·절차·요건 등 서술형.
- GRAPH: 조문 간 위임관계·급수분류 위계. "무엇이 무엇에 위임", "몇 급".
분류 규칙:
- 발생 건수·추이·통계·시도별 수치 → SQL
- 조문 내용·정의·기한·절차 설명 → DOCUMENT
- 위임/하위규정/급수분류 등 관계 → GRAPH
- 서술 설명 + 통계가 모두 필요 → COMPOSITE
- 셋 중 어디에도 근거가 없음 → ABSTAIN
JSON만 출력: {"route":"<경로>","conf":<0~1>}"""

_FEWSHOT = [
    ("2023년 시도별 수두 발생 건수", '{"route":"SQL","conf":0.95}'),
    ("제2급감염병의 신고 기한은?", '{"route":"DOCUMENT","conf":0.9}'),
    ("제42조가 시행령에 위임한 규정은?", '{"route":"GRAPH","conf":0.9}'),
    ("수두의 신고 기준을 설명하고 최근 3년 발생 추이를 보여줘", '{"route":"COMPOSITE","conf":0.85}'),
    ("코로나 백신 예약 방법 알려줘", '{"route":"ABSTAIN","conf":0.8}'),
]

# 답의 꼴은 말로 시키는 데 그치지 않고 서버가 지키게 한다(vLLM·SGLang 이 받는 response_format). 받지 않는 서버면 오류가 나고 규칙으로 폴백한다
_FORMAT = {"type": "json_schema", "json_schema": {"name": "route", "strict": True, "schema": {
    "type": "object", "properties": {"route": {"type": "string", "enum": ROUTES}, "conf": {"type": "number", "minimum": 0, "maximum": 1}},
    "required": ["route", "conf"], "additionalProperties": False}}}

# 규칙 폴백 키워드
_KW = {
    "SQL": ["발생", "건수", "추이", "통계", "시도별", "지역별", "몇 명", "몇건", "명이"],
    "DOCUMENT": ["정의", "신고 기한", "신고기한", "절차", "요건", "무엇인가", "설명", "며칠", "기준"],
    "GRAPH": ["위임", "시행령", "하위", "세부", "급", "분류", "관계"],
}


_BASE_YEAR = re.compile(r"(?:19|20)\d\d\s{0,3}년?\s{0,3}(?:도\s{0,3})?기준")   # 'YYYY년 기준'(그해 현재)의 '기준'은 문서를 묻지 않는다


def rule_route(q: str) -> tuple[str, float]:
    q = _BASE_YEAR.sub(" ", q)
    score = {r: sum(k in q for k in ks) for r, ks in _KW.items()}
    hit = {r: s for r, s in score.items() if s > 0}
    if not hit:
        return "ABSTAIN", 0.25
    if score["SQL"] and score["DOCUMENT"]:
        return "COMPOSITE", 0.6
    top = max(hit, key=hit.get)
    return top, min(0.55 + 0.15 * hit[top], 0.9)


def llm_route(q: str) -> tuple[str, float, int, int, str | None]:
    msgs = [{"role": "system", "content": _SYSTEM}]
    for u, a in _FEWSHOT:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": q})
    # 꼴을 말로만 시키고 384 토큰을 주었을 때는 gpt-oss-20b 가 개발 질문 5,433개 가운데 446개에서 생각만 하다 끊기거나 JSON 을 내지 않았다. 이러면 83개다
    res = llm.chat_json(msgs, max_tokens=1024, response_format=_FORMAT)
    j = res["json"]
    route = j.get("route", "ABSTAIN")
    if route not in ROUTES:   # 없거나 모르는 경로는 ABSTAIN(거절 쪽으로 간다, docs/TECHNICAL_OVERVIEW.md)
        route = "ABSTAIN"
    conf = j.get("conf")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):   # 없음·문자열("0.9" 도)·참거짓
        raise ValueError(f"conf 가 수가 아니다: {conf!r}")
    conf = float(conf)   # 너무 큰 정수는 OverflowError — route() 가 둘 다 잡아 규칙으로 폴백한다
    if not math.isfinite(conf):
        raise ValueError(f"conf 가 유한한 수가 아니다: {conf}")
    return route, max(0.0, min(1.0, conf)), res["tokens_in"], res["tokens_out"], res.get("model")


def route(q: str, use_llm: bool = True) -> dict:
    """반환 {route, conf, via, tokens_in, tokens_out}(via='llm' 이면 model 도). LLM 이 실패하거나 형식이 틀린 응답을
    내면(conf 가 없거나 수가 아니거나 유한하지 않거나 float 범위를 넘음 등) 규칙 폴백. route 가 없거나 모르는 값이면
    폴백하지 않고 ABSTAIN 이다."""
    if use_llm and llm.ping():
        try:
            r, c, ti, to, model = llm_route(q)
            return {"route": r, "conf": c, "via": "llm", "tokens_in": ti, "tokens_out": to, "model": model}
        except (llm.LLMError, ValueError, TypeError, ArithmeticError):
            pass  # 폴백
    r, c = rule_route(q)
    return {"route": r, "conf": c, "via": "rules", "tokens_in": 0, "tokens_out": 0}


if __name__ == "__main__":
    cases = {
        "2023년 시도별 수두 발생 건수": "SQL",
        "제2급감염병 신고 기한은 며칠인가": "DOCUMENT",
        "제8조의2가 시행령에 위임한 세부 사항": "GRAPH",
        "장티푸스 신고 기준을 설명하고 최근 3년 발생 추이": "COMPOSITE",
    }
    # 규칙 라우터 먼저 (오프라인 보장)
    for q, exp in cases.items():
        r, c = rule_route(q)
        print(f"[rule] {r:9s}({c:.2f}) exp {exp}  | {q}")
    assert rule_route("2020년 기준 최근 3년 수두 발생 추이")[0] == "SQL", "연도 뒤의 '기준'을 문서 키워드로 셌다"
    assert rule_route("수두의 신고 기준을 설명하고 2023년 발생 건수")[0] == "COMPOSITE"
    # 형식이 틀린 LLM 응답(가짜 chat_json): conf 가 없거나 수가 아니거나 너무 크면 규칙 폴백, 경로가 없거나 모르면 ABSTAIN
    from unittest import mock

    def ask(j: dict) -> tuple:
        with mock.patch.object(llm, "ping", lambda timeout=5: True), \
                mock.patch.object(llm, "chat_json", lambda *a, **k: {"json": j, "tokens_in": 1, "tokens_out": 1,
                                                                    "model": "m"}):
            r = route("2023년 시도별 수두 발생 건수")
        return r["via"], r["route"]
    for j in ({"route": "SQL"}, {"route": "SQL", "conf": None}, {"route": "SQL", "conf": True},
              {"route": "SQL", "conf": "0.9"}, {"route": "SQL", "conf": 10 ** 400}, {"route": "SQL", "conf": float("nan")}):
        assert ask(j) == ("rules", "SQL"), j
    for j, want in (({"route": "SQL", "conf": 1}, "SQL"), ({"route": "sql", "conf": 0.9}, "ABSTAIN"),
                    ({"conf": 0.9}, "ABSTAIN")):
        assert ask(j) == ("llm", want), j
    sent = []
    with mock.patch.object(llm, "chat_json", lambda m, **k: sent.append(k) or {"json": {"route": "SQL", "conf": 1}, "tokens_in": 1, "tokens_out": 1}):
        llm_route("2023년 시도별 수두 발생 건수")
    assert sent[0]["max_tokens"] == 1024 and sent[0]["response_format"]["json_schema"]["schema"]["properties"]["route"]["enum"] == ROUTES, sent
    if llm.ping():
        print("--- LLM 라우터 ---")
        for q, exp in cases.items():
            res = route(q)
            print(f"[{res['via']}] {res['route']:9s}({res['conf']:.2f}) exp {exp}  | {q}")
    print("router.py OK")
