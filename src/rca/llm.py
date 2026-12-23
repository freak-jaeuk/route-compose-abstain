"""LLM 백본 — 로컬 vLLM(gpt-oss-20b, OpenAI 호환)에 붙는다.

base_url·model 은 환경변수(RCA_LLM_BASE·RCA_LLM_MODEL)로 바꾼다. RCA_LLM_BASE 는 /v1 까지 포함한다.
API 키를 보내지 않으므로 키를 요구하는 엔드포인트에는 붙지 않는다. urllib만 쓰므로 openai SDK 의존이 없다.

gpt-oss-20b는 reasoning 모델이라 max_tokens를 넉넉히 줘야 content가 빈 채로
끊기지 않는다(reasoning에 다 쓰고 answer가 안 나오는 사고 방지).

계측: 매 호출이 (content, tokens_in, tokens_out)을 돌려줘 trace에 kind='llm'으로 남는다.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

BASE = os.environ.get("RCA_LLM_BASE", "http://localhost:30070/v1")
MODEL = os.environ.get("RCA_LLM_MODEL", "openai/gpt-oss-20b")


class LLMError(Exception):
    pass


def chat(messages: list[dict], max_tokens: int = 512, temperature: float = 0.0,
         timeout: int = 60) -> dict:
    """단일 호출. 반환 {content, tokens_in, tokens_out, model}. 실패와 형식이 틀린 응답은 LLMError.
    model 은 응답이 밝힌 모델 이름(없으면 None) — trace 에 실제로 돈 모델을 적는다."""
    body = json.dumps({"model": MODEL, "messages": messages,
                       "temperature": temperature, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(f"{BASE}/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
    except Exception as e:  # noqa: BLE001
        raise LLMError(f"LLM 호출 실패: {e}") from e
    try:   # choices 가 없거나 비었거나, message·usage 가 null 이거나, content 가 문자열이 아닌 응답
        msg = d["choices"][0]["message"]
        usage = d.get("usage") or {}
        return {"content": (msg.get("content") or "").strip(),
                "tokens_in": usage.get("prompt_tokens", 0),
                "tokens_out": usage.get("completion_tokens", 0),
                "model": d.get("model")}
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise LLMError(f"응답 형식 오류: {str(d)[:120]}") from e


def chat_json(messages: list[dict], max_tokens: int = 512, **kw) -> dict:
    """content 의 첫 `{` 부터 마지막 `}` 까지를 JSON 객체 하나로 파싱해 함께 반환(실패하면 LLMError). reasoning 모델 대비 넉넉한 토큰."""
    res = chat(messages, max_tokens=max_tokens, **kw)
    m = re.search(r"\{.*\}", res["content"], re.S)
    if not m:
        raise LLMError(f"JSON 없음: {res['content'][:120]}")
    try:
        res["json"] = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise LLMError(f"JSON 파싱 실패: {e}") from e
    return res


def ping(timeout: int = 5) -> bool:
    """서버 생존 확인. 오프라인이면 규칙 라우터로 폴백하는 데 쓴다."""
    try:
        with urllib.request.urlopen(f"{BASE}/models", timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    if not ping():
        print(f"vLLM 서버 없음({BASE}) — 스킵")
        raise SystemExit(0)
    r = chat_json([
        {"role": "system", "content": "질의를 SQL/DOCUMENT/GRAPH/COMPOSITE/ABSTAIN 중 하나로 분류. "
                                      'JSON만: {"route":"...","conf":0.0}'},
        {"role": "user", "content": "2023년 시도별 수두 발생 건수"},
    ], max_tokens=256)
    print("route:", r["json"], f"(tok {r['tokens_in']}/{r['tokens_out']})")
    assert r["json"]["route"] in {"SQL", "DOCUMENT", "GRAPH", "COMPOSITE", "ABSTAIN"}
    print("llm.py self-check OK")
