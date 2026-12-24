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
import time
import urllib.request

BASE = os.environ.get("RCA_LLM_BASE", "http://localhost:30070/v1")
MODEL = os.environ.get("RCA_LLM_MODEL", "openai/gpt-oss-20b")
_SURROGATE = re.compile(r"[\ud800-\udfff]")   # 짝 없는 서로게이트('\ud800'): UTF-8 로 쓸 수 없어 trace·응답을 쓰다 죽는다


class LLMError(Exception):
    pass


def chat(messages: list[dict], max_tokens: int = 512, temperature: float = 0.0,
         timeout: float = 60, **extra) -> dict:
    """단일 호출. 반환 {content, tokens_in, tokens_out, model}. 실패와 형식이 틀린 응답(본문에 짝 없는 서로게이트가 든
    것도)은 LLMError — 그 오류 글도 UTF-8 로 쓸 수 있다(답변 생성이 trace 에 적는다). model 은 응답이 밝힌 모델 이름
    (없거나 문자열이 아니거나 짝 없는 서로게이트가 들면 None) — trace 에 실제로 돈 모델을 적는다."""
    body = json.dumps({"model": MODEL, "messages": messages,
                       "temperature": temperature, "max_tokens": max_tokens, **extra}).encode()
    req = urllib.request.Request(f"{BASE}/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            end, buf = time.monotonic() + timeout, b""
            while part := r.read1(1 << 16):   # timeout 은 읽기 한 번의 한도다: 조금씩 끝없이 보내는 응답은 여기서 끊는다
                buf += part
                if time.monotonic() > end or len(buf) > 2_000_000:
                    raise TimeoutError("응답이 너무 늦거나 길다")
            d = json.loads(buf)
    except Exception as e:  # noqa: BLE001
        raise LLMError(f"LLM 호출 실패: {e}") from e
    try:   # choices 가 없거나 비었거나, message·usage 가 null 이거나, content 가 문자열이 아니거나, 토큰 수가 수가 아닌 응답
        msg, finish = d["choices"][0]["message"], d["choices"][0].get("finish_reason")
        usage = d.get("usage") or {}
        content, model = (msg.get("content") or "").strip(), d.get("model")
        for c in msg.get("tool_calls") or []:   # 도구 이름과 번호는 trace 와 다음 요청에 그대로 적힌다. 인자는 부르는 쪽이 읽는다
            if any(not isinstance(x, str) or _SURROGATE.search(x) for x in (c["function"].get("name") or "", c.get("id") or "", c["function"].setdefault("arguments", ""))):
                raise TypeError("도구 호출의 모양이 틀렸다")
        finish = finish if isinstance(finish, str) and not _SURROGATE.search(finish) else None
        if _SURROGATE.search(content):
            raise ValueError("본문에 짝 없는 서로게이트가 있다")
        return {"content": content, "message": msg, "finish": finish,
                "tokens_in": int(usage.get("prompt_tokens") or 0),   # null 은 0
                "tokens_out": int(usage.get("completion_tokens") or 0),
                "model": model if isinstance(model, str) and not _SURROGATE.search(model) else None}
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, ArithmeticError) as e:
        raise LLMError(f"응답 형식 오류: {repr(d)[:120]}") from e   # repr: 본문이 JSON 문자열이어도 서로게이트를 옮기지 않는다


def chat_json(messages: list[dict], max_tokens: int = 512, **kw) -> dict:
    """content 의 첫 `{` 부터 마지막 `}` 까지를 JSON 객체 하나로 파싱해 함께 반환. reasoning 모델 대비 넉넉한 토큰.
    호출 실패와 읽을 수 없는 응답은 무엇이든 LLMError 로만 낸다(부르는 쪽은 LLMError 만 잡으면 된다)."""
    res = chat(messages, max_tokens=max_tokens, **kw)
    m = re.search(r"\{.*\}", res["content"], re.S)
    if not m:
        raise LLMError(f"JSON 없음: {res['content'][:120]}")
    try:
        res["json"] = json.loads(m.group(0))
    except (ValueError, RecursionError) as e:   # 문법 오류·4300자리 넘는 정수(ValueError)·너무 깊은 중첩(RecursionError)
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
    import io
    from unittest import mock

    # 오프라인(가짜 응답): 토큰 수는 정수(null 은 0)이고, 읽을 수 없는 응답은 무엇이든 LLMError 로만 나온다
    def fake(content: str, usage: dict, model="m", body: bytes = b""):   # json.dumps 는 서로게이트를 \ud800 으로 적는다
        body = body or json.dumps({"model": model, "choices": [{"message": {"content": content}}], "usage": usage}).encode()
        return mock.patch.object(urllib.request, "urlopen", lambda req, timeout=None: io.BytesIO(body))
    with fake('{"route": "SQL"}', {"prompt_tokens": None, "completion_tokens": "2"}):
        r = chat_json([])
    assert (r["json"], r["tokens_in"], r["tokens_out"], r["model"]) == ({"route": "SQL"}, 0, 2, "m"), r
    for model in ("\ud800", ["\ud800"], 7):   # 문자열이 아니거나 UTF-8 로 쓸 수 없는 모델 이름은 None(trace 를 쓰다 죽지 않게)
        with fake('{"a": 1}', {}, model):
            assert chat_json([])["model"] is None, repr(model)
    for content, usage, *body in (('{"a": ' + "[" * 10_000 + "]" * 10_000 + "}", {}),   # 너무 깊은 중첩
                                  ('{"a": ' + "9" * 5000 + "}", {}),                    # 4300자리 넘는 정수
                                  ('{"a": 1}', {"prompt_tokens": "많음"}), ('{"a": 1}', {"prompt_tokens": float("inf")}),
                                  ("\ud800 JSON 아님", {}), ('{"a": 1} \ud800', {}),     # 본문에 짝 없는 서로게이트
                                  ("", {}, b'"\\ud800"')):                                # 응답 전체가 그런 JSON 문자열
        try:
            with fake(content, usage, "m", *body):
                chat_json([])
        except LLMError as e:
            str(e).encode("utf-8")   # 오류 글은 답변 생성이 trace 에 적는다 — 짝 없는 서로게이트를 옮기지 않는다
            continue
        raise AssertionError(f"LLMError 가 아니다: {content[:12]!r}… {usage}")
    print("llm.py 오프라인 점검 OK")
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
