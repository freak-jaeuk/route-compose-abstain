"""vLLM 과 SGLang 응답 속도 비교. 같은 모델, 같은 GPU, 같은 프롬프트로 두 서버를 재고 정확도가 유지되는지도 함께 본다.

프롬프트는 RCA 가 실제로 LLM 에 보내는 두 가지를 그대로 쓴다.
- route  : 라우터의 few-shot 프롬프트(60문항, max_tokens 1024, 답의 꼴을 강제하는 response_format 도 그대로 보낸다)
- answer : 근거를 붙인 답변 생성 프롬프트(proposed 조건에서 답변한 문항, max_tokens 2000)

용례 (저장소 루트에서):
  1) 프롬프트 저장(LLM 서버 필요 없음)
     PYTHONPATH=src python eval/bench_llm_backend.py prompts --out eval/out/bench/prompts.jsonl
  2) 서버를 하나씩 띄워 측정
     python eval/bench_llm_backend.py run --label vllm   --base http://localhost:30070/v1 \\
         --prompts eval/out/bench/prompts.jsonl --out eval/out/bench/vllm.json   --note "vllm 버전, GPU, 실행 옵션"
     python eval/bench_llm_backend.py run --label sglang --base http://localhost:30000/v1 \\
         --prompts eval/out/bench/prompts.jsonl --out eval/out/bench/sglang.json --note "sglang 버전, GPU, 실행 옵션"
  3) 비교 (앞에 적은 쪽이 기준)
     python eval/bench_llm_backend.py compare eval/out/bench/sglang.json eval/out/bench/vllm.json

지표: ttft(첫 토큰, 추론 토큰 포함), ttfa(첫 답변 글자), e2e(전체 시간), 출력 토큰 수, 초당 출력 토큰.
품질: JSON 으로 읽힌 비율, 토큰 한도에 잘린 비율, 라우팅 정답률.

캐시: 두 서버 모두 앞부분이 같은 프롬프트를 캐시한다. 같은 문항을 되풀이하면 두 번째부터 빨라져 측정이 부풀므로
마지막 사용자 메시지 앞에 회차마다 다른 요청 번호를 붙인다. system 과 few-shot 은 실제 서비스처럼 캐시된다.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics as stats
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_TOKENS = {"route": 1024, "answer": 2000}   # router.llm_route, orchestrator._generate 와 같은 값
METRICS = ("ttft", "ttfa", "e2e")


# ── 1) 프롬프트 저장 ─────────────────────────────────────────
def cmd_prompts(a: argparse.Namespace) -> None:
    """파이프라인을 규칙 라우터로 돌리면서 llm.chat_json 이 받는 messages 를 가로챈다. 문구를 베껴 적지 않으므로
    라우터나 답변 프롬프트가 바뀌어도 다시 저장하면 된다."""
    import tempfile
    from unittest import mock

    sys.path.insert(0, str(ROOT / "src"))
    from rca import llm, router
    from rca.orchestrator import Agents, get_engine
    from rca.trace import Tracer

    gold = [json.loads(l) for l in Path(a.gold).read_text(encoding="utf-8").split("\n") if l.strip()]
    rows, seen = [], []

    def capture(reply: dict):
        def fake(messages, max_tokens=512, **kw):
            seen.append((messages, max_tokens, kw))
            return {"content": json.dumps(reply), "json": reply, "tokens_in": 0, "tokens_out": 0, "model": None}
        return fake

    def take(kind: str, g: dict) -> None:
        for messages, max_tokens, extra in seen:
            if max_tokens != MAX_TOKENS[kind]:
                sys.exit(f"{kind} 의 max_tokens 가 {max_tokens} 로 바뀌었다. MAX_TOKENS 를 고쳐야 한다")
            rows.append({"kind": kind, "qid": g["qid"], "route_label": g["route_label"], "messages": messages, "extra": extra})
        seen.clear()

    with mock.patch.object(llm, "chat_json", capture({"route": "SQL", "conf": 0.9})):
        for g in gold:
            router.llm_route(g["question"])
            take("route", g)

    run_query, agents = get_engine(a.engine), Agents()
    with tempfile.TemporaryDirectory() as td, mock.patch.object(llm, "ping", lambda timeout=5: True), \
            mock.patch.object(llm, "chat_json", capture({"answer": "측정용", "supported": True, "confidence": 0.9})):
        tr = Tracer(Path(td) / "t.jsonl", run_id="bench", system="proposed", backbone=None, temperature=0.0, seed=0)
        for g in gold:
            with tr.query(g["qid"]) as summ:
                st = run_query(g["question"], g["qid"], tr, agents, system="proposed", use_llm=False, generate=True)
                summ.update(verdict=st.verdict)
            take("answer", g)

    n = {k: sum(r["kind"] == k for r in rows) for k in MAX_TOKENS}
    if not n["answer"]:
        sys.exit("답변 프롬프트가 하나도 없다. 저장소(SQL, 문서, 그래프)가 만들어져 있는지 확인한다")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"route {n['route']}개, answer {n['answer']}개 → {out}")


# ── 2) 측정 ─────────────────────────────────────────────────
def call(base: str, model: str, messages: list[dict], max_tokens: int, timeout: float, extra: dict | None = None) -> dict:
    """스트리밍 호출 하나. 실패해도 예외를 내지 않고 error 에 적는다(실패도 결과다)."""
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens,
                       "stream": True, "stream_options": {"include_usage": True}, **(extra or {})}).encode()
    req = urllib.request.Request(f"{base}/chat/completions", data=body, headers={"Content-Type": "application/json"})
    r = {"ttft": None, "ttfa": None, "e2e": None, "tokens_in": 0, "tokens_out": 0, "finish": None, "content": "",
         "error": None}
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                d = json.loads(data)
                if d.get("error"):
                    raise RuntimeError(str(d["error"])[:200])
                now = time.perf_counter() - t0
                if d.get("usage"):
                    r["tokens_in"] = d["usage"].get("prompt_tokens") or 0
                    r["tokens_out"] = d["usage"].get("completion_tokens") or 0
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    think = delta.get("reasoning") or delta.get("reasoning_content")   # 서버마다 이름이 다르다
                    text = delta.get("content")
                    if (think or text) and r["ttft"] is None:
                        r["ttft"] = now
                    if text:
                        if r["ttfa"] is None:
                            r["ttfa"] = now
                        r["content"] += text
                    r["finish"] = ch.get("finish_reason") or r["finish"]
        r["e2e"] = time.perf_counter() - t0
        if r["ttft"] is None:
            r["error"] = "토큰이 하나도 오지 않았다"
    except Exception as e:  # noqa: BLE001
        r["error"] = f"{type(e).__name__}: {e}"[:200]
    return r


def parse(content: str) -> dict | None:   # llm.chat_json 과 같은 규칙
    m = re.search(r"\{.*\}", content, re.S)
    try:
        j = json.loads(m.group(0)) if m else None
    except (ValueError, RecursionError):
        return None
    return j if isinstance(j, dict) else None


def tagged(messages: list[dict], tag: str) -> list[dict]:
    last = messages[-1]
    return messages[:-1] + [{**last, "content": f"[요청 {tag}]\n{last['content']}"}]


def cmd_run(a: argparse.Namespace) -> None:
    prompts = [json.loads(l) for l in Path(a.prompts).read_text(encoding="utf-8").split("\n") if l.strip()]
    base = a.base.rstrip("/")
    with urllib.request.urlopen(f"{base}/models", timeout=10) as r:
        served = [m["id"] for m in json.load(r)["data"]]
    model = a.model or served[0]
    if model not in served:
        sys.exit(f"서버에 {model} 이 없다. 있는 모델: {served}")
    print(f"[{a.label}] {model}, 프롬프트 {len(prompts)}개 × 동시 요청 {a.concurrency} × {a.rounds}회")

    for i in range(a.warmup):   # 첫 호출의 준비 시간은 재지 않는다
        w = call(base, model, tagged(prompts[i % len(prompts)]["messages"], f"warmup-{i}"), 64, a.timeout)
        if w["error"]:
            sys.exit(f"준비 호출 실패: {w['error']}")

    rows, cells = [], []
    for rnd in range(1, a.rounds + 1):
        for conc in a.concurrency:
            for kind in MAX_TOKENS:
                items = [p for p in prompts if p["kind"] == kind]
                random.Random(f"{rnd}-{conc}-{kind}").shuffle(items)   # 순서는 섞되 두 서버가 같은 순서로 받는다

                def one(p: dict) -> dict:
                    tag = f"r{rnd}c{conc}-{p['qid']}"
                    res = call(base, model, tagged(p["messages"], tag), MAX_TOKENS[kind], a.timeout, p.get("extra"))
                    j = parse(res["content"])
                    return {"round": rnd, "conc": conc, "kind": kind, "qid": p["qid"], **res, "json_ok": j is not None,
                            "route": (j or {}).get("route") if kind == "route" else None,
                            "route_label": p["route_label"]}
                t0 = time.perf_counter()
                with ThreadPoolExecutor(conc) as ex:
                    got = list(ex.map(one, items))
                wall = time.perf_counter() - t0
                rows += got
                cells.append({"round": rnd, "conc": conc, "kind": kind, "wall": wall,
                              "tok_per_s": sum(g["tokens_out"] for g in got) / wall})
                bad = sum(g["error"] is not None for g in got)
                ok = [g["e2e"] for g in got if g["error"] is None]
                print(f"  {rnd}회 동시 {conc:>2} {kind:6s} 전체 시간 중앙값 "
                      f"{stats.median(ok) if ok else float('nan'):.2f}s, 실패 {bad}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"label": a.label, "model": model, "note": a.note, "rounds": a.rounds,
                               "concurrency": a.concurrency, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "cells": cells, "rows": rows}, ensure_ascii=False), encoding="utf-8")
    print(f"→ {out}")


# ── 3) 비교 ─────────────────────────────────────────────────
def pct(xs: list[float], q: float) -> float:   # 선형 보간
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def ratio_ci(a: dict, b: dict, n: int = 2000) -> tuple[float, float, float]:
    """전체 시간 중앙값의 변화율 (b - a) / a. 문항 단위로 재표본한다(같은 문항의 여러 회차는 묶어서 뽑는다)."""
    qids = sorted(a)

    def change(qs: list[str]) -> float:
        ma, mb = (stats.median([x for q in qs for x in d[q]]) for d in (a, b))
        return (mb - ma) / ma
    rng = random.Random(0)
    boots = [change(rng.choices(qids, k=len(qids))) for _ in range(n)]
    return change(qids), pct(boots, 0.025), pct(boots, 0.975)


def cmd_compare(a: argparse.Namespace) -> None:
    A, B = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.base, a.new))
    for k in ("model", "rounds", "concurrency"):
        if A[k] != B[k]:
            sys.exit(f"{k} 가 다르다: {A[k]} / {B[k]}. 같은 조건으로 다시 잰다")
    key = lambda r: (r["round"], r["conc"], r["kind"], r["qid"])  # noqa: E731
    ra, rb = ({key(r): r for r in d["rows"]} for d in (A, B))
    if ra.keys() != rb.keys():
        sys.exit("두 결과의 문항이 다르다. 같은 프롬프트 파일로 다시 잰다")
    print(f"모델 {A['model']}, {A['rounds']}회 반복\n- {A['label']}: {A['note']}\n- {B['label']}: {B['note']}\n")
    for conc in A["concurrency"]:
        for kind in MAX_TOKENS:
            ks = [k for k in ra if k[1] == conc and k[2] == kind]
            both = [k for k in ks if ra[k]["error"] is None and rb[k]["error"] is None]
            print(f"### {kind}, 동시 요청 {conc}개 (호출 {len(ks)}건, 둘 다 성공 {len(both)}건)\n")
            if not both:
                print("비교할 성공 호출이 없다\n")
                continue
            print(f"| 지표 | {A['label']} | {B['label']} |\n|---|---|---|")
            for m in METRICS:
                va, vb = ([d[k][m] for k in both if d[k][m] is not None] for d in (ra, rb))
                if va and vb:
                    print(f"| {m} 중앙값 / p95 (초) | {pct(va, .5):.2f} / {pct(va, .95):.2f} "
                          f"| {pct(vb, .5):.2f} / {pct(vb, .95):.2f} |")
            for name, f in (("출력 토큰 평균", lambda d: f"{stats.mean(d[k]['tokens_out'] for k in both):.0f}"),
                            ("JSON 으로 읽힘", lambda d: f"{sum(d[k]['json_ok'] for k in ks)}/{len(ks)}"),
                            ("토큰 한도에 잘림", lambda d: f"{sum(d[k]['finish'] == 'length' for k in ks)}/{len(ks)}"),
                            ("실패", lambda d: f"{sum(d[k]['error'] is not None for k in ks)}/{len(ks)}")):
                print(f"| {name} | {f(ra)} | {f(rb)} |")
            if kind == "route":
                f = lambda d: f"{sum(d[k]['route'] == d[k]['route_label'] for k in ks)}/{len(ks)}"  # noqa: E731
                print(f"| 라우팅 정답 | {f(ra)} | {f(rb)} |")
            tps = [stats.mean(c["tok_per_s"] for c in d["cells"] if c["conc"] == conc and c["kind"] == kind)
                   for d in (A, B)]
            print(f"| 초당 출력 토큰 | {tps[0]:.0f} | {tps[1]:.0f} |")
            ga, gb = {}, {}
            for k in both:
                ga.setdefault(k[3], []).append(ra[k]["e2e"])
                gb.setdefault(k[3], []).append(rb[k]["e2e"])
            c, lo, hi = ratio_ci(ga, gb)
            verdict = "차이가 있다" if lo > 0 or hi < 0 else "차이가 있다고 말할 수 없다"
            print(f"\n전체 시간 중앙값 변화 {c:+.1%} (95% 구간 {lo:+.1%} ~ {hi:+.1%}): {verdict}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="vLLM 과 SGLang 응답 속도 비교")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--out", required=True)
    p.add_argument("--gold", default=str(ROOT / "eval/qa/gold.jsonl"))
    p.add_argument("--engine", choices=["graph", "loop"], default="graph")
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--base", required=True, help="/v1 까지 포함한 주소")
    r.add_argument("--model", default=None, help="없으면 서버의 첫 모델")
    r.add_argument("--prompts", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--note", default="", help="서버 버전, GPU, 실행 옵션")
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--concurrency", type=lambda s: [int(x) for x in s.split(",")], default=[1, 8])
    r.add_argument("--warmup", type=int, default=5)
    r.add_argument("--timeout", type=float, default=120)
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("new")
    a = ap.parse_args()
    {"prompts": cmd_prompts, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
