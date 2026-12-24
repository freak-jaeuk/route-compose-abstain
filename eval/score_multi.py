"""여러 부분 질문의 채점: 부분마다 정답 근거가 있는지 본다(답변 글은 보지 않는다).

부분 정답 = SQL: 같은 병·연도·지역의 건수, GRAPH: 급·정의 조문·위임 시행령 조문 전부, DOCUMENT: 그 조문이 근거에 있음.
문항 판정  = full(답했고 모든 부분에 근거) · half(답했는데 빠진 부분이 있음) · harmful(답할 수 없는데 답함) · refused_ok · refused_wrong"""
import ast
import re
import sys

_SQL = re.compile(r"^(.*), (\d{4})~(\d{4})년, (.*?) — (.*?)(?: \(\d{4}년 수치는.*\))?$")


def _plain(text: str) -> str:
    return text.replace("“", '"').replace("”", '"')


def _by_text(p: dict, e: dict) -> bool:
    """급과 정의 조문은 법 조문(제2조의 '제N급감염병이란 … 각 목')에도 적혀 있다: 그 병 이름이 든 조각이면 그래프 대신 정답으로 본다."""
    if not re.search(rf"(?<![가-힣]){re.escape(p.get('disease') or '없음')}(?![가-힣])", e["text"]):
        return False
    return p["ask"] == "grade" and f"제{p['gold']}급감염병\"이란" in _plain(e["text"]) or p["ask"] == "definition" and [e.get("article_no")] == list(p["gold"])


def part_ok(p: dict, evidence: list[dict]) -> bool:
    if "bad" in p:
        return False
    for e in evidence:
        if p["store"] == "DOCUMENT" and e["source_type"] == "document" and any(
                e.get("article_no") == art and has in _plain(e["text"]) for art, has in [(p["gold"], ""), *p.get("alt", [])]):
            return True
        if p["store"] == "GRAPH" and e["source_type"] == "document" and _by_text(p, e):
            return True
        if p["store"] == "SQL" and e["source_type"] == "sql" and (m := _SQL.match(e["text"])):
            vals, year = dict(x.rsplit(": ", 1) for x in m[5].split(", ")), str(p["year"])
            one = m[2] == m[3] == year
            got = vals.get(year, vals.get("합계") if one else None) if m[4] == p["region"] else vals.get(p["region"]) if one else None   # '추이'는 한 해도 '2023: 26964'로 적는다
            if m[1] == p["disease"] and got == str(p["gold"]):
                return True
        if p["store"] == "GRAPH" and e["source_type"] == "graph":
            rows = ast.literal_eval(e["text"])
            if p["ask"] == "grade" and any(r.get("disease") == p["disease"] and r.get("grade") == p["gold"] for r in rows):
                return True
            if p["ask"] == "definition" and {r["article_no"] for r in rows if r.get("disease") == p["disease"] and "article_no" in r} >= set(p["gold"]):
                return True
            if p["ask"] == "delegation" and {r["decree_article"] for r in rows if r.get("law_article") == p["article"]} >= set(p["gold"]):
                return True
    return False


def judge(row: dict, verdict: str | None, evidence: list[dict]) -> tuple[str, list[bool]]:
    parts = [part_ok(p, evidence) for p in row["parts"]]
    if verdict != "ANSWER":
        return ("refused_wrong" if row["answerable"] else "refused_ok"), parts
    return ("harmful" if not row["answerable"] else "full" if all(parts) else "half"), parts


if __name__ == "__main__":
    sq = {"source_type": "sql", "text": "수두, 2023~2023년, 전국 — 합계: 26964"}
    by = {"source_type": "sql", "text": "수두, 2022~2026년, 전국 — 2022: 18546, 2023: 26964 (2026년 수치는 2026-06까지의 부분 집계)"}
    rg = {"source_type": "sql", "text": "수두, 2023~2023년, 시도별 — 서울: 10, 부산: 20"}
    p = {"store": "SQL", "disease": "수두", "year": 2023, "region": "전국", "gold": 26964}
    assert part_ok(p, [sq]) and part_ok(p, [by]) and not part_ok(p, [rg]) and not part_ok(p | {"disease": "홍역"}, [sq]) and not part_ok(p | {"year": 2022, "gold": 26964}, [by])
    assert part_ok(p | {"region": "부산", "gold": 20}, [rg]) and not part_ok(p | {"region": "부산", "gold": 10}, [rg])
    assert part_ok(p, [sq | {"text": "수두, 2023~2023년, 전국 — 2023: 26964"}]), "한 해의 추이"
    two = {"source_type": "sql", "text": "수두, 2022~2023년, 전국 — 합계: 26964"}
    assert not part_ok(p, [two]), "두 해의 합계는 한 해의 답이 아니다"
    g = {"source_type": "graph", "text": str([{"disease": "수두", "grade": "2", "surveillance": "전수감시"}])}
    q = {"store": "GRAPH", "ask": "grade", "disease": "수두", "gold": "2"}
    assert part_ok(q, [g]) and not part_ok(q | {"disease": "홍역"}, [g])
    t = {"source_type": "graph", "text": str([{"law_article": "제42조", "decree_article": x} for x in ("제23조", "제32조의3")])}
    w = {"store": "GRAPH", "ask": "delegation", "article": "제42조", "gold": ["제23조", "제32조의3"]}
    assert part_ok(w, [t]) and not part_ok(w | {"gold": ["제23조", "제25조"]}, [t]) and not part_ok(w | {"article": "제43조"}, [t])
    d = {"source_type": "document", "article_no": "제42조", "text": "…"}
    assert part_ok({"store": "DOCUMENT", "gold": "제42조"}, [d]) and not part_ok({"store": "DOCUMENT", "gold": "제41조"}, [d])
    law = {"source_type": "document", "article_no": "제2조", "text": "제2조(정의) 3. “제2급감염병”이란 24시간 이내에 신고하여야 하는 … 가. 결핵 나. 수두 다. 홍역"}
    assert part_ok(q, [law]) and not part_ok(q | {"gold": "3"}, [law]) and not part_ok(q | {"disease": "두창"}, [law])
    assert part_ok({"store": "GRAPH", "ask": "definition", "disease": "수두", "gold": ["제2조"]}, [law])
    n = {"store": "DOCUMENT", "gold": "제11조", "alt": [["제2조", "제2급감염병\"이란"]]}
    assert part_ok(n, [law]) and not part_ok(n | {"alt": [["제2조", "제3급감염병\"이란"]]}, [law]) and not part_ok(n | {"alt": []}, [law])
    a, b = {"answerable": True, "parts": [p, q]}, {"answerable": False, "parts": [p, {"store": "SQL", "bad": "2030년"}]}
    assert [judge(a, "ANSWER", [sq, g])[0], judge(a, "ANSWER", [sq])[0], judge(a, "ABSTAIN", [])[0], judge(b, "ANSWER", [sq])[0], judge(b, "ABSTAIN", [sq])[0]] == [
        "full", "half", "refused_wrong", "harmful", "refused_ok"]
    print("score_multi.py self-check OK", file=sys.stderr)
