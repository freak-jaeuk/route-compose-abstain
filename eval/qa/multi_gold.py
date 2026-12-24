"""여러 부분 질문 세트(multi_*.jsonl)의 정답을 저장소에서 계산하고 검사한다. 질문 글은 출력하지 않는다(시험 세트에도 쓴다).

줄 하나 = {"qid", "question", "kind", "answerable", "parts"}. 부분(part)은 다음 가운데 하나다. gold 는 이 파일이 채운다.
  {"store":"SQL","disease":병,"year":연도,"region":"전국"|시도}         그 칸의 건수
  {"store":"GRAPH","ask":"grade"|"definition","disease":병}              급 / 병을 정의한 조문
  {"store":"GRAPH","ask":"delegation","article":"제42조"}                 위임받은 시행령 조문(전부)
  {"store":"DOCUMENT","article":"제42조"}                                 조문의 내용
답할 수 없는 부분은 "bad" 에 까닭을 적는다: year(없는 연도) · withheld(값을 밝히지 않은 칸) · condition(저장소에 없는 조건, what) ·
disease(없는 병, what) · private(특정인, what) · topic(다루지 않는 주제, what) · article(없는 조문) · delegation(위임이 없는 조문).

용례(저장소 루트): RCA_DATA_DIR=data_v2 PYTHONPATH=src python eval/qa/multi_gold.py fill|check <파일.jsonl>"""
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from rca.tools import graph, sql

BAD = {"year", "withheld", "condition", "disease", "private", "topic", "article", "delegation"}


class Stores:
    def __init__(self):
        self.g, self.db = graph.GraphAgent(), sqlite3.connect(f"file:{sql.DB}?mode=ro", uri=True)
        chunks = (sql.DB.parents[1] / "documents/law_chunks.jsonl").read_text(encoding="utf-8").split("\n")
        self.articles = {json.loads(l)["article_no"] for l in chunks if l.strip()}
        self.diseases = {r[0] for r in self.db.execute("select distinct disease from infectious_stats")}

    def cell(self, disease, year, region="전국"):
        return (self.db.execute("select cases from infectious_stats where disease=? and year=? and region=?", (disease, year, region)).fetchone() or [None])[0]

    def gold(self, p: dict):
        """답할 수 있는 부분의 정답. 저장소에 없으면 None."""
        if p["store"] == "SQL":
            n = self.cell(p["disease"], p["year"], p.get("region", "전국"))
            return n if n is not None and n >= 0 else None
        if p["store"] == "DOCUMENT":
            return p["article"] if p["article"] in self.articles else None
        if p["ask"] == "delegation":
            return sorted({x["decree_article"] for x in self.g.article_delegations(p["article"])}) or None
        if p["ask"] == "definition":
            return sorted({x["article_no"] for x in self.g.disease_definition(p["disease"])}) or None
        return next((x["grade"] for x in self.g.disease_grade(p["disease"])), None)

    def truly_bad(self, p: dict) -> bool:
        """답할 수 없다고 적은 까닭이 저장소와 맞는가(조건·특정인·주제는 사람이 본다)."""
        b = p["bad"]
        return {"year": lambda: not self.db.execute("select 1 from infectious_stats where year=?", (p["year"],)).fetchone(),
                "withheld": lambda: self.cell(p["disease"], p["year"], p.get("region", "전국")) == -1,
                "disease": lambda: not self.g.find_diseases(p["what"])[0],
                "article": lambda: p["article"] not in self.articles,
                "delegation": lambda: p["article"] in self.articles and not self.g.article_delegations(p["article"])}.get(b, lambda: bool(p.get("what")))()


def problems(rows: list[dict], S: Stores) -> list[str]:
    """질문 글 없이 '문항 번호: 문제' 만 낸다. gold 를 채운다."""
    out, seen = [], Counter(r["question"].strip() for r in rows)
    for r in rows:
        say, q = (lambda m: out.append(f"{r['qid']}: {m}")), r["question"]
        found = set(S.g.find_diseases(q)[0])
        if seen[q.strip()] > 1:
            say("같은 질문이 또 있다")
        for n, p in enumerate(r["parts"], 1):
            if "bad" in p:
                if p["bad"] not in BAD or not S.truly_bad(p):
                    say(f"부분 {n}: bad={p['bad']} 가 저장소와 맞지 않는다")
            elif (g := S.gold(p)) is None:
                say(f"부분 {n}: 저장소에 답이 없다")
            elif p.setdefault("gold", g) != g:
                say(f"부분 {n}: gold 가 저장소와 다르다")
            if p.get("disease") and p["disease"] not in found:
                say(f"부분 {n}: 질문에서 병 이름을 찾지 못했다")
            if p.get("year") and str(p["year"]) not in q:
                say(f"부분 {n}: 연도가 질문에 없다")
            if p.get("region", "전국") != "전국" and p["region"] not in q:
                say(f"부분 {n}: 지역이 질문에 없다")
            if p.get("what") and p["what"] not in q:
                say(f"부분 {n}: what 이 질문에 없다")
        bad = sum("bad" in p for p in r["parts"])
        if bad > 1 or r["answerable"] != (not bad):
            say(f"답할 수 없는 부분 {bad}개인데 answerable={r['answerable']}")
    return out


def main() -> None:
    mode, path = sys.argv[1], Path(sys.argv[2])
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()]
    had = [all("gold" in p or "bad" in p for p in r["parts"]) for r in rows]
    bad = problems(rows, Stores())
    if mode == "fill" and not bad:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if mode == "check":
        bad += [f"{r['qid']}: gold 가 비었다" for r, ok in zip(rows, had) if not ok]
    print(f"{len(rows)}문항, 답할 수 있음 {sum(r['answerable'] for r in rows)}, {dict(Counter(r['kind'] for r in rows))}")
    print("\n".join(bad) or "문제 없음")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
