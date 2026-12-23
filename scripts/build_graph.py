"""그래프 스토어 구축 — 감염병 법령 지식그래프 (ladybug, 임베디드 openCypher).

그래프를 LLM으로 만들지 않는다. 조문 간 인용을 정규식으로 뽑으므로 같은 입력에서 같은 그래프가 나온다.
정규식이 맞다는 보장은 아니다(다른 법의 인용이 이 법 조문에 걸리고, 목록·범위 안에서 '법' 없이 적힌 조문 번호는 못 잡는다 —
docs/IMPLEMENTATION.md §7).

노드:  Article(법·시행령 조문) · DiseaseType(감염병) · Grade(급수)
엣지:  (시행령 Article)-[:DELEGATES_TO]->(법 Article)   시행령 본문의 "법 제N조" 인용(위임인지·이 법인지는 보지 않는다)
       (DiseaseType)-[:CLASSIFIED_AS]->(Grade)          법 제2조 급수 분류
       (DiseaseType)-[:DEFINED_IN]->(법 제2조 Article)  정의 근거

문서 검색이 위계를 판정하지 못하는 질의(예: "제8조의2가 시행령에 위임한 규정")를
DELEGATES_TO 1-hop 조회로 답한다(문서 스토어에는 시행령이 없다).

입력:  data/law/{idc_law,idc_enforce}.json · data/disease_hub.csv
출력:  data/graph/idc.kuzu (ladybug 단일 파일). 같은 폴더의 <이름>.tmp 에 지은 뒤 다 지으면 바꿔 넣는다: 빌드가 중간에
       죽어도 옛 그래프는 그대로 읽힌다. --out 으로 다른 경로에 짓는다(저장소를 다시 만들 때는 data/ 밖의 새 경로에).
       ladybug 의 곁 파일(<이름>.wal — 닫지 않고 죽은 프로세스가 남긴다, <이름>.shadow)이 남아 있으면 같은 경로의 새
       DB 를 만들거나 읽을 수 없으므로(Database ID 불일치·체크섬 오류) 짓기 전과 바꿔 넣기 전에 지운다.

용례:  python scripts/build_graph.py [--out 경로]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from pathlib import Path

import ladybug

ROOT = Path(__file__).resolve().parents[1]
LAW = ROOT / "data/law/idc_law.json"
ENF = ROOT / "data/law/idc_enforce.json"
HUB = ROOT / "data/disease_hub.csv"
DB = ROOT / "data/graph/idc.kuzu"

DELEG = re.compile(r"법\s*제(\d+)조(?:의(\d+))?")   # 시행령 본문의 법 위임 참조


def _as_list(x):
    return [] if x is None else (x if isinstance(x, list) else [x])


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", str(s))).strip()


def _aid(a: dict, prefix: str) -> tuple[str, str]:
    no, br = a.get("조문번호", ""), a.get("조문가지번호")
    key = f"{prefix}:{no}-{br}" if br else f"{prefix}:{no}"
    label = f"제{no}조의{br}" if br else f"제{no}조"
    return key, label


def _full_text(a: dict) -> str:
    parts = [_clean(a.get("조문내용", ""))]
    for h in _as_list(a.get("항")):
        parts.append(_clean(h.get("항내용", "")))
        for ho in _as_list(h.get("호")):
            parts.append(_clean(ho.get("호내용", "")))
    return " ".join(p for p in parts if p)


def load_articles(path: Path, prefix: str) -> dict[str, dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for a in _as_list(d["법령"]["조문"]["조문단위"]):
        if a.get("조문여부") != "조문":
            continue
        key, label = _aid(a, prefix)
        out[key] = {"id": key, "law": prefix, "no": label,
                    "title": _clean(a.get("조문제목", "")), "text": _full_text(a),
                    "raw_no": a.get("조문번호", ""), "branch": a.get("조문가지번호")}
    return out


def _side(p: Path) -> list[Path]:
    """ladybug 가 DB 파일 곁에 두는 파일."""
    return [p.with_name(p.name + s) for s in (".wal", ".shadow")]


def _remove(p: Path) -> None:
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p)   # 옛 kuzu 의 폴더 형식
    else:
        p.unlink(missing_ok=True)


def main(db: Path = DB) -> None:
    law = load_articles(LAW, "law")
    enf = load_articles(ENF, "enf")
    hub = list(csv.DictReader(HUB.open(encoding="utf-8")))

    # 위임 엣지: 시행령 조문 → 법 조문 (법에 실제 존재하는 것만; dangling 제외)
    law_keys = set(law)
    deleg = []
    for k, a in enf.items():
        for n, b in set(DELEG.findall(a["text"])):
            tgt = f"law:{n}-{b}" if b else f"law:{n}"
            if tgt in law_keys:
                deleg.append((k, tgt))
    dangling = sum(1 for k, a in enf.items() for n, b in set(DELEG.findall(a["text"]))
                   if (f"law:{n}-{b}" if b else f"law:{n}") not in law_keys)

    tmp = db.with_name(db.name + ".tmp")
    for p in (tmp, *_side(tmp)):   # 앞서 죽은 빌드가 남긴 것
        _remove(p)
    db.parent.mkdir(parents=True, exist_ok=True)
    gdb = ladybug.Database(str(tmp))
    con = ladybug.Connection(gdb)

    con.execute("CREATE NODE TABLE Article(id STRING, law STRING, no STRING, title STRING, text STRING, PRIMARY KEY(id))")
    con.execute("CREATE NODE TABLE DiseaseType(name STRING, code STRING, stat_grade STRING, law_grade STRING, surveillance STRING, PRIMARY KEY(name))")
    con.execute("CREATE NODE TABLE Grade(level STRING, PRIMARY KEY(level))")
    con.execute("CREATE REL TABLE DELEGATES_TO(FROM Article TO Article)")
    con.execute("CREATE REL TABLE CLASSIFIED_AS(FROM DiseaseType TO Grade)")
    con.execute("CREATE REL TABLE DEFINED_IN(FROM DiseaseType TO Article)")

    for a in {**law, **enf}.values():
        con.execute("CREATE (n:Article {id:$id, law:$law, no:$no, title:$title, text:$text})",
                    {"id": a["id"], "law": a["law"], "no": a["no"],
                     "title": a["title"], "text": a["text"][:2000]})
    for lv in ["1", "2", "3", "4"]:
        con.execute("CREATE (g:Grade {level:$l})", {"l": lv})
    for r in hub:
        con.execute("CREATE (d:DiseaseType {name:$n, code:$c, stat_grade:$sg, law_grade:$lg, surveillance:$s})",
                    {"n": r["disease"], "c": r["stat_code"], "sg": r["stat_grade"],
                     "lg": r["law_grade"], "s": r["surveillance"]})

    # 정의 조문 = 법 제2조
    defn = "law:2" if "law:2" in law else None
    for src, tgt in deleg:
        con.execute("MATCH (a:Article {id:$s}),(b:Article {id:$t}) CREATE (a)-[:DELEGATES_TO]->(b)",
                    {"s": src, "t": tgt})
    n_cls = n_def = 0
    for r in hub:
        if r["law_grade"]:
            con.execute("MATCH (d:DiseaseType {name:$n}),(g:Grade {level:$l}) CREATE (d)-[:CLASSIFIED_AS]->(g)",
                        {"n": r["disease"], "l": r["law_grade"]})
            n_cls += 1
        if defn:
            con.execute("MATCH (d:DiseaseType {name:$n}),(a:Article {id:$a}) CREATE (d)-[:DEFINED_IN]->(a)",
                        {"n": r["disease"], "a": defn})
            n_def += 1

    # 검증
    def one(q):
        r = con.execute(q); return r.get_next()[0] if r.has_next() else 0
    n_art = one("MATCH (a:Article) RETURN count(a)")
    n_deleg = one("MATCH ()-[r:DELEGATES_TO]->() RETURN count(r)")
    print(f"노드: Article {n_art} (법 {len(law)}+시행령 {len(enf)}), DiseaseType {len(hub)}, Grade 4")
    print(f"엣지: DELEGATES_TO {n_deleg} (dangling {dangling} 제외), CLASSIFIED_AS {n_cls}, DEFINED_IN {n_def}")

    # 샘플 1-hop: 제8조의2를 인용한 시행령 조문 (출력은 3개까지)
    r = con.execute("MATCH (e:Article)-[:DELEGATES_TO]->(a:Article {no:'제8조의2'}) RETURN e.no, e.title LIMIT 3")
    hits = []
    while r.has_next():
        hits.append(r.get_next())
    print(f"1-hop 예(제8조의2 인용): {hits}")

    con.close()   # 닫아야 WAL 이 본 파일에 들어가고 지워진다(os.replace 는 본 파일만 옮긴다)
    gdb.close()
    left = [p for p in _side(tmp) if p.exists()]
    if left:
        raise SystemExit(f"닫은 뒤에도 곁 파일이 남았다({left}) — {db} 는 바꾸지 않았다")
    for p in _side(db):   # 옛 그래프의 남은 WAL 은 새 그래프를 읽지 못하게 한다
        p.unlink(missing_ok=True)
    if db.is_dir() and not db.is_symlink():
        shutil.rmtree(db)
    os.replace(tmp, db)
    print(f"→ {db}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DB, help=f"그래프 파일 경로 (기본 {DB.relative_to(ROOT)})")
    main(ap.parse_args().out.resolve())
