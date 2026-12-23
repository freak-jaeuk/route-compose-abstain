"""그래프 스토어 구축 — 감염병 법령 지식그래프 (ladybug, 임베디드 openCypher).

그래프를 LLM으로 만들지 않는다. 조문 간 인용을 정규식으로 뽑으므로 같은 입력에서 같은 그래프가 나온다.
인용 읽기(cited_articles): 시행령 글(목까지)의 '법 제N조'와, 그 뒤에 '법' 없이 이어지는 목록·범위의 조문 번호('법 제11조부터
제13조까지 및 제15조')를 이 법의 조문으로 읽는다. 정식 이름('「감염병의 예방 및 관리에 관한 법률」(이하 "법"이라 한다)')도
'법'으로 읽는다. 앞에 한글이 붙은 '…법'(의료법 등)과 '같은 법'·'동법'(바로 앞에 든 다른 법)은 이 법이 아니다.
위임인지는 보지 않는다(인용 관계다).

노드:  Article(법·시행령 조문) · DiseaseType(감염병) · Grade(급수)
엣지:  (시행령 Article)-[:DELEGATES_TO]->(법 Article)   시행령 글의 이 법 조문 인용(위임인지는 보지 않는다)
       (DiseaseType)-[:CLASSIFIED_AS]->(Grade)          법 제2조 급수 분류
       (DiseaseType)-[:DEFINED_IN]->(법 제2조 Article)  정의 근거

문서 검색이 위계를 판정하지 못하는 질의(예: "제8조의2가 시행령에 위임한 규정")를
DELEGATES_TO 1-hop 조회로 답한다(문서 스토어에는 시행령이 없다).

입력:  data/law/{idc_law,idc_enforce}.json · data/disease_hub.csv
출력:  data/graph/idc.kuzu (ladybug 단일 파일). 같은 폴더의 <이름>.tmp 에 지은 뒤 다 지으면 바꿔 넣는다: 빌드가 중간에
       죽어도 옛 그래프는 그대로 읽힌다. --out 으로 다른 경로에 짓는다(저장소를 다시 만들 때는 data/ 밖의 새 경로에).
       --out 은 폴더가 아니라 이름이 idc.kuzu 인 그래프 파일 경로다(예: data_v2/graph/idc.kuzu — 없는 상위 폴더는
       만든다). 다른 이름(eval/qa/gold.jsonl 등 커밋된 파일)이나, 이미 있는 폴더·심볼릭 링크인 경로(기본 경로도)는 짓기
       전에 멈추고 아무것도 지우거나 바꾸지 않는다. 경로는 링크를 풀지 않고 본다. 기본 경로에 옛 kuzu 의 폴더 형식이
       남았으면 손으로 지운 뒤 다시 짓는다(이 스크립트는 폴더를 지우지 않는다).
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
from pathlib import Path

import ladybug

ROOT = Path(__file__).resolve().parents[1]
LAW = ROOT / "data/law/idc_law.json"
ENF = ROOT / "data/law/idc_enforce.json"
HUB = ROOT / "data/disease_hub.csv"
DB = ROOT / "data/graph/idc.kuzu"

# 시행령 글의 '법 제N조' 인용. 앞이 한글이면 다른 법(의료법·고용산재보험료징수법 …)이고, '같은 법'·'동법'은 앞에 든 법이다
DELEG = re.compile(r"(?<![가-힣])(같은\s*|동\s*)?법\s*제(\d+)조(?:의(\d+))?")
_TOK = re.compile(r"\s*(?:(?P<art>제(?P<n>\d+)조(?:의(?P<b>\d+))?)|(?P<sub>제\d+항|제\d+호(?:의\d+)?|[가-하]목|"
                  r"각\s*호\s*외의\s*부분|각\s*호|본문|단서|전단|후단)|(?P<range>부터)|(?P<until>까지)|(?P<sep>및|또는|이나|와|과|ㆍ|·|,))")
_FORMAL = re.compile(r"「감염병의 예방 및 관리에 관한 법률」\s*(?:\(이하\s*\S법\S이라\s*한다\))?")


def cited_articles(text: str, order: dict) -> set[str]:
    """시행령 글 하나가 인용한 이 법의 조문 번호(제N조·제N조의M). order = 법 조문 번호 → (번호, 가지번호) 순서."""
    t = _FORMAL.sub("법", text)
    out = set()
    for m in DELEG.finditer(t):
        if m.group(1):
            continue
        no = lambda n, b: f"제{n}조" + (f"의{b}" if b else "")
        out.add(no(m.group(2), m.group(3)))
        last, pos, in_range = (int(m.group(2)), int(m.group(3) or 0)), m.end(), False
        while (k := _TOK.match(t, pos)):   # '법' 없이 이어지는 목록·범위
            pos = k.end()
            if k["range"]:   # '제A조부터 제B조까지' 만 조문 범위다('제4호부터 제8호까지' 는 호의 범위)
                nxt = _TOK.match(t, pos)
                in_range = bool(nxt and nxt["art"])
            elif k["art"]:
                cur = (int(k["n"]), int(k["b"] or 0))
                if in_range:
                    out |= {a for a, o in order.items() if last < o < cur}
                    in_range = False
                out.add(no(k["n"], k["b"]))
                last = cur
    return out


def _as_list(x):
    return [] if x is None else (x if isinstance(x, list) else [x])


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", str(s))).strip()


def _aid(a: dict, prefix: str) -> tuple[str, str]:
    no, br = a.get("조문번호", ""), a.get("조문가지번호")
    key = f"{prefix}:{no}-{br}" if br else f"{prefix}:{no}"
    label = f"제{no}조의{br}" if br else f"제{no}조"
    return key, label


def _full_text(a: dict, mok: bool = False) -> str:
    """조문 글(머리·항·호, mok=True 면 목까지)."""
    parts = [_clean(a.get("조문내용", ""))]
    for h in _as_list(a.get("항")):
        parts.append(_clean(h.get("항내용", "")))
        for ho in _as_list(h.get("호")):
            parts.append(_clean(ho.get("호내용", "")))
            if mok:
                parts += [_clean(m.get("목내용", "")) for m in _as_list(ho.get("목"))]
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
                    "cite_text": _full_text(a, mok=True),
                    "raw_no": a.get("조문번호", ""), "branch": a.get("조문가지번호")}
    return out


def _side(p: Path) -> list[Path]:
    """ladybug 가 DB 파일 곁에 두는 파일."""
    return [p.with_name(p.name + s) for s in (".wal", ".shadow")]


def main(db: Path = DB) -> None:
    """db 는 링크를 풀지 않은 경로다(풀면 링크가 가리키는 폴더를 그래프 자리로 알게 된다)."""
    if db.name != DB.name:   # 커밋된 파일(eval/runs/*.jsonl·data/disease_hub.csv 등)과 그 곁 파일을 바꾸지 않게
        raise SystemExit(f"--out {db}: 그래프 파일 이름은 {DB.name} 이어야 한다(예: data_v2/graph/{DB.name}). 아무것도 "
                         "바꾸지 않았다")
    if db.is_symlink() or db.is_dir():
        raise SystemExit(f"{db}: 이미 있는 폴더나 심볼릭 링크다. 아무것도 지우지 않았다 — 그래프 파일 경로를 준다"
                         f"(예: data_v2/graph/{DB.name}). 기본 경로에 남은 옛 kuzu 폴더는 손으로 지운 뒤 다시 짓는다")
    law = load_articles(LAW, "law")
    enf = load_articles(ENF, "enf")
    hub = list(csv.DictReader(HUB.open(encoding="utf-8")))

    # 인용 엣지: 시행령 조문 → 법 조문 (법에 실제 존재하는 것만; 없는 번호는 dangling 으로 센다)
    by_no = {a["no"]: k for k, a in law.items()}
    order = {a["no"]: (int(a["raw_no"]), int(a["branch"] or 0)) for a in law.values()}
    # 확인: 시행령에 실제로 있는 문형(목록·범위·정식 이름·다른 법·호의 범위)
    for text, want in (("법 제11조부터 제13조까지 및 제15조에 따른", {"제11조", "제12조", "제13조", "제15조"}),
                       ("법 제18조제1항 및 제29조에 따른", {"제18조", "제29조"}),
                       ("치과병원은 같은 법 제43조제2항에 따라", set()), ("준용하는 고용산재보험료징수법 제21조에 따라", set()),
                       ('「감염병의 예방 및 관리에 관한 법률」(이하 "법"이라 한다) 제8조제1항에 따라', {"제8조"}),
                       ("법 제4조제2항제4호부터 제8호까지, 제8호의2 및 제10조의 사업", {"제4조", "제10조"})):
        got = cited_articles(text, order)
        if got != want:
            raise SystemExit(f"인용 읽기 확인 실패: {text!r} → {sorted(got)} (기대 {sorted(want)})")
    deleg, dangling = [], 0
    for k, a in enf.items():
        for no in sorted(cited_articles(a["cite_text"], order)):
            if no in by_no:
                deleg.append((k, by_no[no]))
            else:
                dangling += 1

    tmp = db.with_name(db.name + ".tmp")
    for p in (tmp, *_side(tmp)):   # 앞서 죽은 빌드가 남긴 파일(같은 이름의 폴더는 지우지 않고 멈춘다)
        p.unlink(missing_ok=True)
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
    os.replace(tmp, db)   # 그 사이 db 자리에 폴더가 생겼으면 IsADirectoryError — 폴더는 지우지 않는다
    print(f"→ {db}")


if __name__ == "__main__":
    import tempfile

    # 확인: 이름이 idc.kuzu 가 아니거나, 이미 있는 폴더(옛 kuzu 형식도)·심볼릭 링크(폴더·파일을 가리키는)인 --out 은
    # 짓기 전에 멈추고 아무것도 지우거나 바꾸지 않는다
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for sub in ("dir/idc.kuzu", "shared", "ln", "lf"):
            (d / sub).mkdir(parents=True)
        for f in ("dir/idc.kuzu/keep", "shared/keep", "file", "proposed.jsonl"):
            (d / f).write_text("keep")
        (d / "ln/idc.kuzu").symlink_to(d / "shared")
        (d / "lf/idc.kuzu").symlink_to(d / "file")
        for out in ("dir/idc.kuzu", "ln/idc.kuzu", "lf/idc.kuzu", "proposed.jsonl"):
            try:
                main(d / out)
                raise AssertionError(f"--out {out} 을 받았다")
            except SystemExit as e:
                assert "아무것도" in str(e), e
        assert [(d / f).read_text() for f in ("dir/idc.kuzu/keep", "shared/keep", "file", "proposed.jsonl")] == ["keep"] * 4
        assert (d / "ln/idc.kuzu").is_symlink() and (d / "lf/idc.kuzu").is_symlink(), "링크를 바꿨다"
        assert not list(d.rglob("*.tmp")), "멈추기 전에 짓기 시작했다"
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DB,
                    help=f"그래프 파일 경로, 폴더가 아니다(이름은 {DB.name}, 예: data_v2/graph/{DB.name}, 없는 상위 폴더는 "
                         f"만든다; 기본 {DB.relative_to(ROOT)})")
    main(ap.parse_args().out)   # 링크를 풀지 않고 넘긴다: main 이 링크·폴더를 거절한다
