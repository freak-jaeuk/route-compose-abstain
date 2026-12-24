"""Graph Agent — 지식그래프 질의. 자유 Cypher 생성 대신 템플릿 3종.

자유 Cypher 생성은 실패율·보안 위험이 크다. 관계 유형별 템플릿을 고정하고
파라미터만 바인딩한다. 쓰기 절(CREATE/MERGE/DELETE/SET)은 코드 경로에 없다.

템플릿:
  T1 질병 → 급수          (d:DiseaseType)-[:CLASSIFIED_AS]->(g:Grade)
  T2 질병 → 정의 조문      (d:DiseaseType)-[:DEFINED_IN]->(a:Article)
  T3 법 조문 → 인용한 시행령 (e:Article)-[:DELEGATES_TO]->(a:Article {no})   1-hop

문서 검색이 위계를 판정하지 못하는 관계형 질의를 순회로 답한다.
도구 진입점: GraphAgent(...).query(question) → {template, paths, source_ids}
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import ladybug

ROOT = Path(__file__).resolve().parents[3]
DATA = (ROOT / os.environ.get("RCA_DATA_DIR", "data")).resolve()   # 저장소 폴더(기본 data/; 다시 지은 저장소는 다른 폴더)
DB = DATA / "graph/idc.kuzu"

# 파라미터만 바인딩. 구조는 고정 문자열이라 주입 불가.
T1 = ("MATCH (d:DiseaseType {name:$name})-[:CLASSIFIED_AS]->(g:Grade) "
      "RETURN d.name, g.level, d.surveillance")
T2 = ("MATCH (d:DiseaseType {name:$name})-[:DEFINED_IN]->(a:Article) "
      "RETURN d.name, a.no, a.title")
T3 = ("MATCH (e:Article)-[:DELEGATES_TO]->(a:Article {no:$no}) "
      "RETURN a.no, a.title, e.no, e.title ORDER BY e.no")

ARTICLE_RE = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+)(?!\d|\s*[항호](?!목)))?")   # '제18조의 3항'은 제18조의3 이 아니다
# 저장소 이름에서 유도하지 못하는 통칭(음역·옛 이름). 닫힌 목록이다. 이름은 compact 로 견준다
COMMON_NAMES = {"메르스": "중동호흡기증후군(MERS)", "사스": "중증급성호흡기증후군(SARS)", "원숭이두창": "엠폭스", "MPOX": "엠폭스",
                "볼거리": "유행성이하선염", "소아마비": "폴리오", "유행성출혈열": "신증후군출혈열", "천연두": "두창", "흑사병": "페스트",
                "지카": "지카바이러스감염증", "에볼라": "에볼라바이러스병", "Q열": "큐열", "에이즈": "후천성면역결핍증(AIDS)", "독감": "인플루엔자"}
_GLUE = "와과및년"   # 이 글자 바로 뒤에 붙여 쓴 병 이름은 따로 쓴 이름이다('수두와홍역', '2023년수두')
# 세 글자 이하 한글 표기 바로 뒤에 붙어도 같은 병인 말: 조사와 '환자·발생·감염…'('수두환자', '홍역은', '탄저균'). 다른
# 말이 붙으면 다른 낱말이다('수두룩', '사스코로나바이러스')
_AFTER = re.compile(r"(?:은|는|이|가|을|를|의|에|에서|에게|와|과|도|만|으로|로|까지|부터|이나|나|랑|이랑|하고|처럼|보다|"
                    r"란|이란|라는|이라는|이?(?:라서|라고|라던|라면|라|래요|래|야|고|며|면|죠|지|지만|네)|인|인지|이에|예|에요|입니다|입니까|였|이었|는데|던데|데|요|등|및|환자|감염|감염증|발생|확진|사례|건수|접종|백신|예방|신고|진단|유행|관리|"
                    r"병원체|병|균|바이러스)*")


def compact(s: str) -> str:
    """이름 비교용: 공백·'@'·가운뎃점·하이픈을 빼고 영문은 대문자로('지카바이러스 감염증' = '지카바이러스감염증',
    '@엠폭스' = '엠폭스', '크로이츠펠트-야콥병' = '크로이츠펠트야콥병', 'sfts' = 'SFTS')."""
    return re.sub(r"[\s@·ㆍ-]", "", s).upper()


def disease_forms(names) -> list[tuple[str, str]]:
    """(표기, 이름). 저장소·그래프 이름에서 규칙으로 유도한다: 이름 그대로, 괄호를 뺀 이름('중동호흡기증후군'), 끝의
    '감염증'을 뺀 이름('카바페넴내성장내세균목'), 끝의 '증'·'병'을 뺀 세 글자 이상의 줄기('쯔쯔가무시'), 괄호 안 영문
    약어('SFTS', 'CRE 감염증'), 괄호 안 한글 수식어를 앞에 둔 이름('선천성 풍진'), '및'으로 묶인 이름의 각 부분
    ('크로이츠펠트-야콥병'), 그리고 COMMON_NAMES."""
    out = []
    for n in sorted(names):
        out.append((n, n))
        for part in re.split(r"\s+및\s+", n):
            base = re.sub(r"\([^)]*\)", "", part).strip()
            out += [(base, n), (re.sub(r"\s*감염증$", "", base), n)]
            if re.search(r"[^염][증병]$", base) and len(compact(base)) >= 4:
                out.append((base[:-1], n))
            out += [(f"{q} {base}", n) for q in re.findall(r"\(([^)A-Za-z]+)\)", part)]
        for ab in re.findall(r"\(([A-Za-z]+)\)", n):
            out.append((ab, n))
            if n.endswith("감염증"):
                out.append((f"{ab} 감염증", n))
    return out + [(k, n) for k, v in COMMON_NAMES.items() for n in sorted(names) if compact(n) == compact(v)]


def disease_aliases(names) -> dict[str, str | None]:
    """질문에서 찾을 병 이름 표기(compact) → 이름(disease_forms). 둘 이상의 이름에 걸리는 표기는 None(모호: '풍진' 은
    선천성·후천성, '매독' 은 선천성·1기·2기…)."""
    out: dict[str, str | None] = {}
    for form, name in disease_forms(names):
        k = compact(form)
        if len(k) >= 2:
            out[k] = name if out.get(k, name) == name else None
    return out


@lru_cache(maxsize=None)
def _alias_re(k: str) -> re.Pattern:
    """표기(compact) 하나를 원문에서 찾는 식. 네 글자 이상이면 글자 사이의 공백·'@'·가운뎃점·하이픈을 건너뛴다
    ('지카 바이러스 감염증'). 더 짧으면 붙여 쓴 그대로만 찾는다(낱말 경계를 넘어 '건수 두 배'에서 '수두'를 만들지 않게)."""
    return re.compile(r"[\s@·ㆍ-]*".join(map(re.escape, k)) if len(k) >= 4 else re.escape(k), re.I)


def disease_spans(question: str, aliases: dict[str, str | None]) -> list[tuple[int, int, str | None]]:
    """질문에 든 병 이름의 (시작, 끝, 이름). 이름 None 은 모호한 표기다. 겹치는 표기는 긴 것만 센다('B형간염' 안의 '형간염' 따위).
    다른 낱말 안에 든 표기(바로 앞이 한글·영문이고 _GLUE 가 아님: '원숭이두창'이 아닌 낱말 안의 '두창', '텍사스'의
    '사스'), 영문 약어 뒤에 숫자나 '-영문'이 붙은 것('SARS-CoV-2'), 세 글자 이하 표기 뒤에 _AFTER 가 아닌 한글이 붙은 것
    ('수두증'·'수두룩'·'사스코로나바이러스')은 병 이름으로 세지 않고 모호하다고
    표시한다 — 그 낱말을 버린 채 답하지 않게. 영어 낱말 안의 영문 약어('increase' 안의 CRE)는 아예 세지 않는다."""
    spans = sorted(((m.start(), m.end(), k) for k in aliases for m in _alias_re(k).finditer(question)),
                   key=lambda x: (x[0] - x[1], x[0]))   # 긴 것 먼저
    taken = []
    for a, b, k in spans:
        prev, nxt = question[a - 1] if a else "", question[b:b + 1]
        if k.isascii() and (re.match(r"[A-Za-z]", prev) or re.match(r"[A-Za-z]", nxt)):
            continue   # 영어 낱말 안의 약어('increase' 안의 CRE)는 병 이름이 아니다
        if any(a < y and x < b for x, y, _ in taken):
            continue
        tail = re.match(r"[가-힣]*", question[b:]).group(0)
        other = ((re.match(r"[가-힣A-Za-z]", prev) and prev not in _GLUE)
                 or (k[-1:].isascii() and re.match(r"[0-9]|-[A-Za-z]", question[b:b + 2]))   # SARS-CoV-2, SARS2
                 or (len(k) <= 3 and tail and not _AFTER.fullmatch(tail)))   # 수두증·수두룩·사스코로나바이러스
        taken.append((a, b, None if other else aliases[k]))
    return taken


def find_diseases(question: str, aliases: dict[str, str | None]) -> tuple[set, bool]:
    """질문에 든 병 이름 → (이름 집합, 모호한 표기가 있었나)."""
    got = {n for *_, n in disease_spans(question, aliases)}
    return got - {None}, None in got


class GraphAgent:
    def __init__(self, db: Path = DB):
        if not db.exists():
            raise FileNotFoundError(f"그래프 DB 없음: {db} (build_graph.py 먼저)")
        self.con = ladybug.Connection(ladybug.Database(str(db), read_only=True))
        self.diseases = {r[0] for r in self._rows("MATCH (d:DiseaseType) RETURN d.name")}
        self.aliases = disease_aliases(self.diseases)
        # 개인정보 패턴이 사람으로 읽지 않게 가릴 말: 병 이름·별칭과 조문 제목(sql.guard_pii 의 safe_terms)
        titles = {r[0] for r in self._rows("MATCH (a:Article) RETURN a.title") if r[0]}
        self.safe_terms = tuple(sorted({f for f, _ in disease_forms(self.diseases)} | titles, key=len, reverse=True))

    def _rows(self, cypher: str, params: dict | None = None) -> list[list]:
        r = self.con.execute(cypher, params or {})
        out = []
        while r.has_next():
            out.append(r.get_next())
        return out

    # ── 템플릿 ──────────────────────────────────────────────
    def disease_grade(self, disease: str) -> list[dict]:
        return [{"disease": d, "grade": g, "surveillance": s}
                for d, g, s in self._rows(T1, {"name": disease})]

    def disease_definition(self, disease: str) -> list[dict]:
        return [{"disease": d, "article_no": no, "article_title": t}
                for d, no, t in self._rows(T2, {"name": disease})]

    def article_delegations(self, article_no: str) -> list[dict]:
        return [{"law_article": a, "law_title": at, "decree_article": e, "decree_title": et}
                for a, at, e, et in self._rows(T3, {"no": article_no})]

    # ── 라우팅 (규칙; LLM 템플릿 선택은 추후) ────────────────
    def find_diseases(self, q: str) -> tuple[set, bool]:
        """질의에 든 병 이름(별칭은 저장소 이름으로) 집합과 모호한 표기가 있었는지."""
        return find_diseases(q, self.aliases)

    def _find_disease(self, q: str) -> str | None:
        """질의가 지목한 병 하나. 둘 이상이거나 모호한 표기('풍진')면 None — 하나만 골라 답하지 않는다."""
        names, ambiguous = self.find_diseases(q)
        return next(iter(names)) if len(names) == 1 and not ambiguous else None

    def query(self, question: str) -> dict:
        """질의 유형을 규칙으로 판별해 템플릿 선택. 결과+근거 반환.

        매칭 실패 시 paths 빈 목록 → 오케스트레이터가 GRAPH_PATH_NOT_FOUND로.
        """
        art = ARTICLE_RE.search(question)
        disease = self._find_disease(question)

        # 위임/시행령/하위규정 의도 + 조문번호 → T3
        if art and re.search(r"위임|시행령|하위|세부|규정", question):
            no = f"제{art.group(1)}조" + (f"의{art.group(2)}" if art.group(2) else "")
            paths = self.article_delegations(no)
            return {"template": "T3", "paths": paths,
                    "source_ids": [f"시행령 {p['decree_article']}" for p in paths]}
        # 질병 + 정의/근거/조문 → T2
        if disease and re.search(r"정의|근거|조문|규정|어디", question):
            paths = self.disease_definition(disease)
            return {"template": "T2", "paths": paths,
                    "source_ids": [p["article_no"] for p in paths]}
        # 질병 + 급수/분류/신고 → T1
        if disease:
            paths = self.disease_grade(disease)
            return {"template": "T1", "paths": paths,
                    "source_ids": [f"{disease} 급수분류"] if paths else []}
        return {"template": None, "paths": [], "source_ids": []}


if __name__ == "__main__":
    g = GraphAgent()
    print(f"질병 노드 {len(g.diseases)}종")
    cases = [
        "수두는 몇 급 감염병인가",
        "장티푸스의 정의는 어느 조문에 있나",
        "제8조의2가 시행령에 위임한 세부 사항은",
        "제42조 위임 시행령 규정",
    ]
    for q in cases:
        r = g.query(q)
        print(f"\nQ: {q}\n  → {r['template']}, {len(r['paths'])}건")
        for p in r["paths"][:3]:
            print("   ", p)

    assert g.disease_grade("수두")[0]["grade"] == "2", "수두=2급"
    assert g.disease_definition("장티푸스"), "정의 조문 있어야"
    assert g.article_delegations("제8조의2"), "제8조의2 위임 시행령 있어야"
    assert g.query("존재하지않는병 급수")["paths"] == [], "미매칭은 빈 경로"
    print("\ngraph.py self-check OK")
