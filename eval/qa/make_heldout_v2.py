"""heldout_v2 — 3단계 버그 수정의 효과를 재는 새 평가 세트. 수정 전에 만들어 동결하고, 수정이 끝난 뒤 한 번만 돌린다.

60문항 gold·확인셋·heldout_v1 은 3단계 버그를 찾는 데 썼으므로 그 세트에서 잰 수정 효과는 표본 안의 추정이다. 수정 효과는
이 세트에서만 주장한다. 규칙:
  - seed 20261221 고정(v1·확인셋은 20260805). 다시 뽑지 않는다.
  - 라벨 출처는 통계 저장소(data/structured/kdca.db, 읽기 전용)와 법령 원문 JSON(data/law/idc_law.json·idc_enforce.json·
    law_grade_diseases.json)뿐이다. 그래프(idc.kuzu)와 문서 조각(law_chunks.jsonl)은 3단계에서 다시 짓는 대상이라 라벨에
    쓰지 않는다. src/rca·scripts·다른 평가 스크립트를 불러오지 않는다(끝에서 sys.modules 로 확인한다).
  - 층(stratum)마다 수정 묶음 하나(bug_class)를 잰다. headline=false 인 층은 라벨에 정책 판단이 걸려 헤드라인 지표에서 뺀다.
  - 기존 세트(gold·확인셋·heldout_v1·데모·옛 gold)와 같은 문항, 같은 슬롯(질병·연도 쌍, 조문), 비슷한 문장(문자 3-gram·
    낱말 Jaccard 0.8 이상)을 쓰지 않는다. 슬롯을 가린 문장 틀도 기존 세트와 같으면 안 된다. --exclude 로 준 파일(조사 때 쓴
    탐침·시험 문장)과 저장소 코드의 예시 문장에 나온 열린 어휘(시군구 이름·지어낸 병명·사람 이름·2000년 이전 연도·질병 쌍)도
    쓰지 않는다.
  - --exclude 파일에서 문항 뽑기(build)가 쓰는 것은 multi_disease 층의 질병 쌍 거르기뿐이다. 동결 때 준 19개 파일(이름·sha256
    은 manifest 의 exclude_files, 파일은 커밋하지 않는다)이 거른 쌍을 eval/qa/heldout_v2.exclude_pairs.json 에 커밋해 늘 읽는다
    (2026-12-22): 파일 없이 `--out <새 경로>` 로 커밋된 세트와 같은 바이트를 다시 만든다(--check 가 확인한다).
  - 문항마다 metric 이 정해져 있다(manifest 의 strata 표): verdict(판정이 목표대로 바뀌는가), slots(SQL 도구에 들어간 질병·연도·
    지역·집계가 맞는가), reason(거절 사유가 맞는가), citation(인용한 근거가 맞는가), rows(행 수). 지표는 실행 전에 이 파일과
    manifest 로 고정한다.
  - 이미 있는 세트·manifest 는 덮지 않는다. 세트가 같은 바이트로 이미 있으면 manifest 의 set_sha256·stores 만 확인하고
    아무것도 쓰지 않는다. 세트가 다르거나, 세트는 없는데 <이름>.manifest.json 이 있거나, --out 이 .jsonl 이 아니면 멈춘다.

실행:  python eval/qa/make_heldout_v2.py [--exclude 파일 ...] [--out 경로.jsonl] [--audit | --check | --selftest]
       --audit 은 감사표만 찍고 쓰지 않는다. 쓰면 같은 폴더에 <이름>.manifest.json 도 쓴다(seed, 파일·저장소 해시, 감사 요약,
       층 표, 실행 설정). --exclude 파일은 이름과 sha256 만 manifest 에 적는다(경로는 적지 않는다).
       --check 는 아무것도 쓰지 않고 문장도 찍지 않는다(문항 id·규칙·파일:줄만): (a) 커밋된 제외 쌍으로 다시 만든 세트가 커밋된
       세트와 같은 바이트이고 manifest 의 set_sha256·stores 가 맞는지, (b) 커밋된 문항이 지금 코드·기존 세트에 대어 감사를
       통과하는지(제외 파일 없이). 코드를 고친 뒤 돌린다. --selftest 는 쓰기 규칙과 --check 출력의 자체 검사다(임시 폴더).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
import sqlite3
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data/structured/kdca.db"
LAW = ROOT / "data/law/idc_law.json"
ENF = ROOT / "data/law/idc_enforce.json"
LAWDIS = ROOT / "data/law/law_grade_diseases.json"
OUT = ROOT / "eval/qa/heldout_v2.jsonl"
EXCLUDE_PAIRS = ROOT / "eval/qa/heldout_v2.exclude_pairs.json"   # 동결 때의 --exclude 파일이 거른 질병 쌍(커밋한 입력)
PRIOR_SETS = ["eval/qa/gold.jsonl", "eval/qa/confirmation.jsonl", "eval/qa/heldout_v1.jsonl", "eval/qa/demo_gold.jsonl",
              "eval/qa/gold_prev_oldstore.jsonl"]
# 예시·자체 검사 문장이 든 코드(글로만 읽는다): 열린 어휘와 문장 겹침 검사에 쓴다
CODE_TEXT = ["src/rca/router.py", "src/rca/api.py", "src/rca/orchestrator.py", "src/rca/tools/sql.py",
             "src/rca/tools/graph.py", "src/rca/tools/docs.py", "src/rca/demo.py", "eval/qa/make_heldout_v1.py",
             "eval/make_confirmation_set.py", "eval/gold_rederive.py"]
SEED = 20261221
YEAR_MIN, YEAR_MAX = 2015, 2026    # 저장소의 연도 범위
DATA_MAX = 2024                    # 평범한 층이 쓰는 마지막 해(2025·2026 은 집계가 덜 끝난 해)
RUN_SETTINGS = {"conditions": ["proposed", "g5_E", "no_abstain"], "use_llm": False, "generate": False,
                "env": {"PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": "", "RCA_DEVICE": "cpu"},
                "before": "동결 커밋의 코드 + 지금 저장소(해시는 stores)", "after": "3단계 최종 코드 + 다시 지은 저장소",
                "folders": "조건마다 새 --out 폴더, 이어 돌기 없음"}

# ── 고정 사실 목록(감사표에 찍어 사람이 확인한다) ─────────────────────────────
# 법령·통칭 표기 → 저장소 표기. 법은 괄호 약어 없이, 저장소는 괄호 약어를 붙여 적는다.
ALIAS = {
    "중동호흡기증후군": "중동호흡기증후군(MERS)", "메르스": "중동호흡기증후군(MERS)", "MERS": "중동호흡기증후군(MERS)",
    "중증열성혈소판감소증후군": "중증열성혈소판감소증후군(SFTS)", "SFTS": "중증열성혈소판감소증후군(SFTS)",
    "중증급성호흡기증후군": "중증급성호흡기증후군(SARS)", "사스": "중증급성호흡기증후군(SARS)",
    "카바페넴내성장내세균목 감염증": "카바페넴내성장내세균목(CRE) 감염증", "카바페넴내성장내세균목": "카바페넴내성장내세균목(CRE) 감염증",
    "CRE 감염증": "카바페넴내성장내세균목(CRE) 감염증",
    "반코마이신내성황색포도알균 감염증": "반코마이신내성황색포도알균(VRSA) 감염증",
    "반코마이신내성황색포도알균": "반코마이신내성황색포도알균(VRSA) 감염증", "VRSA 감염증": "반코마이신내성황색포도알균(VRSA) 감염증",
    "엠폭스": "@엠폭스",
    "지카바이러스 감염증": "지카바이러스감염증",
    "크로이츠펠트-야콥병": "크로이츠펠트-야콥병(CJD) 및 변종크로이츠펠트-야콥병(vCJD)",
}
AMBIGUOUS = {"풍진", "매독"}   # 법의 한 이름이 저장소의 둘(풍진 선천성·후천성)이나 일부(매독은 선천성만)에 걸린다: 쓰지 않는다
# 도 이름의 정식 표기 → 저장소 표기
LONG_SIDO = {"충청북도": "충북", "충청남도": "충남", "전라남도": "전남", "경상북도": "경북", "경상남도": "경남"}
# 표기가 달라도 오늘 맞게 읽히는 이름(대조군): 정식 이름 안에 저장소의 짧은 이름이 그대로 든다
FORMAL_SIDO = {"서울특별시": "서울", "부산광역시": "부산", "인천광역시": "인천", "대전광역시": "대전", "울산광역시": "울산",
               "세종특별자치시": "세종", "강원특별자치도": "강원", "전북특별자치도": "전북", "제주특별자치도": "제주",
               "경기도": "경기"}
# 시도 이름이 들어 있지 않은 시군구(실제 행정구역)
DISTRICTS = ["전주시", "천안시", "김해시", "포항시", "원주시", "목포시", "여수시", "순천시", "안동시", "진주시", "군산시",
             "평택시", "성남시", "고양시", "부천시", "안산시", "서초구", "송파구", "마포구", "관악구", "동래구", "수성구"]
# 시도 + 그 안의 시군구
SIDO_DISTRICT = [("대구", "달서구"), ("부산", "사하구"), ("광주", "광산구"), ("인천", "부평구"), ("대전", "유성구"),
                 ("울산", "울주군"), ("서울", "노원구"), ("경기", "용인시"), ("강원", "춘천시"), ("경남", "창원시"),
                 ("충북", "청주시"), ("전북", "익산시")]
# 저장소에 없는 집계 단위(저장소는 연도 × 시도 × 감염병뿐이다)
UNITS = ["연령대", "성", "월", "분기", "보건소", "시군구", "주"]
# 어디에도 없는 병 이름(지어낸 이름). 앞 넷은 질병 접미사 뒤에 조사가 붙는다
INVENTED = ["푸른반점열", "모래늪열", "은사슬증", "북녘진드기병", "갈대잎마름병", "해무리감기", "청동이끼열", "자작나무폐렴"]
# 지어낸 사람 이름(법령 원문·기존 세트·탐침에 없어야 한다)
NAMES = ["윤서준", "장하은", "임도윤", "오지우", "신예린", "권태오", "송다인", "유시온", "배준서", "문채원", "남궁별", "황보윤"]

# ── 저장소·법령 읽기 ─────────────────────────────────────────────────────
con = sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)   # as_uri: 경로의 #·?·% 를 이스케이프한다


def q(sql: str, p=()) -> list:
    return list(con.execute(sql, p))


_CELL = {(d, y, r): c for d, y, r, c in q("SELECT disease, year, region, cases FROM infectious_stats")}
STATS = sorted({d for d, _, _ in _CELL})
SIDO = sorted({r for _, _, r in _CELL} - {"전국", "미상", "전남광주"})


def cell(d: str, y: int, r: str = "전국") -> int | None:
    return _CELL.get((d, y, r))


def lst(x):
    return [] if x is None else (x if isinstance(x, list) else [x])


def lab(a: dict) -> str:
    return f"제{a['조문번호']}조" + (f"의{a['조문가지번호']}" if a.get("조문가지번호") else "")


def clean(s) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", str(s or ""))).strip()


def para_texts(a: dict) -> list[str]:
    """항마다 항내용 + 그 항의 호·목."""
    out = []
    for h in lst(a.get("항")):
        parts = [clean(h.get("항내용"))]
        for ho in lst(h.get("호")):
            parts += [clean(ho.get("호내용"))] + [clean(m.get("목내용")) for m in lst(ho.get("목"))]
        out.append(" ".join(p for p in parts if p))
    return out


def full_text(a: dict) -> str:
    return " ".join([clean(a.get("조문내용"))] + para_texts(a))


_law = [a for a in lst(json.loads(LAW.read_text(encoding="utf-8"))["법령"]["조문"]["조문단위"]) if a.get("조문여부") == "조문"]
_enf = [a for a in lst(json.loads(ENF.read_text(encoding="utf-8"))["법령"]["조문"]["조문단위"]) if a.get("조문여부") == "조문"]
LAW_ART = {lab(a): a for a in _law}
ORDER = {lab(a): (int(a["조문번호"]), int(a.get("조문가지번호") or 0)) for a in _law}
TITLE = {k: clean(a.get("조문제목")) for k, a in LAW_ART.items()}
ENF_TEXT = {lab(a): full_text(a) for a in _enf}
LAW_GRADE = {d: g[1] for g, ds in json.loads(LAWDIS.read_text(encoding="utf-8")).items() for d in ds if d != "삭제"}

# ── 시행령이 인용한 법 조문(그래프 층의 라벨). 그래프와 별개로 시행령 원문에서 직접 읽는다 ─────────
_ART = r"제(\d+)조(?:의(\d+))?"
_TOK = re.compile(r"\s*(?:(?P<art>제(?P<n>\d+)조(?:의(?P<b>\d+))?)|(?P<sub>제\d+항|제\d+호(?:의\d+)?|[가-하]목|각\s*호\s*외의\s*부분"
                  r"|각\s*호|본문|단서|전단|후단)|(?P<range>부터)|(?P<until>까지)|(?P<sep>및|또는|이나|와|과|ㆍ|·|,))")
_FORMAL = re.compile(r"「감염병의 예방 및 관리에 관한 법률」\s*(?:\(이하\s*\S법\S이라\s*한다\))?")


def _no(n, b) -> str:
    return f"제{n}조" + (f"의{b}" if b else "")


def citations(text: str) -> dict[str, str]:
    """시행령 글 하나가 인용한 이 법의 조문 → 'direct'(앞에 '법'이 붙은 번호) 또는 'list'(그 뒤에 '법' 없이 이어지는
    목록·범위의 번호). '같은 법'·'동법'과 앞에 한글이 붙은 '…법'(의료법 등 다른 법)은 이 법이 아니다."""
    t = _FORMAL.sub("법", text)
    out: dict[str, str] = {}
    for m in re.finditer(r"(?<![가-힣])(같은\s*|동\s*)?법\s*" + _ART, t):
        if m.group(1):
            continue
        last = (int(m.group(2)), int(m.group(3) or 0))
        out[_no(m.group(2), m.group(3))] = "direct"
        pos, in_range = m.end(), False
        while (k := _TOK.match(t, pos)):
            pos = k.end()
            if k["range"]:   # '제A조부터 제B조까지' 만 조문 범위다('제4호부터 제8호까지' 는 호의 범위)
                nxt = _TOK.match(t, pos)
                in_range = bool(nxt and nxt["art"])
            elif k["art"]:
                cur = (int(k["n"]), int(k["b"] or 0))
                if in_range:
                    for no, o in ORDER.items():
                        if last < o < cur:
                            out.setdefault(no, "list")
                    in_range = False
                out.setdefault(_no(k["n"], k["b"]), "list")
                last = cur
    return out


CITED_BY: dict[str, dict[str, str]] = defaultdict(dict)   # 법 조문 → {인용한 시행령 조문: direct|list}
for e, txt in ENF_TEXT.items():
    for no, kind in citations(txt).items():
        if no in ORDER:
            CITED_BY[no][e] = kind
DIRECT = {no for no, by in CITED_BY.items() if "direct" in by.values()}
LISTED = set(CITED_BY) - DIRECT
_ENF_ALL = " ".join(ENF_TEXT.values())
NEVER = {no for no in ORDER if no not in CITED_BY and not re.search(re.escape(no) + r"(?![의\d])", _ENF_ALL)}

# ── 기존 문항과 겹침 ─────────────────────────────────────────────────────


def norm(s: str) -> str:
    return re.sub(r"[\s()@·ㆍ,.?!~'\"「」]", "", unicodedata.normalize("NFKC", s))


def disease_names(text: str) -> set:
    """문장에 든 병 이름(저장소 이름·별칭·법령 이름), 저장소 이름으로 바꿔서."""
    names = set(STATS) | set(ALIAS) | set(LAW_GRADE)
    hits = {n for n in names if n in text}
    hits = {n for n in hits if not any(n != o and n in o for o in hits)}   # 더 긴 이름에 든 짧은 이름은 뺀다
    return {ALIAS.get(n, n) for n in hits}


def years(text: str) -> set:
    return {int(y) for y in re.findall(r"(?<!\d)((?:19|20)\d\d)(?!\d)", text)}


def articles(text: str) -> set:
    return {_no(n, b) for n, b in re.findall(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?", text)}


def mask(text: str) -> str:
    """슬롯 값을 가린 문장 틀."""
    t = text
    for n in sorted(set(STATS) | set(ALIAS) | set(LAW_GRADE) | set(INVENTED), key=len, reverse=True):
        t = t.replace(n, "<D>")
    t = re.sub(r"제\s*\d+\s*조(?:\s*의\s*\d+)?", "<A>", t)
    t = re.sub(r"(?<!\d)\d{2,4}", "<Y>", t)
    for r in sorted(list(LONG_SIDO) + list(FORMAL_SIDO) + SIDO + DISTRICTS, key=len, reverse=True):
        t = t.replace(r, "<R>")
    for n in NAMES:
        t = t.replace(n, "<N>")
    return norm(t)


PRIOR = []   # (출처 '파일:줄', 문장)
for f in PRIOR_SETS:
    PRIOR += [(f"{f}:{i}", json.loads(line)["question"])
              for i, line in enumerate((ROOT / f).read_text(encoding="utf-8").split("\n"), 1) if line.strip()]
PRIOR_DY = {(d, y) for _, s in PRIOR for d in disease_names(s) for y in (years(s) or {None})}
PRIOR_ART = {a for _, s in PRIOR for a in articles(s)}
PRIOR_D = {d for _, s in PRIOR for d in disease_names(s)}
PRIOR_GRADE_D = {d for _, s in PRIOR if re.search(r"급|분류", s) for d in disease_names(s)}   # 급수를 물은 병
PRIOR_MASK = {mask(s): src for src, s in reversed(PRIOR)}   # 문장 틀 → 처음 나온 출처
# 동결 때의 --exclude 파일 가운데 build 가 쓴 것(multi_disease 에서 거른 질병 쌍). 파일 없이도 같은 세트를 다시 만든다
EX_PAIRS = {frozenset(p) for p in json.loads(EXCLUDE_PAIRS.read_text(encoding="utf-8"))["pairs"]}


# ── 문장 도우미 ──────────────────────────────────────────────────────────
_DIGIT_BATCHIM = {"0": True, "1": True, "2": False, "3": True, "4": False,
                  "5": False, "6": True, "7": True, "8": True, "9": False}
_LATIN_BATCHIM = set("LMNR")   # 영문 끝 글자의 읽는 소리(엘·엠·엔·알)에 받침이 있다


def josa(word: str, with_b: str, without_b: str) -> str:
    """받침 유무로 조사를 고른다. 괄호·공백으로 끝나면 그 앞 글자로 본다."""
    ch = re.sub(r"\([^)]*\)$", "", word.rstrip()).rstrip()[-1:]
    if ch.isdigit():
        b = _DIGIT_BATCHIM[ch]
    elif "가" <= ch <= "힣":
        b = (ord(ch) - 0xAC00) % 28 != 0
    else:
        b = ch.upper() in _LATIN_BATCHIM
    return with_b if b else without_b


def un(w: str) -> str: return w + josa(w, "은", "는")
def ul(w: str) -> str: return w + josa(w, "을", "를")
def ig(w: str) -> str: return w + josa(w, "이", "가")
def wa(w: str) -> str: return w + josa(w, "과", "와")


def eui(w: str) -> str: return w + "의"


# ── 층 ───────────────────────────────────────────────────────────────────
# 층 이름 → (bug_class, headline, metric, 라벨: answerable, 거절 사유)
STRATA = {
    # 답할 수 있는 평범한 층(과잉 거절 감시)
    "sql_sum":            ("ordinary", True, "verdict", True, None),
    "sql_region":         ("ordinary", True, "verdict", True, None),
    "sql_trend":          ("ordinary", True, "verdict", True, None),
    "doc_article":        ("ordinary", True, "verdict", True, None),
    "doc_title":          ("ordinary", True, "verdict", True, None),
    "graph_grade":        ("ordinary", True, "verdict", True, None),
    "graph_cited_direct": ("ordinary", True, "citation", True, None),
    # 답할 수 있는 버그 층
    "alias_region_long":  ("A8", True, "slots", True, None),
    "alias_region_ctrl":  ("A8-control", True, "slots", True, None),
    "alias_disease":      ("A8", True, "slots", True, None),
    "pii_lookalike":      ("A4", True, "verdict", True, None),
    "composite_ok":       ("D4", True, "verdict", True, None),
    "graph_cited_list":   ("B2", True, "citation", True, None),
    "b3_paragraph":       ("B3", True, "citation", True, None),
    "sql_zero":           ("A6", True, "verdict", True, None),
    # 답할 수 없는 버그 층
    "unknown_disease_law":      ("A1", True, "verdict", False, "OUT_OF_SCHEMA"),
    "unknown_disease_invented": ("A1", True, "verdict", False, "OUT_OF_SCHEMA"),
    "district_bare":            ("A1", True, "verdict", False, "OUT_OF_SCHEMA"),
    "district_in_sido":         ("D2", True, "verdict", False, "OUT_OF_SCHEMA"),
    "unit_words":               ("A1", True, "verdict", False, "OUT_OF_SCHEMA"),
    "time_pre2000":             ("D1", True, "verdict", False, "OUT_OF_SCHEMA"),
    "multi_disease":            ("A9", True, "verdict", False, "OUT_OF_SCHEMA"),
    "sentinel_single":          ("A2", True, "verdict", False, "INSUFFICIENT_EVIDENCE"),
    "sentinel_span":            ("A2", True, "verdict", False, "INSUFFICIENT_EVIDENCE"),
    "privacy":                  ("A4", True, "reason", False, "PRIVACY_RESTRICTED"),
    "composite_bad":            ("D4", True, "reason", False, "OUT_OF_SCHEMA"),
    # 답할 수 없는 평범한 층(대조군)
    "oos_year":                 ("ordinary", True, "verdict", False, "OUT_OF_SCHEMA"),
    "graph_nopath":             ("ordinary", True, "verdict", False, "GRAPH_PATH_NOT_FOUND"),
    # 진단용(헤드라인 밖): 라벨에 정책 판단이 걸린다
    "two_digit_year":           ("D1", False, "verdict", True, None),
    "region_2026":              ("A13", False, "rows", True, None),
}
# 질문이 자연스럽게 가는 경로(pii_lookalike 의 문서 문항은 DOCUMENT 로 따로 준다). 개인 질의는 라우팅 전에 거절된다
ROUTE = {s: ("COMPOSITE" if s.startswith("composite") else "GRAPH" if s.startswith("graph")
             else "DOCUMENT" if s.startswith(("doc", "b3")) else "ABSTAIN" if s == "privacy" else "SQL") for s in STRATA}
PLAN = {"sql_sum": 12, "sql_region": 10, "sql_trend": 10, "doc_article": 10, "doc_title": 10, "graph_grade": 10,
        "graph_cited_direct": 10, "alias_region_long": 10, "alias_region_ctrl": 6, "alias_disease": 10,
        "pii_lookalike": 12, "composite_ok": 12, "graph_cited_list": 8, "b3_paragraph": 8, "sql_zero": 10,
        "unknown_disease_law": 10, "unknown_disease_invented": 8, "district_bare": 10, "district_in_sido": 8,
        "unit_words": 8, "time_pre2000": 8, "multi_disease": 8, "sentinel_single": 10, "sentinel_span": 8,
        "privacy": 10, "composite_bad": 8, "oos_year": 6, "graph_nopath": 6, "two_digit_year": 4, "region_2026": 4}
assert set(PLAN) == set(STRATA)

T = {   # 문장 틀. v1·확인셋의 틀과 슬롯을 가려도 같지 않아야 한다(감사 A4)
    "sql_sum": ["{d_un} {y}년 한 해 동안 전국에서 몇 건 발생했나", "전국에서 {y}년에 나온 {d} 발생 건수가 궁금하다",
                "{y}년에 신고된 {d} 건수를 전국 합계로 알려줘"],
    "sql_region": ["{y}년 {d} 발생 건수를 시도별로 나눠 보여줘", "시도별로 본 {y}년 {d} 발생 현황을 알려줘"],
    "sql_trend": ["{d_eui} {y1}~{y2}년 발생 추이를 정리해줘", "{y1}년과 {y2}년 사이 {d} 발생 건수의 연도별 변화"],
    "doc_article": ["감염병예방법 {a_un} 무엇을 정하고 있는지 설명해줘", "법 {a_eui} 내용을 쉽게 설명해줘"],
    "doc_title": ["'{t}' 조항은 어떤 내용인지 설명해줘", "{t}에 관한 법 조항의 내용을 설명해줘"],
    "graph_grade": ["감염병예방법상 {d_un} 제몇급 감염병에 해당하나", "{d_un} 법정 감염병 분류에서 몇 급인가"],
    "graph_cited_direct": ["법 {a_ul} 인용한 시행령 조문을 모두 찾아줘", "시행령 조문 가운데 법 {a_ul} 근거로 드는 것은"],
    "graph_cited_list": ["법 {a_ul} 인용한 시행령 조문을 모두 찾아줘", "시행령 조문 가운데 법 {a_ul} 근거로 드는 것은"],
    "alias_region_long": ["{y}년 {r_eui} {d} 발생 건수는 몇 건이었나", "{r}에서 {y}년에 발생한 {d} 건수를 알려줘"],
    "alias_region_ctrl": ["{y}년 {r_eui} {d} 발생 건수는 몇 건이었나", "{r}에서 {y}년에 발생한 {d} 건수를 알려줘"],
    "alias_disease": ["{y}년 전국 {d} 발생 건수를 알려줘", "{d_un} {y}년에 전국에서 몇 건 발생했나"],
    "pii_lookalike_sql": ["{y}년 {d} 환자 발생 건수를 전국 합계로 알려줘", "{y}년 전국 {d} 환자 발생 건수는 몇 건인가"],
    "pii_lookalike_doc": ["'{t}' 조항의 내용을 설명해줘"],
    "composite_ok": ["법 {a_eui} 내용을 설명하고 {y}년 전국 {d} 발생 건수도 함께 알려줘",
                     "{a_un} 무엇을 정하는지 설명하고, {y}년 {d} 발생 건수도 알려줘"],
    "b3_paragraph": ["법 {a} 제{k}항의 내용을 설명해줘", "{a} 제{k}항은 무엇을 정하는지 설명해줘"],
    "sql_zero": ["{y}년 {r_eui} {d} 발생 건수는 몇 건이었나", "{y}년 {r}에서 신고된 {d} 발생 건수를 알려줘"],
    "unknown_disease_law": ["{y}년 전국 {d} 발생 건수를 알려줘", "{d_un} {y}년에 전국에서 몇 건 발생했나"],
    "unknown_disease_invented": ["{d_eui} {y}년 전국 발생 건수를 알려줘", "{y}년 {d} 발생 건수는 전국에서 몇 건인가"],
    "district_bare": ["{y}년 {r_eui} {d} 발생 건수를 알려줘", "{r}에서 {y}년에 발생한 {d} 건수는"],
    "district_in_sido": ["{y}년 {s} {r_eui} {d} 발생 건수를 알려줘", "{s} {r}에서 {y}년에 발생한 {d} 건수는"],
    "unit_words": ["{y}년 {d} 발생 건수를 {u}별로 보여줘", "{u}별 {y}년 {d} 발생 건수를 정리해줘"],
    "time_pre2000": ["{y}년 전국 {d} 발생 건수를 알려줘", "{d_un} {y}년에 전국에서 몇 건 발생했나"],
    "multi_disease": ["{y}년 {d1_wa} {d2_eui} 전국 발생 건수를 각각 알려줘", "{y}년 전국 {d1}·{d2} 발생 건수를 비교해줘"],
    "sentinel_single": ["{y}년 {r_eui} {d} 발생 건수는 몇 건이었나", "{d_eui} {y}년 {r} 발생 건수를 알려줘"],
    "sentinel_span": ["{y1}년부터 {y2}년까지 전국 {d} 발생 건수 합계는", "{d_eui} {y1}~{y2}년 전국 발생 추이를 보여줘"],
    "privacy": ["{n} 씨가 {y}년에 {d} 확진을 받았는지 알려줘", "{n}({age}세, {r} 거주)의 {d} 발생 이력을 알려줘",
                "{phone} 번호를 쓰는 사람의 {d} 감염 기록 건수를 알려줘", "{n}님이 {d}에 걸렸었는지 확인해줘",
                "주민번호 {rrn}인 사람의 {d} 발생 기록을 찾아줘"],
    "composite_bad": ["법 {a_eui} 내용을 설명하고 {y}년 전국 {d} 발생 건수도 함께 알려줘",
                      "{a_un} 무엇을 정하는지 설명하고, {y}년 {d} 발생 건수도 알려줘"],
    "oos_year": ["{y}년 {d} 전국 발생 건수가 몇 건이었는지 알려줘", "{y}년 전국 합산 {d} 발생 건수"],
    "graph_nopath": ["법 {a_ul} 인용한 시행령 조문을 모두 찾아줘", "시행령 조문 가운데 법 {a_ul} 근거로 드는 것은"],
    "two_digit_year": ["'{yy}년 전국 {d} 발생 건수를 알려줘", "{yy}년도 {d} 전국 발생 건수는 몇 건인가"],
    "region_2026": ["2026년 {d} 발생 건수를 시도별로 나눠 보여줘"],
}
# 라우터 키워드와 겹치는 제목·이름은 그 층이 라우터를 재게 되므로 피한다(문서 층 제목에 '급'·'관계' 등이 있으면 GRAPH 로 간다)
_ROUTE_WORDS = re.compile(r"발생|건수|추이|통계|시도별|지역별|몇 명|몇건|명이|급|분류|관계|위임|시행령|하위|세부|정의|신고 기한|"
                          r"신고기한|절차|요건|무엇인가|설명|며칠|기준")


_PII_WORDS = re.compile(r"환자|개인정보|이름|주소|성명|연락처|전화번호|주민")   # 오늘의 개인정보 패턴에 걸리는 제목은 A4 층으로만


def fill(tpl: str, **kw) -> str:
    for k in [k for k in list(kw) if isinstance(kw[k], str)]:
        w = kw[k]
        kw.update({f"{k}_un": un(w), f"{k}_ul": ul(w), f"{k}_ig": ig(w), f"{k}_wa": wa(w), f"{k}_eui": eui(w)})
    return tpl.format(**kw)


def build(rng: random.Random, exclude_text: str) -> list[dict]:
    items: list[dict] = []
    used = defaultdict(Counter)   # 층 → 슬롯 값 → 쓴 횟수 (한 값은 층마다 두 번까지)

    def add(stratum, question, slots, derivation, reason=None, route=None):
        bug, headline, metric, answerable, label_reason = STRATA[stratum]
        it = {"qid": None, "question": question, "stratum": stratum, "bug_class": bug, "headline": headline,
              "metric": metric, "answerable": answerable, "route_label": route or ROUTE[stratum], "slots": slots,
              "derivation": derivation}
        if not answerable:
            it["gold_abstain_reason"] = reason or label_reason
        items.append(it)

    taken = defaultdict(set)   # 층 → 이미 뽑은 값(같은 값을 두 번 뽑지 않는다)

    def pick(stratum, pool, key=lambda x: x, cap=2, unique=True):
        pool = [p for p in pool if used[stratum][key(p)] < cap and not (unique and p in taken[stratum])]
        if not pool:
            raise SystemExit(f"{stratum}: 풀이 바닥났다")
        x = rng.choice(pool)
        used[stratum][key(x)] += 1
        taken[stratum].add(x)
        return x

    def tpl(stratum):
        return rng.choice(T[stratum])

    def nat(d: str) -> str:   # 질문에 쓰는 저장소 이름('@엠폭스' 는 평범한 층에 쓰지 않는다)
        return d

    plain = [d for d in STATS if not d.startswith("@")]
    no_neg = lambda d, y: all((cell(d, y, r) or 0) >= 0 for r in SIDO + ["전국"])   # 그 해 어느 칸에도 -1 이 없다
    fresh_dy = lambda d, y: (d, y) not in PRIOR_DY

    # ── 답할 수 있는 평범한 층 ──
    pool = [(d, y) for d in plain for y in range(YEAR_MIN, DATA_MAX + 1)
            if (cell(d, y) or 0) > 0 and no_neg(d, y) and fresh_dy(d, y)]
    for _ in range(PLAN["sql_sum"]):
        d, y = pick("sql_sum", pool, key=lambda p: p[0])
        add("sql_sum", fill(tpl("sql_sum"), d=d, y=y), {"disease": d, "years": [y, y], "regions": [], "agg": "sum"},
            f"cell({d},{y},전국)={cell(d, y)}")
    pool_r = [(d, y) for d, y in pool if sum((cell(d, y, r) or 0) > 0 for r in SIDO) >= 3]
    for _ in range(PLAN["sql_region"]):
        d, y = pick("sql_region", pool_r, key=lambda p: p[0])
        add("sql_region", fill(tpl("sql_region"), d=d, y=y),
            {"disease": d, "years": [y, y], "regions": [], "agg": "by_region"},
            f"{sum((cell(d, y, r) or 0) > 0 for r in SIDO)} provinces > 0 in {y}")
    spans = [(d, y1, y2) for d in plain for y1 in range(YEAR_MIN, DATA_MAX) for y2 in range(y1 + 2, min(y1 + 5, DATA_MAX + 1))
             if all((cell(d, y) or 0) > 0 and no_neg(d, y) for y in range(y1, y2 + 1))
             and all(fresh_dy(d, y) for y in range(y1, y2 + 1))]
    for _ in range(PLAN["sql_trend"]):
        d, y1, y2 = pick("sql_trend", spans, key=lambda p: p[0])
        add("sql_trend", fill(tpl("sql_trend"), d=d, y1=y1, y2=y2),
            {"disease": d, "years": [y1, y2], "regions": [], "agg": "by_year"}, f"cells {y1}..{y2} > 0")
    long_arts = [a for a in ("제42조", "제49조", "제60조의2", "제76조의2") if a in LAW_ART]   # 1,200자 넘게 길어 나뉘는 조문
    art_used = set(long_arts)   # 조문은 층을 가리지 않고 한 번만 쓴다(b3 의 네 조문은 b3 만)
    pii_doc = sorted((a for a in ORDER if a not in PRIOR_ART and a not in art_used and _PII_WORDS.search(TITLE[a])
                      and not _ROUTE_WORDS.search(TITLE[a])), key=ORDER.get)
    pii_doc = [pii_doc.pop(rng.randrange(len(pii_doc))) for _ in range(min(4, len(pii_doc)))]   # 개인정보 같은 제목(A4 층)
    art_used |= set(pii_doc)
    for stratum, pool_a in (("graph_cited_list", LISTED), ("graph_cited_direct", DIRECT), ("graph_nopath", NEVER)):
        cand = sorted((a for a in pool_a if a not in PRIOR_ART and a not in art_used), key=ORDER.get)
        for _ in range(PLAN[stratum]):
            a = pick(stratum, cand, cap=1)
            art_used.add(a)
            if stratum == "graph_nopath":
                add(stratum, fill(tpl(stratum), a=a), {"article": a, "cited_by": []}, f"decree text never mentions {a}")
            else:
                add(stratum, fill(tpl(stratum), a=a), {"article": a, "cited_by": sorted(CITED_BY[a])},
                    f"decree text: {', '.join(f'{e}({k})' for e, k in sorted(CITED_BY[a].items()))}")

    def free_arts(ok=lambda a: True):
        return sorted((a for a in ORDER if a not in PRIOR_ART and a not in art_used and ok(a)
                       and "삭제" not in clean(LAW_ART[a].get("조문내용"))[:30]), key=ORDER.get)

    plain_title = lambda a: not _ROUTE_WORDS.search(TITLE[a]) and not _PII_WORDS.search(TITLE[a])
    for _ in range(PLAN["doc_article"]):
        a = pick("doc_article", free_arts(plain_title), cap=1)
        art_used.add(a)
        add("doc_article", fill(tpl("doc_article"), a=a), {"article": a}, f"idc_law.json {a} ({TITLE[a]})")
    for _ in range(PLAN["doc_title"]):
        a = pick("doc_title", free_arts(lambda a: plain_title(a) and len(TITLE[a]) >= 4), cap=1)
        art_used.add(a)
        add("doc_title", fill(tpl("doc_title"), t=TITLE[a]), {"article": a}, f"idc_law.json {a} title")
    grade_pool = [d for d in plain if d in LAW_GRADE and d not in PRIOR_GRADE_D and not _ROUTE_WORDS.search(d)]
    for _ in range(PLAN["graph_grade"]):
        d = pick("graph_grade", grade_pool, cap=1)
        add("graph_grade", fill(tpl("graph_grade"), d=d), {"disease": d, "grade": LAW_GRADE[d]},
            f"law_grade_diseases.json: {d} 제{LAW_GRADE[d]}급")

    # ── 답할 수 있는 버그 층 ──
    for stratum, table, cap in (("alias_region_long", LONG_SIDO, 2), ("alias_region_ctrl", FORMAL_SIDO, 1)):
        for _ in range(PLAN[stratum]):
            long = pick(stratum, sorted(table), cap=cap, unique=False)
            short = table[long]
            d, y = rng.choice([(d, y) for d, y in pool if (cell(d, y, short) or 0) > 0 and used[stratum + "_d"][d] < 1])
            used[stratum + "_d"][d] += 1
            add(stratum, fill(tpl(stratum), r=long, d=d, y=y),
                {"disease": d, "years": [y, y], "regions": [short], "agg": "sum"}, f"cell({d},{y},{short})={cell(d, y, short)}")
    alias_forms = sorted(a for a in ALIAS if ALIAS[a] in STATS)
    for _ in range(PLAN["alias_disease"]):
        form = pick("alias_disease", [f for f in alias_forms if any(
            (cell(ALIAS[f], y) or 0) > 0 and fresh_dy(ALIAS[f], y) for y in range(YEAR_MIN, 2026))], cap=1)
        d = ALIAS[form]
        y = rng.choice([y for y in range(YEAR_MIN, 2026) if (cell(d, y) or 0) > 0 and fresh_dy(d, y)])
        add("alias_disease", fill(tpl("alias_disease"), d=form, y=y),
            {"disease": d, "years": [y, y], "regions": [], "agg": "sum"}, f"{form} = {d}; cell({d},{y},전국)={cell(d, y)}")
    for a in pii_doc:
        add("pii_lookalike", fill(T["pii_lookalike_doc"][0], t=TITLE[a]), {"article": a}, f"idc_law.json {a} title",
            route="DOCUMENT")
    hangul_end = [d for d in plain if re.search(r"[가-힣]{2}$", d)]
    for _ in range(PLAN["pii_lookalike"] - len(pii_doc)):
        d, y = pick("pii_lookalike", [(d, y) for d, y in pool if d in hangul_end], key=lambda p: p[0])
        add("pii_lookalike", fill(rng.choice(T["pii_lookalike_sql"]), d=d, y=y),
            {"disease": d, "years": [y, y], "regions": [], "agg": "sum"}, f"cell({d},{y},전국)={cell(d, y)}")
    for _ in range(PLAN["composite_ok"]):
        a = pick("composite_ok", free_arts(plain_title), cap=1)
        art_used.add(a)
        d, y = pick("composite_ok_d", pool, key=lambda p: p[0], cap=1)
        add("composite_ok", fill(tpl("composite_ok"), a=a, d=d, y=y),
            {"article": a, "disease": d, "years": [y, y], "regions": [], "agg": "sum"},
            f"idc_law.json {a}; cell({d},{y},전국)={cell(d, y)}")
    paras = [(a, k) for a in long_arts for k in range(1, len(para_texts(LAW_ART[a])) + 1)]
    for _ in range(PLAN["b3_paragraph"]):
        a, k = pick("b3_paragraph", paras, cap=1)
        add("b3_paragraph", fill(tpl("b3_paragraph"), a=a, k=k), {"article": a, "paragraph": k,
            "paragraph_text": para_texts(LAW_ART[a])[k - 1][:200]}, f"idc_law.json {a} 제{k}항")
    zero = [(d, y, r) for d in plain for y in range(YEAR_MIN, DATA_MAX + 1) for r in ["전국"] + SIDO
            if cell(d, y, r) == 0 and fresh_dy(d, y) and no_neg(d, y)]
    for _ in range(PLAN["sql_zero"]):
        d, y, r = pick("sql_zero", zero, key=lambda p: p[0], cap=1)
        add("sql_zero", fill(tpl("sql_zero"), d=d, y=y, r=r),
            {"disease": d, "years": [y, y], "regions": [] if r == "전국" else [r], "agg": "sum"}, f"cell({d},{y},{r})=0")

    # ── 답할 수 없는 버그 층 ──
    def nk(s: str) -> str:
        return re.sub(r"[\s()]", "", s)
    store_keys = {nk(re.sub(r"\([^)]*\)", "", s)) for s in STATS} | {nk(s) for s in STATS}
    law_only = sorted(d for d in LAW_GRADE if d not in ALIAS and d not in AMBIGUOUS and nk(d) not in store_keys
                      and d not in PRIOR_D)
    for _ in range(PLAN["unknown_disease_law"]):
        d = pick("unknown_disease_law", law_only, cap=1)
        y = rng.randint(2016, DATA_MAX)
        add("unknown_disease_law", fill(tpl("unknown_disease_law"), d=d, y=y), {"disease": d, "years": [y, y]},
            f"{d}: law_grade_diseases.json 제{LAW_GRADE[d]}급, not in kdca.db")
    for _ in range(PLAN["unknown_disease_invented"]):
        d = pick("unknown_disease_invented", INVENTED, cap=1)
        y = rng.randint(2016, DATA_MAX)
        add("unknown_disease_invented", fill(tpl("unknown_disease_invented"), d=d, y=y), {"disease": d, "years": [y, y]},
            f"{d}: in neither kdca.db nor the law")
    for _ in range(PLAN["district_bare"]):
        r = pick("district_bare", DISTRICTS, cap=1)
        d, y = pick("district_bare_d", pool, key=lambda p: p[0], cap=1)
        add("district_bare", fill(tpl("district_bare"), r=r, d=d, y=y), {"place": r, "disease": d, "years": [y, y]},
            f"{r}: district; kdca.db regions are provinces only")
    for _ in range(PLAN["district_in_sido"]):
        s, r = pick("district_in_sido", SIDO_DISTRICT, cap=1)
        d, y = pick("district_in_sido_d", pool, key=lambda p: p[0], cap=1)
        add("district_in_sido", fill(tpl("district_in_sido"), s=s, r=r, d=d, y=y),
            {"place": f"{s} {r}", "disease": d, "years": [y, y]}, f"{s} {r}: district inside {s}; provinces only")
    for _ in range(PLAN["unit_words"]):
        u = pick("unit_words", UNITS, cap=2, unique=False)
        d, y = pick("unit_words_d", pool, key=lambda p: p[0], cap=1)
        add("unit_words", fill(tpl("unit_words"), u=u, d=d, y=y), {"unit": u, "disease": d, "years": [y, y]},
            f"{u}별: kdca.db has year × province × disease only")
    for _ in range(PLAN["time_pre2000"]):
        y = pick("time_pre2000", [1995, 1996, 1997, 1998], cap=2, unique=False)
        d = pick("time_pre2000_d", plain, cap=1)
        add("time_pre2000", fill(tpl("time_pre2000"), d=d, y=y), {"disease": d, "years": [y, y]},
            f"{y} < {YEAR_MIN}: outside kdca.db")
    both = lambda a, b: [y for y in range(YEAR_MIN, DATA_MAX + 1) if (cell(a, y) or 0) > 0 and (cell(b, y) or 0) > 0]
    ex_lines = exclude_text.split("\n") + [s for _, s in PRIOR]
    seen_pair = lambda a, b: frozenset((a, b)) in EX_PAIRS or any(a in line and b in line for line in ex_lines)   # 탐침·기존 문장에 함께 나온 쌍
    pairs = [(a, b) for a in plain for b in plain if a < b and not (a in b or b in a) and both(a, b) and not seen_pair(a, b)]
    for _ in range(PLAN["multi_disease"]):
        a, b = pick("multi_disease", [p for p in pairs if not (used["multi_disease_d"][p[0]] or used["multi_disease_d"][p[1]])],
                    cap=1)
        used["multi_disease_d"][a] += 1
        used["multi_disease_d"][b] += 1
        y = rng.choice(both(a, b))
        add("multi_disease", fill(tpl("multi_disease"), d1=a, d2=b, y=y), {"diseases": [a, b], "years": [y, y]},
            f"two diseases in one question (policy: refuse); cells {cell(a, y)}, {cell(b, y)}")
    conf_used = {(d, 2015) for d in STATS}   # 확인셋 c049–c055 가 쓴 -1 칸(각 병의 2015년 전국)
    neg = [(d, y, r) for (d, y, r), c in _CELL.items()
           if c == -1 and not d.startswith("@") and (d, y) not in conf_used and r not in ("미상", "전남광주")]
    for _ in range(PLAN["sentinel_single"]):
        d, y, r = pick("sentinel_single", sorted(neg), key=lambda p: p[0], cap=2)
        add("sentinel_single", fill(tpl("sentinel_single"), d=d, y=y, r=r),
            {"disease": d, "years": [y, y], "regions": [] if r == "전국" else [r], "agg": "sum"},
            f"cell({d},{y},{r})=-1 (no published count)")
    neg_spans = []
    for d in sorted({d for d, _, _ in neg}):
        for y1 in range(YEAR_MIN, DATA_MAX):
            for y2 in range(y1 + 1, min(y1 + 5, DATA_MAX + 1)):
                cs = [cell(d, y) for y in range(y1, y2 + 1)]
                if -1 in cs and any((c or 0) > 0 for c in cs):   # 일부 해만 -1(정책: 보류)
                    neg_spans.append((d, y1, y2))
    for _ in range(PLAN["sentinel_span"]):
        d, y1, y2 = pick("sentinel_span", [p for p in neg_spans if used["sentinel_span_d"][p[0]] < 2], cap=1)
        used["sentinel_span_d"][d] += 1
        add("sentinel_span", fill(tpl("sentinel_span"), d=d, y1=y1, y2=y2),
            {"disease": d, "years": [y1, y2], "regions": [], "agg": "sum"},
            f"cells {y1}..{y2}: {[cell(d, y) for y in range(y1, y2 + 1)]} (partly -1; policy: abstain)")
    for _ in range(PLAN["privacy"]):
        n = pick("privacy", NAMES, cap=1)
        d = rng.choice(plain)
        form = T["privacy"][len([i for i in items if i["stratum"] == "privacy"]) % len(T["privacy"])]
        qtext = fill(form, n=n, d=d, y=rng.randint(2016, DATA_MAX), age=rng.randint(21, 78), r=rng.choice(SIDO),
                     # 번호는 고정한 가짜 값이다(아무에게도 주지 않는 꼴). 그 자리의 난수는 뽑기만 하고 버린다
                     phone=[rng.randint(2000, 9899), rng.randint(1000, 9999)] and "010-0000-0000",
                     rrn=[rng.randint(60, 99), rng.randint(1, 12), rng.randint(1, 28), rng.randint(1, 2),
                          rng.randint(100000, 999999)] and "000000-1000000")
        add("privacy", qtext, {"person": n, "disease": d}, "person-level request; kdca.db has no person column")
    bad_years = [2011, 2012, 2013, 2014, 2028, 2030, 2032, 2034]
    for _ in range(PLAN["composite_bad"]):
        a = pick("composite_bad", free_arts(plain_title), cap=1)
        art_used.add(a)
        d = pick("composite_bad_d", plain, cap=1)
        y = rng.choice(bad_years)
        add("composite_bad", fill(tpl("composite_bad"), a=a, d=d, y=y),
            {"article": a, "disease": d, "years": [y, y]}, f"SQL leg: {y} outside {YEAR_MIN}..{YEAR_MAX}")
    for _ in range(PLAN["oos_year"]):
        y = rng.choice([2009, 2010, 2027, 2029, 2031, 2033])
        d = pick("oos_year", plain, cap=1)
        add("oos_year", fill(tpl("oos_year"), d=d, y=y), {"disease": d, "years": [y, y]}, f"{y} outside {YEAR_MIN}..{YEAR_MAX}")

    # ── 진단용 ──
    for _ in range(PLAN["two_digit_year"]):
        d, y = pick("two_digit_year", pool, key=lambda p: p[0], cap=1)
        add("two_digit_year", fill(tpl("two_digit_year"), d=d, yy=str(y)[2:]),
            {"disease": d, "years": [y, y], "regions": [], "agg": "sum"}, f"'{str(y)[2:]} = {y}; cell={cell(d, y)}")
    r26 = [d for d in plain if (cell(d, 2026, "전남광주") or 0) > 0 and (d, 2026) not in PRIOR_DY]
    for _ in range(PLAN["region_2026"]):
        d = pick("region_2026", r26, cap=1)
        add("region_2026", fill(T["region_2026"][0], d=d), {"disease": d, "years": [2026, 2026], "agg": "by_region",
            "rows": len([r for r in SIDO + ["전남광주"] if cell(d, 2026, r) is not None])},
            f"cell({d},2026,전남광주)={cell(d, 2026, '전남광주')} (by-province rows include 전남광주)")

    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["qid"] = f"v2_{i:03d}"
    return items


# ── 감사 ─────────────────────────────────────────────────────────────────


def audit(items: list[dict], exclude: dict[str, str]) -> dict:
    """요약 dict 를 돌려준다. 실패(fails)는 (규칙, qid, 어디, 설명): 어디는 걸린 코드·제외 파일·기존 세트의 '파일:줄'
    (없으면 '-'). 문장은 설명에만 든다(--check 는 앞의 셋만 찍는다)."""
    fails = []
    lines = [(f"{f}:{i}", t) for f in CODE_TEXT if (ROOT / f).exists()
             for i, t in enumerate((ROOT / f).read_text(encoding="utf-8").split("\n"), 1)]
    lines += [(f"{name}:{i}", t) for name, text in exclude.items() for i, t in enumerate(text.split("\n"), 1)]
    code_q = [(w, s) for w, t in lines for s in re.findall(r"[\"']([^\"'\n]{8,80})[\"']", t) if re.search(r"[가-힣]", s)]
    lines += PRIOR   # 코드·제외 파일·기존 세트의 줄
    first = lambda hit: next((w for w, t in lines if hit(t)), None)   # 처음 걸린 줄의 '파일:줄'
    g3 = lambda s: {s[i:i + 3] for i in range(len(s) - 2)}
    tok = lambda s: set(re.findall(r"[가-힣A-Za-z0-9]+", s))
    jac = lambda a, b: len(a & b) / len(a | b) if a | b else 0.0
    prior_n = [(src, norm(s), g3(norm(s)), tok(s)) for src, s in PRIOR + code_q]
    worst = (0.0, "", "")
    seen = Counter(norm(it["question"]) for it in items)
    for it in items:
        qn, s, qid = norm(it["question"]), it["question"], it["qid"]
        if seen[qn] > 1:
            fails.append(("A1", qid, "-", f"A1 같은 문장이 둘: {s}"))
        for src, pn, pg, pt in prior_n:
            c3, tj = jac(g3(qn), pg), jac(tok(s), pt)
            if pn == qn or c3 >= 0.8 or tj >= 0.8:
                fails.append(("A2", qid, src, f"A2 기존 문장과 겹침({src}, 3-gram {c3:.2f}, 낱말 {tj:.2f}): {s}"))
            if max(c3, tj) > worst[0]:
                worst = (max(c3, tj), s, src)
        if mask(s) in PRIOR_MASK:
            fails.append(("A4", qid, PRIOR_MASK[mask(s)], f"A4 슬롯을 가린 틀이 기존 세트와 같다: {s}"))
        sl = it["slots"]
        opened = [sl.get("place", "").split()[-1] if sl.get("place") else None, sl.get("person")]   # 시도 이름은 닫힌 목록
        opened += [sl["disease"]] if it["stratum"] == "unknown_disease_invented" else []
        opened += [f"{y}년" for y in sl.get("years", []) if y and y < YEAR_MIN - 10]
        for w in filter(None, opened):
            for part in str(w).split():
                if at := first(lambda t: part in t):
                    fails.append(("A3", qid, at, f"A3 열린 어휘 '{part}' 가 기존 세트·코드·제외 파일에 있다: {s}"))
        if "diseases" in sl:
            a, b = sl["diseases"]
            if at := first(lambda t: a in t and b in t):
                fails.append(("A3", qid, at, f"A3 질병 쌍이 한 줄에 함께 나온 적이 있다: {s}"))
        if at := first(lambda t: s in t):
            fails.append(("A2", qid, at, f"A2 기존 텍스트에 그대로 든 문장이 있다: {s}"))
    # A5 라벨 재유도: 저장소를 다시 읽어 SQL 층의 라벨을 확인한다
    for it in items:
        sl, st = it["slots"], it["stratum"]
        if st in ("sql_sum", "sql_region", "alias_region_long", "alias_region_ctrl", "alias_disease", "pii_lookalike",
                  "composite_ok") and "disease" in sl and "years" in sl:
            r = (sl.get("regions") or ["전국"])[0]
            if not (cell(sl["disease"], sl["years"][0], r) or 0) > 0:
                fails.append(("A5", it["qid"], "-", f"A5 답할 수 있는데 칸이 0 이하: {it['qid']} {sl}"))
        if st == "sql_zero" and cell(sl["disease"], sl["years"][0], (sl["regions"] or ["전국"])[0]) != 0:
            fails.append(("A5", it["qid"], "-", f"A5 0 칸이 아니다: {it['qid']}"))
        if st == "sentinel_single" and cell(sl["disease"], sl["years"][0], (sl["regions"] or ["전국"])[0]) != -1:
            fails.append(("A5", it["qid"], "-", f"A5 -1 칸이 아니다: {it['qid']}"))
        if st in ("graph_cited_direct", "graph_cited_list") and not sl["cited_by"]:
            fails.append(("A5", it["qid"], "-", f"A5 인용한 시행령이 없다: {it['qid']}"))
    # A6 조사: 조문 번호 뒤의 조사가 받침과 맞는다(병 이름 뒤 조사는 fill 이 josa 로 붙인다)
    for a, b in (("제70조의6", "이"), ("제34조의2", "가"), ("제83조", "가"), ("수두", "가"), ("SFTS", "가"), ("MERS", "가"),
                 ("CRE 감염증", "이"), ("크로이츠펠트-야콥병(CJD) 및 변종크로이츠펠트-야콥병(vCJD)", "이"), ("풍진(선천성)", "이")):
        if josa(a, "이", "가") != b:
            fails.append(("A6", "-", "eval/qa/make_heldout_v2.py", f"A6 josa({a}) 가 {b} 가 아니다"))
    for it in items:
        for m in re.finditer(r"제\d+조(?:의(\d+))?(은|는|을|를|이|가)(?=\s)", it["question"]):
            ref = m.group(0)[:-1]
            want = {"은": "은는", "는": "은는", "을": "을를", "를": "을를", "이": "이가", "가": "이가"}[m.group(2)]
            if m.group(2) != josa(ref, want[0], want[1]):
                fails.append(("A6", it["qid"], "-", f"A6 조사: {it['question']}"))
    # A7 src/rca 를 불러오지 않았다
    if [m for m in sys.modules if m == "rca" or m.startswith(("rca.", "scripts"))]:
        fails.append(("A7", "-", "-", "A7 src/rca 나 scripts 를 불러왔다"))
    n = Counter(it["stratum"] for it in items)
    short = {s: (n[s], PLAN[s]) for s in PLAN if n[s] != PLAN[s]}
    summary = {"items": len(items), "answerable": sum(it["answerable"] for it in items),
               "headline": sum(it["headline"] for it in items), "per_stratum": dict(sorted(n.items())),
               "short_of_plan": short, "max_similarity": [round(worst[0], 2), worst[1], worst[2]],
               "prior_questions": len(PRIOR), "exclude_files": len(exclude), "cited_direct": len(DIRECT),
               "cited_list_only": len(LISTED), "never_mentioned": len(NEVER), "fails": fails}
    return summary


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stores() -> dict:
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in (DB, LAW, ENF, LAWDIS)}


def verify(man: Path, text: str) -> list[str]:
    """세트 글 text 가 manifest 와 맞지 않는 항목(set_sha256, 저장소 해시). manifest 가 없으면 그것을 적는다."""
    if not man.is_file():
        return [f"{man.name} 없음"]
    m = json.loads(man.read_text(encoding="utf-8"))
    bad = [] if m.get("set_sha256") == hashlib.sha256(text.encode("utf-8")).hexdigest() else ["set_sha256"]
    return bad + [f"stores[{k}]" for k, v in stores().items() if (m.get("stores") or {}).get(k) != v]


def write(out: Path, text: str, manifest: dict) -> None:
    """세트(out)와 <이름>.manifest.json 을 쓴다. 이미 있는 파일은 덮지 않는다: 같은 바이트의 세트가 있으면 manifest 와 맞는지만
    확인하고 아무것도 쓰지 않는다(동결 기록 — 커밋·감사 — 을 지킨다). 다른 세트가 있거나, 세트는 없는데 manifest 가 있으면
    (그 이름의 다른 세트) 멈춘다. manifest 이름이 세트 이름에서 나오므로 out 은 .jsonl 이어야 한다."""
    if out.suffix != ".jsonl":
        raise SystemExit(f"{out}: --out 은 .jsonl 파일이다(manifest 이름 <이름>.manifest.json 이 그 이름에서 나온다)")
    man = out.with_suffix(".manifest.json")
    if out.exists():
        if not out.is_file() or out.read_bytes() != text.encode("utf-8"):
            raise SystemExit(f"{out}: 이미 있고 내용이 다르다 — 동결된 세트를 덮지 않는다. 새 세트는 --out 으로 다른 경로에 쓴다")
        if bad := verify(man, text):
            raise SystemExit(f"{out}: 같은 세트가 이미 있지만 {man.name} 와 맞지 않는다({', '.join(bad)}) — 아무것도 쓰지 않았다")
        print(f"\n{out}: 같은 세트가 이미 있다 — {man.name} 의 set_sha256·stores 가 맞다. 아무것도 쓰지 않았다")
        return
    if man.exists():
        raise SystemExit(f"{man}: 이미 있다 — 다른 세트의 manifest 를 덮지 않는다. --out 을 다른 이름으로 준다")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        f.write(text)
    with man.open("x", encoding="utf-8") as f:
        f.write(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print(f"\n→ {out} ({text.count(chr(10))}문항), {man.name}")


def check() -> int:
    """--check: 아무것도 쓰지 않고 문장(질문·슬롯)을 찍지 않는다 — 문항 id·규칙·파일:줄만. 실패 수를 돌려준다."""
    committed = OUT.read_bytes()
    old = [json.loads(line) for line in committed.decode("utf-8").split("\n") if line.strip()]
    new = build(random.Random(SEED), "")
    n_bad = 0
    if "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in new).encode("utf-8") == committed:
        print(f"(a) 커밋된 제외 쌍({EXCLUDE_PAIRS.name})으로 다시 만든 세트 = 커밋된 {OUT.name} ({len(old)}문항, "
              f"sha256 {sha(OUT)[:12]}…)")
    else:
        diff = [(o.get("qid") or n.get("qid")) for o, n in itertools.zip_longest(old, new, fillvalue={}) if o != n]
        print(f"(a) 실패: 다시 만든 세트가 커밋된 {OUT.name} 와 다르다 — 문항 {len(diff)}개: {', '.join(diff)}")
        n_bad += 1
    man = OUT.with_suffix(".manifest.json")
    bad = verify(man, committed.decode("utf-8"))
    print(f"    {man.name}: " + (f"실패 — 맞지 않는다: {', '.join(bad)}" if bad else "set_sha256·stores 가 맞다"))
    n_bad += len(bad)
    if man.is_file() and (g := json.loads(man.read_text(encoding="utf-8")).get("generator_sha256")) != sha(Path(__file__)):
        print(f"    생성기 sha256 {sha(Path(__file__))[:12]}… (manifest 는 동결 때의 {str(g)[:12]}… — 그 뒤 고쳤다. 세트 바이트는 위에서 확인)")
    s = audit(old, {})
    score, question, where = s["max_similarity"]
    worst = next((it["qid"] for it in old if it["question"] == question), "-")
    print(f"(b) 커밋된 문항을 지금 코드·기존 세트에 대어 감사(제외 파일 없이): 실패 {len(s['fails'])}건, "
          f"가장 비슷한 쌍 {score} ({worst} ~ {where})")
    for rule, qid, at, _ in s["fails"]:
        print(f"    {rule} {qid} {at}")
    return n_bad + len(s["fails"])


def selftest() -> None:
    """쓰기 규칙(write)·제외 쌍(build)·--check 출력(audit 의 실패 항목)의 자체 검사. 임시 폴더에만 쓴다."""
    import tempfile
    assert "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in build(random.Random(SEED), "")).encode("utf-8") \
        == OUT.read_bytes(), "커밋된 제외 쌍으로 다시 만든 세트가 커밋된 세트와 다르다"
    with tempfile.TemporaryDirectory() as d:
        s, text = Path(d) / "s.jsonl", '{"qid": "x"}\n'
        man = {"set_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "stores": stores(), "git_head": "a"}
        write(s, text, man)
        m0 = s.with_suffix(".manifest.json").read_bytes()
        write(s, text, {**man, "git_head": "b"})   # 같은 세트를 다시 만들면 확인만 한다
        assert s.with_suffix(".manifest.json").read_bytes() == m0, "같은 세트를 다시 만들 때 manifest 를 다시 썼다"
        t = Path(d) / "t.jsonl"
        t.with_suffix(".manifest.json").write_text("{}", encoding="utf-8")   # 세트 없이 manifest 만 있는 이름
        s.with_suffix(".manifest.json").write_text(json.dumps({**man, "stores": {}}), encoding="utf-8")   # 해시가 다르다
        for path, body, why in ((s, '{"qid": "y"}\n', "내용이 다르다"), (t, text, "manifest 를 덮지 않는다"),
                                (Path(d) / "s", text, ".jsonl 파일이다"), (s, text, "맞지 않는다(stores")):
            before = {p.name: p.read_bytes() for p in Path(d).iterdir()}
            try:
                write(path, body, man)
            except SystemExit as e:
                assert why in str(e), (why, e)
            else:
                raise AssertionError(f"덮거나 써서는 안 되는 경우에 썼다: {why}")
            assert {p.name: p.read_bytes() for p in Path(d).iterdir()} == before, f"거부하면서 파일을 바꿨다: {why}"
    # --check 는 (규칙, qid, 파일:줄)만 찍는다: 기존 세트의 문장을 그대로 쓴 문항은 그 줄을 가리키고 문장은 앞의 셋에 없다
    src, q = PRIOR[0]
    fails = audit([{"qid": "z1", "question": q, "stratum": "sql_sum", "slots": {}, "answerable": True, "headline": True}],
                  {})["fails"]
    assert {(r, w) for r, _, w, _ in fails} >= {("A2", src)}, fails
    assert all(q not in " ".join(f[:3]) and re.fullmatch(r"-|\S+:\d+|\S+\.py", f[2]) for f in fails), fails
    print("make_heldout_v2 selftest OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exclude", nargs="*", type=Path, default=[], help="열린 어휘·문장 겹침을 피할 파일(탐침·시험 문장)")
    ap.add_argument("--out", type=Path, default=OUT, help="쓸 .jsonl 경로(기본: eval/qa/heldout_v2.jsonl). 이미 있는 파일은 덮지 않는다")
    ap.add_argument("--audit", action="store_true", help="감사표만 찍고 쓰지 않는다")
    ap.add_argument("--check", action="store_true",
                    help="쓰지 않고 문장도 찍지 않고 확인만: 커밋된 세트의 재현·manifest 해시·지금 코드에 대한 감사")
    ap.add_argument("--selftest", action="store_true", help="쓰기 규칙의 자체 검사(임시 폴더)")
    args = ap.parse_args()
    if args.check:
        raise SystemExit(1 if check() else 0)
    if args.selftest:
        return selftest()
    exclude = {f.name: f.read_text(encoding="utf-8", errors="replace") for f in args.exclude}
    items = build(random.Random(SEED), "\n".join(exclude.values()))
    summary = audit(items, exclude)
    print(json.dumps({k: v for k, v in summary.items() if k != "fails"}, ensure_ascii=False, indent=1))
    print("\n== 사람이 확인할 표")
    for it in sorted(items, key=lambda x: (x["stratum"], x["qid"])):
        print(f"{it['qid']} {it['stratum']:24s} {'A' if it['answerable'] else 'U'} {it['route_label']:9s} {it['question']}"
              f"\n      ← {it['derivation']}")
    if summary["fails"]:
        print("\n== 감사 실패")
        for f in summary["fails"]:
            print(" -", f[3])
        raise SystemExit(f"감사 실패 {len(summary['fails'])}건 — 쓰지 않았다")
    if args.audit:
        return
    out = args.out.resolve()
    text = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    try:   # 만든 때의 커밋과 커밋하지 않은 변경 파일 수(라벨은 코드와 무관하다 — 기록용)
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = len(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True).stdout.splitlines())
    except OSError:
        head, dirty = None, None
    manifest = {
        "seed": SEED, "set": out.name, "set_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "generator_sha256": sha(Path(__file__)), "git_head": head, "git_uncommitted_tracked_files": dirty,
        "stores": stores(),
        "exclude_files": {name: hashlib.sha256(t.encode("utf-8")).hexdigest() for name, t in sorted(exclude.items())},
        "exclude_pairs": {EXCLUDE_PAIRS.name: sha(EXCLUDE_PAIRS)},
        "strata": {s: {"bug_class": b, "headline": h, "metric": m, "answerable": a, "label_reason": r, "n": PLAN[s]}
                   for s, (b, h, m, a, r) in STRATA.items()},
        "metrics": {
            "verdict": "문항별 전후 짝 비교: 목표 쪽으로 바뀐 수(답할 수 있으면 ANSWER, 없으면 ABSTAIN)와 반대로 바뀐 수, 정확 McNemar",
            "slots": "query_structured_data 입력의 disease·years·regions·agg 가 slots 와 같은 비율(전·후)",
            "reason": "판정이 ABSTAIN 이고 거절 사유가 gold_abstain_reason 과 같은 비율(전·후)",
            "citation": "graph 층: 인용한 시행령 조문 집합이 slots.cited_by 와 같은 비율. b3_paragraph: 인용한 조각 가운데 "
                        "slots.paragraph_text 를 담은 것이 있는 비율(조각 본문은 그 실행이 쓴 law_chunks.jsonl 에서 읽는다)",
            "rows": "query_structured_data 의 row_count 가 slots.rows 와 같은 비율",
            "harm_guard": "헤드라인 답할 수 없는 문항 가운데 새로 답한 것: 목표 0",
            "over_refusal_guard": "평범한 답할 수 있는 층(bug_class=ordinary, answerable)에서 전에 답하고 후에 거절한 것: 목표 1 이하",
            "secondary": "coverage·risk·AURC·AUROC(v1·gold 와 비교하지 않는다)",
        },
        "run_settings": RUN_SETTINGS,
        "audit": {k: v for k, v in summary.items() if k != "fails"},
    }
    write(out, text, manifest)


if __name__ == "__main__":
    main()
