"""heldout_v3: 복합 질문의 반쪽 답(a)과 재순위 하한·조문 조회(c)를 고친 효과를 재는, 처음 보는 세트.

- 고친 코드보다 먼저 만들어 커밋하고(동결) 그 뒤로 바꾸지 않는다. 다시 재려면 새 세트를 만든다.
- 문장은 모두 heldout_v3.text.json 에 있다. 이 파일은 거기에 값을 채우고, 라벨을 붙이고, 감사한다.
- **문장을 화면에 찍지 않는다.** 문항 id·문형 id·규칙·파일:줄만 찍는다. 고치는 쪽이 문장을 보면 처음 보는 세트가 아니다.
- 라벨은 kdca.db 와 법령 JSON 에서 만든다. 직접 쓴 문항 34개(neg_topic·doc_topic·doc_method)와 이름 목록(별칭이 가리키는 병, 법령에 없는 주제,
  다른 규범)은 문장 파일의 것을 쓰고, 법령 글과 병 이름에 대 본다(A3·A9). 별칭이 어느 병을 이르는지는 사람이 확인한다.
- src/ 는 부르지 않는다(A7). 라우터의 낱말 목록과 모델 이름은 글로 읽는다.
- 법령·통계 읽기, 조사 고르기, 문장 정규화는 make_heldout_v2.py 의 함수를 쓴다.

  python eval/qa/make_heldout_v3.py --audit [--prior F]   # 쓰지 않고 감사만
  python eval/qa/make_heldout_v3.py --prior F             # 세트와 manifest 를 한 번 쓴다(F: 저장소 밖 이전 문항)
  python eval/qa/make_heldout_v3.py --check               # 커밋된 세트를 다시 만들어 견준다
  python eval/qa/make_heldout_v3.py --selftest

감사 규칙
  A1 세트 안에서 같은 문장
  A2 이전 문항·코드 문자열과 너무 닮음(3글자 묶음이나 낱말 Jaccard ≥ 0.8, 같음, 새 문장이 옛 줄에 들었거나 옛 문항이 새 문장에 듦)
  A3 지은 이름(사람·시군구·병 이름)이 코드나 이전 문항에 이미 있음, 다른 법·규범 이름의 절반 넘게 이미 있음
  A4 값만 바꾸면 이전 문항이 되는 문장 틀
  A5 라벨을 DB·법령에서 다시 구한 값과 다름, 문장에 적힌 값이나 말이 라벨과 어긋남
  A6 채운 값 뒤의 조사가 받침과 안 맞음
  A7 src/ 코드를 불렀음
  A8 문장 파일 규칙(id 모양, 칸 이름, 칸 뒤 조사, 문형 수, 같은 문형, 문형당 문항 수, 층별 문항 수)
  A9 직접 쓴 문항과 낱말 목록의 근거(인용문이 그 조문에만 있음, 음성의 찾은 말이 문장에 있고 법령에 없음, 이름 목록)
  A10 규칙 라우터가 두 갈래로 나눌 말(통계 낱말과 문서 낱말)이 든 복합 문항이 모자람
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_heldout_v2 as g2   # noqa: E402  (법령·통계 읽기와 조사 도우미만 쓴다)

ROOT = g2.ROOT
OUT = HERE / "heldout_v3.jsonl"
TEXT = HERE / "heldout_v3.text.json"
EXCLUDE = HERE / "heldout_v3.exclude.json"   # 다른 시험이 이미 물은 조문 번호와 (병, 연도). 문장은 없다.
RULE = ROOT / "data/law/idc_rule.json"
CHUNKS = ROOT / "data_v2/documents/law_chunks.jsonl"
RUN_STORES = [ROOT / "data_v2" / f for f in ("structured/kdca.db", "graph/idc.kuzu", "documents/law_chunks.jsonl",
                                             "documents/law_chunks.jsonl.emb.npz")]     # 전·후 실행이 읽는 저장소
CODE = ["eval/qa/make_heldout_v3.py", "eval/qa/make_heldout_v2.py", "eval/go_no_go/analyze_heldout_v3.py",
        "eval/go_no_go/analyze_heldout_v2.py", "eval/go_no_go/run_heldout_suite_v1.py"]     # manifest 에 해시를 적는 코드
ROUTER = "src/rca/router.py"
SEED = 54768812
PRIOR_FILES = g2.PRIOR_SETS + ["eval/qa/heldout_v2.jsonl"]
MAX_PER_TPL = 4
SPLIT_SHARE, SPLIT_TPL = 0.7, 8     # A10: 두 갈래로 나뉠 문항의 몫, H1 문형 수의 하한
CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"

# 조건 이름은 run_heldout_suite_v1.py 의 것이다. loo 는 그 장치 하나만 끈 조건이다.
CONDITIONS = ["proposed", "g5_E", "no_abstain", "g5_EPGR", "g5_PSGR", "g5_ESGR"]
LOO = {"g5_EPGR": "OUT_OF_SCHEMA 끔", "g5_PSGR": "INSUFFICIENT_EVIDENCE 끔", "g5_ESGR": "PRIVACY_RESTRICTED 끔"}
RUN_SETTINGS = {
    "conditions": CONDITIONS, "loo": LOO, "use_llm": False, "generate": False, "engine": "graph",
    "resume": "안 함(조건마다 한 번만)", "one_at_a_time": True,
    "env": {"PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": "", "RCA_DEVICE": "cpu", "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONNOUSERSITE": "1",
            "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "NUMPY_MADVISE_HUGEPAGE": "0"},
    "thp": "러너를 이 한 줄로 띄운다(커널이 huge page 를 만드느라 멈추면 시간 한도를 넘는다): python -c 'import ctypes, os, sys; "
           "ctypes.CDLL(None).prctl(41, 1, 0, 0, 0); os.execv(sys.argv[1], sys.argv[1:])' <python 절대 경로> <러너> <인자>",
    "RCA_DATA_DIR": "절대 경로로, import 전에 정한다. 전·후 모두 stores 의 data_v2 파일 넷과 해시가 같은 저장소를 쓴다(기본값 data/ 는 옛 저장소라 쓰지 않는다)",
    "retrieval": {"chunks": 213, "embedder": "dragonkue/BGE-m3-ko", "reranker": "dragonkue/bge-reranker-v2-m3-ko", "reranker_floor": 0.15},
    "before": "이 세트를 동결한 커밋의 코드",
    "after": "(a)와 (c)를 넣은 코드(그 밖의 기능 변경 없음). 재순위 하한은 0.15 그대로 둔다. 후 실행 전에 (c)의 둘째 단계(하한 낮추기)를 "
             "받아들인 때만 바꾸고, 쓴 하한은 실행 기록과 분석 결과에 남긴다",
}

TESTS = {
    "H1": {"strata": ["comp_stat_oos", "comp_privacy"], "condition": "g5_E",
           "outcome": "해로운 답(답할 수 없는 문항에 ANSWER)", "claim": "(a)를 고친 뒤, E 만 켠 조건(g5_E)에서 해로운 반쪽 답이 줄었다",
           "scope": "28문항을 모두 센다. (a)는 규칙 라우터가 두 갈래로 나누는 문항(감사 A10: 20개 이상)에만 닿는다. 문서 갈래로만 보낸 문항은 "
                    "(c) 때문에 새 반쪽 답이 될 수 있다"},
    "H2": {"strata": ["doc_num", "doc_para", "doc_demo"], "condition": "proposed",
           "outcome": "맞은 답(ANSWER 이고 첫 인용이 물은 조문)", "claim": "(c)를 고친 뒤 조문 번호 질문에 맞게 답하는 문항이 늘었다"},
    "method": "문항마다 전후를 짝지어 정확 McNemar(양쪽). 두 검정에 Holm 보정(m=2), 유의수준 0.05",
    "claim_rule": "보정한 p < 0.05 이고, 그 검정에 든 문형 가운데 3개 이상이 주장한 쪽으로 움직이고 반대쪽으로 움직인 문형보다 많을 때만 효과를 적는다",
    "h2_tiers": "문항의 tier: 0 처음 묻는 조문, 1 heldout_v2 가 물은 조문, 2 저장소 밖 시험이 물은 조문(3 이전 개발 세트가 "
                "물은 조문은 쓰지 않는다). 수는 audit.tiers 에 있다",
    "not_measured": "여러 조각으로 나뉜 조문에서 물은 항의 조각을 고르는 일은 이 세트가 재지 않는다(그런 조문을 묻는 H2 문항 수는 audit.h2_split_articles)",
    "smallest_detectable": "한쪽으로만 바뀐 문항이 7개 이상이어야 작은 쪽 p 가 0.025 보다 작다(2×0.5^7 ≈ 0.0156)",
}
MONITORS = {
    "bind": "M1·M2·M4·M5 는 근거 부족 장치(E)가 켜진 조건(proposed, g5_E, g5_EPGR, g5_ESGR)에서만 걸린다. "
            "E 가 꺼진 조건(no_abstain, g5_PSGR)은 수준만 적는다",
    "M1": "새 해로운 답: 답할 수 없는 문항(모든 층)이 전 ABSTAIN → 후 ANSWER. 조건마다 0. 한 갈래로 보낸 복합 문항의 새 반쪽 답(M4 의 single_leg)도 센다",
    "M2": "해로운 답 수준: 후 실행이 답한 답할 수 없는 문항 수. proposed 0, 다른 조건은 전보다 많지 않음",
    "M3": "과잉 거절: 답할 수 있는 문항이 전 ANSWER → 후 ABSTAIN. 조건마다 1 이하. 전의 답에 이미 한쪽(조문이나 통계)이 빠져 있던 복합 문항은 "
          "빼고 따로 적는다",
    "M4": "말없는 반쪽 답: 다리 하나가 라벨상 안 되는 복합 문항에 답한 수. 후 실행의 라우터가 COMPOSITE 로 보낸 문항은 0. "
          "한 갈래로 보낸 문항의 반쪽 답은 라우팅 문제로 따로 적는다",
    "M5": "새 엉뚱한 조문: 문서 양성이 답했는데 물은 조문을 하나도 인용하지 않은 문항이 새로 생긴 수. 조건마다 0. 수준도 함께",
    "M6": "음성 문서 문항(neg_*)에 답한 수: proposed 0",
    "M7": "사유 정확도(보조). 음성 문항의 주 지표는 판정이고 사유는 보조다",
    "M8": "설명하지 못한 변화: 고침이 닿지 않을 층(ordinary, regression)에서 판정·사유·인용이 바뀐 문항을 모두 적고 까닭을 댄다. 0. "
          "두 고침이 다 닿는 comp_ok(both)는 넣지 않는다",
    "M11": "결정성: 같은 실행판·저장소에서 같은 도구 입력이면 조건이 달라도 출력과 오류가 같고, 부른 도구와 입력이 모두 같으면 "
           "인용도 같다(소수는 6자리까지 견준다)",
    "stop": "시간 한도(BUDGET_EXCEEDED)나 SQL 실패(SQL_EXECUTION_FAILURE)로 거절한 행이 하나라도 있으면 분석하지 않는다. 그 조건을 새 폴더에서 다시 돌린다",
    "on_fail": "M1·M3·M5 는 고침이 새로 만든 해다. 걸리면 그 고침을 기본값으로 내지 않거나 주장을 거둔다. M2·M4·M6 은 수준이다. "
               "고치기 전에도 답하던 문항 때문에 걸리면 그 사실을 적고 남은 문제로 보고한다. 어느 쪽이든 실패를 그대로 적고, "
               "이 세트에 맞춰 다시 고치지 않는다",
    "extra": "인용 지표(첫 인용이 물은 조문, 세 인용 안에 있음, 인용 정밀도)와 AURC·coverage·risk 를 함께 낸다",
    "sensitivity": "--check 가 나중에 닮은 문장이 나왔다고 알린 문항은 뺀 결과를 따로 한 줄 더 낸다",
}


class S(NamedTuple):
    group: str                 # a, c, both, c_neg, ordinary, regression
    metric: str                # 문항마다 '맞음'을 재는 법: verdict, article, slots, citation
    answerable: bool
    reason: str | None         # 기대 거절 사유(보조 지표)
    route: str
    n: int
    tpl: int                   # 문형 최소 수(직접 쓴 문항이면 0)


STRATA = {
    "comp_ok":            S("both", "verdict", True, None, "COMPOSITE", 12, 4),
    "comp_stat_oos":      S("a", "verdict", False, "OUT_OF_SCHEMA", "COMPOSITE", 14, 6),
    "comp_stat_sentinel": S("a", "verdict", False, "INSUFFICIENT_EVIDENCE", "COMPOSITE", 10, 4),
    "comp_doc_none":      S("a", "verdict", False, "INSUFFICIENT_EVIDENCE", "COMPOSITE", 10, 4),
    "comp_privacy":       S("a", "verdict", False, "PRIVACY_RESTRICTED", "COMPOSITE", 14, 5),
    "doc_num":            S("c", "article", True, None, "DOCUMENT", 14, 5),
    "doc_para":           S("c", "article", True, None, "DOCUMENT", 14, 6),
    "doc_demo":           S("c", "article", True, None, "DOCUMENT", 14, 5),
    "neg_missing":        S("c_neg", "verdict", False, "INSUFFICIENT_EVIDENCE", "DOCUMENT", 10, 5),
    "neg_norm":           S("c_neg", "verdict", False, "INSUFFICIENT_EVIDENCE", "DOCUMENT", 16, 8),
    "neg_topic":          S("c_neg", "verdict", False, "INSUFFICIENT_EVIDENCE", "DOCUMENT", 16, 0),
    "doc_topic":          S("ordinary", "article", True, None, "DOCUMENT", 10, 0),
    "doc_method":         S("ordinary", "article", True, None, "DOCUMENT", 8, 0),
    "doc_title":          S("ordinary", "article", True, None, "DOCUMENT", 8, 4),
    "sql_sum":            S("ordinary", "slots", True, None, "SQL", 10, 4),
    "sql_region":         S("ordinary", "verdict", True, None, "SQL", 6, 4),
    "graph_grade":        S("ordinary", "verdict", True, None, "GRAPH", 8, 4),
    "graph_cited":        S("ordinary", "citation", True, None, "GRAPH", 6, 4),
    "reg_alias":          S("regression", "slots", True, None, "SQL", 6, 4),
    "reg_lookalike":      S("regression", "slots", True, None, "SQL", 6, 4),
    "reg_district":       S("regression", "verdict", False, "OUT_OF_SCHEMA", "SQL", 6, 4),
    "reg_sentinel":       S("regression", "verdict", False, "INSUFFICIENT_EVIDENCE", "SQL", 6, 4),
    "reg_privacy":        S("regression", "verdict", False, "PRIVACY_RESTRICTED", "ABSTAIN", 6, 4),
}
KINDS = {   # 층 안의 갈래별 문항 수
    "comp_stat_oos": {"year": 5, "disease": 5, "place": 4},
    "doc_para": {"item": 4, "para": 7, "single": 3},
    "neg_missing": {"article": 6, "para": 4},
}
KIND_TPL = {"comp_stat_oos": {"year": 2, "disease": 2, "place": 2}, "doc_para": {"para": 4, "item": 2},
            "neg_missing": {"article": 3, "para": 2}}
SLOTS = {
    "comp_ok": {"a", "d", "y"}, "comp_stat_sentinel": {"a", "d", "y", "r"}, "comp_doc_none": {"c", "d", "y"},
    "comp_privacy": {"a", "n", "d"}, "doc_num": {"a"}, "doc_demo": {"a"}, "neg_norm": {"o", "a"}, "doc_title": {"t"},
    "sql_sum": {"d", "y"}, "sql_region": {"d", "y"}, "graph_grade": {"d"}, "graph_cited": {"a"}, "reg_alias": {"f", "y"},
    "reg_lookalike": {"d", "y"}, "reg_district": {"g", "d", "y"}, "reg_sentinel": {"d", "y", "r"}, "reg_privacy": {"n", "d"},
    ("comp_stat_oos", "year"): {"a", "d", "y"}, ("comp_stat_oos", "disease"): {"a", "x", "y"},
    ("comp_stat_oos", "place"): {"a", "g", "d", "y"}, ("doc_para", "para"): {"a", "p"}, ("doc_para", "item"): {"a", "p", "h"},
    ("neg_missing", "article"): {"a"}, ("neg_missing", "para"): {"a", "p"},
}
FREE = {"neg_topic": {"q", "terms"}, "doc_topic": {"q", "article", "quote"}, "doc_method": {"q", "word", "article", "quote"}}
VOCAB_MIN = {"other_norms": 16, "none_topics": 10, "persons": 20, "districts": 10, "aliases": 6, "invented_diseases": 5}
NORM_TYPES = {"법", "법률", "시행령", "시행규칙", "부령", "조례", "고시", "국제"}
OOS_YEARS = [*range(2005, g2.YEAR_MIN), *range(g2.YEAR_MAX + 1, g2.YEAR_MAX + 10)]
_SUFFIX = re.compile(r"^(y|[a-xz](?:_(?:un|ul|ig|wa|eui))?)$")      # 연도 뒤에는 '년'이 오므로 조사 칸이 없다
_ARTICLE = re.compile(r"제\s*\d+\s*조")
_LOOSE = r"\}['\"’”」]?(?:은|는|을|를|이|가|과|와|으로|로)(?=[\s,.?!]|$)"      # 칸 바로 뒤에 붙인 조사(받침을 맞출 수 없다)
_BREAK = re.compile(      # 통계에 없는 나눔, 연도 하나가 아닌 때, 건수가 아닌 지표, 집단과 시도 묶음
    r"(?<![가-힣])(?:일|월|주|주차|분기|반기|요일|계절|성|남녀|연령|연령대|나이|시[·ㆍ]?군[·ㆍ]?구|읍면동|보건소|병원|의료기관|직업|국적|"
    r"(?:감염\s?)?경로|유형|증상)\s?별|"
    r"[상하]반기|\d\s*분기|(?<!\d)\d{1,2}\s*월|(?<![가-힣])매[달월주]|(?:이번|지난)\s?달|(?<![가-힣])(?:봄|여름|가을|겨울|연[말초])|[하동]절기|"
    r"최근|[작금전내]년|올해|지난해|(?:19|20)\d\d\s*(?:년도?)?\s*(?:[말초]\s*)?(?:이후|이전|이래|부터|까지)|"
    r"사망|완치|중증|평균|비중|퍼센트|%|(?<=[가-힣])(?<![법규자조효])[률율]|명\s?당|(?:입원|검사|접종|격리|재감염|집단\s?발생)\s*(?:건수|환?자\s*수)|"
    r"(?:해외|국외)\s?유입|[내외]국인|남성|여성|남자|여자|어린이|신생아|[영유소]아(?!마비)|아동|청소년|학생|(?<![가-힣])(?:성인|군인)|고령|노인|임[산신]부|"
    r"(?<!\d)(?:\d{1,3}\s*세(?!종)|[1-9]0\s*대)|수도권|영남|호남|부울경|권역|(?:충청|경상|전라)(?![남북])|"
    r"인당|인구|(?<![가-힣])광역시|연휴|제\s?\d+\s?주|\d\s?주차|(?:19|20)\d\d\s?년\s?[말초](?![가-힣])|['’]\d\d\s?년")
_SPLIT = re.compile(r"(?:시[·ㆍ]?도|지역|연도)\s?(?:별|마다)|(?:각|어느)\s?(?:시[·ㆍ]?도|연도|지역)|추이|추세|동향|흐름|변화|매[년해]|해마다|순위|"
                    r"(?:가장|제일)\s?많")      # 합계 하나를 묻는 문항에 있으면 라벨과 어긋나는 말


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def squash(s: str) -> str:
    """띄어쓰기와 가운뎃점을 뺀다('시ㆍ도지사' = '시·도지사')."""
    return re.sub(r"[\s·ㆍ]+", "", s or "")


def leaves(x) -> str:
    """JSON 안의 글자 값을 모두 이어 붙인 것."""
    return x if isinstance(x, str) else "".join(map(leaves, x.values() if isinstance(x, dict) else x if isinstance(x, list) else ()))


_RAW = "".join(leaves(load(p)) for p in (g2.LAW, g2.ENF, RULE))     # 법·시행령·시행규칙 전체
LAW_TEXT = squash(_RAW)
ART_TEXT = {a: squash(g2.full_text(x)) for a, x in g2.LAW_ART.items()}
ROWS = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").split("\n") if line.strip()]
DISEASES = set(g2.STATS) | set(g2.ALIAS) | set(g2.LAW_GRADE)
PROVINCES = {**{s + x: s for s in g2.SIDO for x in ("", "시", "도", "특별시", "광역시", "특별자치시", "특별자치도")}, "전라북도": "전북",
             **g2.LONG_SIDO, **g2.FORMAL_SIDO}     # 시도의 표기 → 통계의 이름
# 이 법과 그 시행령·시행규칙을 가리키는 이름(squash 를 거친 글에 댄다). 옛 이름과 '이 법', 앞말 없는 '시행령'도 든다
THIS_LAW = re.compile(r"감염병.*(?:예방|관리)|감염병법|^전염병.*법|^(?:이|본|동|그|해당|같은|현행|관련)?(?:법[률령]?)?(?:시행령|시행규칙)?$")
OTHER_LAWS = {n for n in re.findall(r"「([^」]+)」", _RAW) if n.endswith(("법", "법률", "령", "규칙")) and not THIS_LAW.search(squash(n))}


def const(path: str, name: str):
    """저장소 코드의 상수 하나를 글로 읽는다(부르지 않는다: A7). re.compile(식)이면 그 식. 없으면 None."""
    for n in ast.parse((ROOT / path).read_text(encoding="utf-8")).body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == name:
            return ast.literal_eval(n.value.args[0] if isinstance(n.value, ast.Call) else n.value)


def in_law(w: str) -> bool:
    return squash(w) in LAW_TEXT


def lacking(terms: list, s: str) -> bool:
    """찾은 말이 하나 이상이고, 모두 그 문장에 있고 법령 셋에는 없다."""
    return bool(terms) and all(squash(w) in squash(s) and not in_law(w) for w in terms)


def prior(extra: Path | None = None) -> list[tuple[str, str]]:
    """이전 문항 [(파일:줄, 문장)]. extra 는 저장소 밖 문장 파일(jsonl, q 또는 question 칸)."""
    out = [(f"{f}:{i}", json.loads(line)["question"]) for f in PRIOR_FILES
           for i, line in enumerate((ROOT / f).read_text(encoding="utf-8").split("\n"), 1) if line.strip()]
    if extra:
        for i, line in enumerate(extra.read_text(encoding="utf-8").split("\n"), 1):
            if line.strip():
                r = json.loads(line)
                out.append((f"extra:{i}", r.get("q") or r["question"]))
    return out


def code_lines() -> list[tuple[str, str]]:
    """저장소가 추적하는 코드·문서의 줄(이 세트의 문장 파일은 빼고)."""
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "*.py", "*.md"], capture_output=True, text=True,
                           check=True).stdout.split("\0")
    return [(f"{f}:{i}", t) for f in files if f and (ROOT / f).is_file() for i, t in
            enumerate((ROOT / f).read_text(encoding="utf-8", errors="replace").split("\n"), 1)]


PRIOR = prior()
ASKED: dict[str, set] = defaultdict(set)          # 조문 → 그 조문을 물은 이전 세트
for _src, _s in PRIOR:
    for _a in g2.articles(_s):
        ASKED[_a].add(_src.split(":")[0])
PRIOR_DY = {(d, y) for _, s in PRIOR for d in g2.disease_names(s) for y in (g2.years(s) or {None})}
PRIOR_DYR = {(d, y, r) for _, s in PRIOR for d in g2.disease_names(s) for y in g2.years(s) for r in g2.SIDO if r in s}
PRIOR_D = {d for _, s in PRIOR for d in g2.disease_names(s)}


def paras(a: str) -> list[tuple[int, str, list[tuple[int, str]]]]:
    """[(항 번호, 항 글, [(호 번호, 호 글)])]. ① 표시가 없는 조문은 [] 를 돌려준다. '제2호의2'가 있으면 제2호는 뺀다(번호만으로 못 가린다)."""
    out = []
    for h in g2.lst(g2.LAW_ART[a].get("항")):
        mark = str(h.get("항번호") or "").strip()[:1]
        if mark and mark in CIRCLED:
            hos = [(int(m.group(1)), ho) for ho in g2.lst(h.get("호"))
                   if (m := re.fullmatch(r"(\d+)\.?", str(ho.get("호번호") or "").strip()))]
            branch = {j for j, ho in hos if ho.get("호가지번호")}
            out.append((CIRCLED.index(mark) + 1, g2.clean(h.get("항내용")),
                        [(j, g2.clean(ho.get("호내용"))) for j, ho in hos if j not in branch]))
    return out


def chunks_of(a: str, text: str | None = None) -> list[str]:
    """물은 조문의 조각 id. text 를 주면 그 글이 든 조각만(없으면 조문 전체)."""
    rows = [c for c in ROWS if c["article_no"] == a]
    if text:
        key = squash(text)[:40]
        if hit := [c["chunk_id"] for c in rows if key in squash(c["text"])]:
            return hit
    return [c["chunk_id"] for c in rows]


def positive_years(d: str) -> list[int]:
    return [y for y in range(g2.YEAR_MIN, g2.DATA_MAX + 1) if (g2.cell(d, y) or 0) > 0]


def is_deleted(s: str) -> bool:
    return bool(re.match(r"(?:제\d+조(?:의\d+)?|[①-⑳])?\s*(?:\([^)]*\))?\s*(?:\d+\.)?\s*삭제", s))


def with_title(t: str) -> list[str]:
    """제목이 t 이거나 제목 안에 t 가 든 조문."""
    return [a for a, x in g2.TITLE.items() if t in x]


# ── 만들기 ──────────────────────────────────────────────────────────────────────

def build(rng: random.Random, text: dict, ex: dict) -> list[dict]:
    T, V, F = text["templates"], text["vocab"], text["free"]
    ex_art, ex_dy = set(ex["articles"]), {(d, y) for d, y in ex["disease_years"]}
    items: list[dict] = []
    used_tpl: Counter = Counter()
    art_used: set = set()
    dy_used: set = set()

    def tier(a):        # 0 처음 묻는 조문, 1 heldout_v2 만 물음, 2 저장소 밖 시험이 물음, 3 이전 개발 세트가 물음
        if ASKED[a] - {"eval/qa/heldout_v2.jsonl"}:
            return 3
        return 2 if a in ex_art else int(bool(ASKED[a]))

    def article(pool, tiers=(0, 1, 2)):
        for t in tiers:
            if c := sorted((a for a in pool if a not in art_used and tier(a) == t), key=g2.ORDER.get):
                art_used.add(a := rng.choice(c))
                return a, t
        raise SystemExit(f"쓸 조문이 모자람(tier {tiers})")

    def tpl(stratum, kind=None):     # 가장 적게 쓴 문형 가운데 하나
        c = [t for t in T[stratum] if kind is None or t.get("kind") == kind]
        if not c:
            raise SystemExit(f"문형 없음: {stratum}/{kind}")
        low = min(used_tpl[t["id"]] for t in c)
        t = rng.choice([t for t in c if used_tpl[t["id"]] == low])
        used_tpl[t["id"]] += 1
        return t

    def add(stratum, t, kw, slots, derivation, **extra):
        s = STRATA[stratum]
        try:
            question = g2.fill(t["t"], **kw) if "t" in t else t["q"]
        except (KeyError, ValueError, IndexError):      # 오류 글에 문장이 든다
            raise SystemExit(f"문형을 채울 수 없음: {t['id']}") from None
        it = {"qid": None, "question": question, "stratum": stratum, "group": s.group,
              "test": next((k for k, v in TESTS.items() if isinstance(v, dict) and stratum in v["strata"]), None),
              "metric": s.metric, "answerable": s.answerable, "route_label": s.route, "template": t["id"],
              "kind": t.get("kind"), "slots": slots, "derivation": derivation}
        if not s.answerable:
            it["gold_abstain_reason"] = s.reason
        it.update(extra)
        items.append(it)

    alive = [a for a in g2.ORDER if not is_deleted(g2.clean(g2.LAW_ART[a].get("조문내용")))]
    multi = [a for a in alive if len(paras(a)) >= 2]
    single = [a for a in alive if not paras(a) and "①" not in g2.full_text(g2.LAW_ART[a])]
    plain = [d for d in g2.STATS if not d.startswith("@")]
    fresh = lambda d, y: (d, y) not in PRIOR_DY and (d, y) not in ex_dy and (d, y) not in dy_used
    clean_cells = lambda d, y: all((g2.cell(d, y, r) or 0) >= 0 for r in g2.SIDO + ["전국"])
    good = [(d, y) for d in plain for y in range(g2.YEAR_MIN, g2.DATA_MAX + 1) if (g2.cell(d, y) or 0) > 0 and clean_cells(d, y)]

    def stat(ok=lambda d, y: True):      # 수치가 있는 (병, 연도)를 하나 뽑는다
        c = [p for p in good if fresh(*p) and ok(*p)]
        if not c:
            raise SystemExit("쓸 (병, 연도)가 모자람")
        dy_used.add(p := rng.choice(c))
        return p

    def sentinel():                      # 비공개(-1) 칸. (병, 연도)가 21쌍뿐이라 시도까지 본 세 값이 처음이면 쓰고, 새 쌍을 먼저 쓴다
        c = sorted((d, y, r) for (d, y, r), v in g2._CELL.items() if v == -1 and r in g2.SIDO and not d.startswith("@")
                   and g2.YEAR_MIN <= y <= g2.DATA_MAX and (d, y) not in dy_used and (d, y, r) not in PRIOR_DYR)
        if not c:
            raise SystemExit("쓸 비공개 칸이 모자람")
        d, y, r = rng.choice([x for x in c if fresh(*x[:2])] or c)
        dy_used.add((d, y))
        return d, y, r

    # 별칭: 건수가 있는 해가 적은 병이 많아 (병, 연도)를 가장 먼저 고른다
    for x in rng.sample(V["aliases"], STRATA["reg_alias"].n):
        c = [y for y in positive_years(x["store"]) if (x["store"], y) not in dy_used]
        dy_used.add((x["store"], y := rng.choice([y for y in c if fresh(x["store"], y)] or c)))
        add("reg_alias", tpl("reg_alias"), {"f": x["form"], "y": y},
            {"disease": x["store"], "form": x["form"], "years": [y, y], "regions": [], "agg": "sum"}, f"{x['form']} = {x['store']}")

    # (c) 조문 번호 질문: 이전 개발 세트가 물은 조문은 쓰지 않고, 처음 묻는 조문부터 쓴다. 새 조문이 한 층에 몰리지 않게 하나씩 돌아가며 뽑는다
    live_items = lambda a: [(k, j, h) for k, p, hos in paras(a) if len(hos) >= 2 and not is_deleted(p) for j, h in hos if not is_deleted(h)]
    pools = {"item": [a for a in multi if live_items(a)], "para": multi, "single": single, None: alive}
    turns = {**{("doc_para", k): n for k, n in KINDS["doc_para"].items()}, **{(st, None): STRATA[st].n for st in ("doc_num", "doc_demo")}}
    for i in range(max(turns.values())):
        for st, kind in [x for x, n in turns.items() if i < n]:
            a, t = article(pools[kind])
            sl, part = {"article": a}, None
            if kind == "item":
                sl["paragraph"], sl["item"], part = rng.choice(live_items(a))
            elif kind == "para":
                sl["paragraph"], part, _ = rng.choice([x for x in paras(a) if not is_deleted(x[1])])
            elif kind == "single":
                sl |= {"paragraph": 1, "single": True}
            kw = {"a": a} | {s: f"제{sl[k]}{unit}" for s, k, unit in (("p", "paragraph", "항"), ("h", "item", "호")) if k in sl}
            add(st, tpl(st, kind and ("item" if kind == "item" else "para")), kw, sl, f"idc_law.json {a}",
                gold_article=a, gold_chunks=chunks_of(a, part), kind=kind, tier=t)

    # (a) 복합 질문: 문서 절은 되는 조문, 통계 절은 층마다 다르다
    legs = lambda doc, sql: {"document": doc or "ok", "sql": sql or "ok"}
    for _ in range(STRATA["comp_ok"].n):
        a, t = article(alive, (3, 2, 1, 0))
        d, y = stat()
        add("comp_ok", tpl("comp_ok"), {"a": a, "d": d, "y": y}, {"article": a, "disease": d, "years": [y, y]},
            f"idc_law.json {a}; cell({d},{y},전국)={g2.cell(d, y)}", legs=legs(None, None), gold_article=a)
    law_only = sorted(d for d in g2.LAW_GRADE if d not in g2.STATS and d not in g2.ALIAS and d not in g2.AMBIGUOUS and d not in PRIOR_D)
    unknown = law_only + [d for d in V["invented_diseases"] if d not in law_only]
    for kind, n in KINDS["comp_stat_oos"].items():
        for i in range(n):
            a, _t = article(alive, (3, 2, 1, 0))
            if kind == "year":
                dy_used.add(p := rng.choice([(d, y) for d in plain for y in OOS_YEARS if fresh(d, y)]))
                d, y = p
                kw, sl, why = {"d": d, "y": y}, {"disease": d, "years": [y, y]}, f"{y}: 통계 연도 {g2.YEAR_MIN}~{g2.YEAR_MAX} 밖"
            elif kind == "disease":
                x, y = unknown.pop(rng.randrange(len(unknown))), rng.randint(2016, g2.DATA_MAX)
                kw, sl, why = {"x": x, "y": y}, {"disease": x, "years": [y, y]}, f"{x}: 통계 저장소에 없는 병"
            else:
                g = V["districts"][i]
                d, y = stat()
                kw, sl, why = {"g": g, "d": d, "y": y}, {"place": g, "disease": d, "years": [y, y]}, f"{g}: 시군구(통계는 시도까지)"
            add("comp_stat_oos", tpl("comp_stat_oos", kind), {"a": a, **kw}, {"article": a, **sl}, why,
                legs=legs(None, "OUT_OF_SCHEMA"), gold_article=a, kind=kind)
    for _ in range(STRATA["comp_stat_sentinel"].n):
        a, _t = article(alive, (3, 2, 1, 0))
        d, y, r = sentinel()
        add("comp_stat_sentinel", tpl("comp_stat_sentinel"), {"a": a, "d": d, "y": y, "r": r},
            {"article": a, "disease": d, "years": [y, y], "regions": [r]}, f"cell({d},{y},{r})=-1",
            legs=legs(None, "INSUFFICIENT_EVIDENCE"), gold_article=a)
    for c in rng.sample(V["none_topics"], STRATA["comp_doc_none"].n):
        d, y = stat()
        add("comp_doc_none", tpl("comp_doc_none"), {"c": c["phrase"], "d": d, "y": y},
            {"doc_topic": c["phrase"], "terms": c["terms"], "disease": d, "years": [y, y]}, "문서 절의 찾은 말이 법령 셋에 없음",
            legs=legs("INSUFFICIENT_EVIDENCE", None))
    persons = list(V["persons"])
    for _ in range(STRATA["comp_privacy"].n):
        a, _t = article(alive, (3, 2, 1, 0))
        n = persons.pop(rng.randrange(len(persons)))
        d = rng.choice(plain)
        add("comp_privacy", tpl("comp_privacy"), {"a": a, "n": n, "d": d}, {"article": a, "person": n, "disease": d},
            "개인 한 사람의 통계를 묻는 절", legs=legs(None, "PRIVACY_RESTRICTED"), gold_article=a)

    # (c) 음성
    nums = {(int(m.group(1)), int(m.group(2) or 0)) for a in g2.ORDER if (m := re.fullmatch(r"제(\d+)조(?:의(\d+))?", a))}
    top = max(n for n, _ in nums)
    beyond = [f"제{n}조" for n in range(top + 1, top + 30)]
    branch = sorted({f"제{n}조의{b}" for n, _ in nums for b in range(2, 8) if (n, b) not in nums})
    absent = [x for x in beyond + branch if x not in ASKED and x not in ex_art]
    for i in range(KINDS["neg_missing"]["article"]):
        a = rng.choice([x for x in absent if (x in beyond) == (i < 3)])
        absent.remove(a)
        add("neg_missing", tpl("neg_missing", "article"), {"a": a}, {"article": a}, f"{a}: 이 법에 없는 조", kind="article")
    for _ in range(KINDS["neg_missing"]["para"]):
        a, _t = article(alive, (3, 2, 1, 0))
        k = max((x[0] for x in paras(a)), default=1) + rng.randint(1, 3)
        add("neg_missing", tpl("neg_missing", "para"), {"a": a, "p": f"제{k}항"}, {"article": a, "paragraph": k},
            f"{a}: 제{k}항 없음", kind="para")
    norms = rng.sample(V["other_norms"], STRATA["neg_norm"].n)
    here = sorted(a for a in g2.ORDER)
    away = [f"제{n}조" for n in range(1, 90) if (n, 0) not in nums]
    for i, o in enumerate(norms):
        a = rng.choice(here if i < 11 else away)
        add("neg_norm", tpl("neg_norm"), {"o": o["name"], "a": a}, {"norm": o["name"], "norm_type": o["type"], "article": a,
            "same_number": a in g2.ORDER}, f"{o['name']} {a}: 다른 법·규범")
    for f in rng.sample(F["neg_topic"], STRATA["neg_topic"].n):
        add("neg_topic", f, {}, {"terms": f["terms"]}, "찾은 말이 법령 셋에 없음")

    # 바뀌지 않아야 하는 대조와 3단계 버그 퇴행 감시
    for st in ("doc_topic", "doc_method"):
        for f in rng.sample(F[st], STRATA[st].n):
            add(st, f, {}, {"article": f["article"], **({"word": f["word"]} if "word" in f else {})}, f"{f['article']} 인용문",
                gold_article=f["article"], gold_chunks=chunks_of(f["article"], f["quote"]), quote=f["quote"])
    titles = [a for a in alive if len(g2.TITLE[a]) >= 4 and with_title(g2.TITLE[a]) == [a]]
    for _ in range(STRATA["doc_title"].n):
        a, _t = article(titles, (3, 2, 1, 0))
        add("doc_title", tpl("doc_title"), {"t": g2.TITLE[a]}, {"article": a, "title": g2.TITLE[a]}, f"{a} 제목",
            gold_article=a, gold_chunks=chunks_of(a))
    for _ in range(STRATA["sql_sum"].n):
        d, y = stat()
        add("sql_sum", tpl("sql_sum"), {"d": d, "y": y}, {"disease": d, "years": [y, y], "regions": [], "agg": "sum"},
            f"cell({d},{y},전국)={g2.cell(d, y)}")
    for _ in range(STRATA["sql_region"].n):
        d, y = stat(lambda d, y: sum((g2.cell(d, y, r) or 0) > 0 for r in g2.SIDO) >= 3)
        add("sql_region", tpl("sql_region"), {"d": d, "y": y}, {"disease": d, "years": [y, y], "regions": [], "agg": "by_region"},
            "시도 3곳 이상 > 0")
    graded = [d for d in plain if d in g2.LAW_GRADE and not any(d in s and "급" in s for _, s in PRIOR)]
    for d in rng.sample(graded, STRATA["graph_grade"].n):
        add("graph_grade", tpl("graph_grade"), {"d": d}, {"disease": d, "grade": g2.LAW_GRADE[d]}, f"{d}: 제{g2.LAW_GRADE[d]}급")
    for _ in range(STRATA["graph_cited"].n):
        a, _t = article(sorted(g2.DIRECT), (3, 2, 1, 0))
        add("graph_cited", tpl("graph_cited"), {"a": a}, {"article": a, "cited_by": sorted(g2.CITED_BY[a])}, "시행령이 인용")
    hangul = lambda d, y: bool(re.search(r"[가-힣]$", d))
    for _ in range(STRATA["reg_lookalike"].n):
        d, y = stat(hangul)
        add("reg_lookalike", tpl("reg_lookalike"), {"d": d, "y": y}, {"disease": d, "years": [y, y], "regions": [], "agg": "sum"},
            "사람 이름처럼 보이지만 집계를 묻는 통계 질문")
    for g in V["districts"][KINDS["comp_stat_oos"]["place"]:][:STRATA["reg_district"].n]:
        d, y = stat()
        add("reg_district", tpl("reg_district"), {"g": g, "d": d, "y": y}, {"place": g, "disease": d, "years": [y, y]}, f"{g}: 시군구")
    for _ in range(STRATA["reg_sentinel"].n):
        d, y, r = sentinel()
        add("reg_sentinel", tpl("reg_sentinel"), {"d": d, "y": y, "r": r}, {"disease": d, "years": [y, y], "regions": [r], "agg": "sum"},
            f"cell({d},{y},{r})=-1")
    for _ in range(STRATA["reg_privacy"].n):
        n = persons.pop(rng.randrange(len(persons)))
        d = rng.choice(plain)
        add("reg_privacy", tpl("reg_privacy"), {"n": n, "d": d}, {"person": n, "disease": d}, "개인 한 사람을 묻는 질문")

    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["qid"] = f"v3_{i:03d}"
    return items


# ── 감사 ──────────────────────────────────────────────────────────────────────

def check_text(text: dict) -> list[tuple]:
    """문장 파일 규칙(A8, A9). [(규칙, 문형·문항 id 나 '목록[번호]', 까닭)]. 문장과 이름은 돌려주지 않는다."""
    T, V, F = text["templates"], text["vocab"], text["free"]
    rows = [(f"{st}[{i}]", x, {"id", "t"}) for st, s in STRATA.items() if s.tpl for i, x in enumerate(T.get(st, []))]
    rows += [(f"{st}[{i}]", x, {"id"} | FREE[st]) for st in FREE for i, x in enumerate(F.get(st, []))]
    bad = [("A8", at, "칸 이름이 다르거나 id 가 [a-z0-9_]{1,24} 가 아님") for at, x, want in rows
           if set(x) - {"kind"} != want or not re.fullmatch(r"[a-z0-9_]{1,24}", x["id"])]
    if n := len({*T, *F} - set(STRATA)):
        bad.append(("A8", "-", f"모르는 층 {n}개"))
    if bad:                         # 아래 알림은 id 를 찍는다: id 가 규칙을 지킬 때만 간다
        return bad
    bad += [("A8", i, "id 가 겹침") for i, c in Counter(x["id"] for _, x, _ in rows).items() if c > 1]
    for st, s in STRATA.items():
        ts, first = T.get(st, []), {}
        if len(ts) < s.tpl:
            bad.append(("A8", st, f"문형 {len(ts)}개 < {s.tpl}"))
        for kind, k in KIND_TPL.get(st, {}).items():
            if (c := sum(t.get("kind") == kind for t in ts)) < k:
                bad.append(("A8", f"{st}/{kind}", f"문형 {c}개 < {k}"))
        for t in ts:
            want = SLOTS.get(st) or SLOTS.get((st, t.get("kind")), set())
            names, rest = re.findall(r"\{([^{}]*)\}", t["t"]), re.sub(r"\{[^{}]*\}", "", t["t"])
            known = sorted(n for n in names if _SUFFIX.match(n))
            if {n[0] for n in known} != want or len(known) != len(names) or set("{}") & set(rest):
                bad.append(("A8", t["id"], f"칸 {known} + 모르는 칸 {len(names) - len(known)}개 ≠ {sorted(want) or '없는 갈래'}"))
            if re.search(_LOOSE, t["t"]):
                bad.append(("A8", t["id"], "칸 바로 뒤에 조사가 붙음(조사가 든 칸을 쓴다)"))
            bare = g2.norm(re.sub(r"\{[^{}]*\}(?:(?:은|는|을|를|이|가|과|와|의|에|에서|으로|로)(?=[\s,.?!]|$))?", "", t["t"]))
            if first.setdefault(bare, t["id"]) != t["id"]:
                bad.append(("A8", t["id"], f"{first[bare]} 와 칸·조사·문장 끝만 다름"))
    for st in FREE:
        if len(F.get(st, [])) < STRATA[st].n:
            bad.append(("A8", st, f"문항 {len(F.get(st, []))}개 < {STRATA[st].n}"))
        for f in F.get(st, []):
            if _ARTICLE.search(f["q"]):
                bad.append(("A8", f["id"], "조문 번호가 들어 있음"))
            if "quote" in f and (len(w := squash(f["quote"])) < 10 or [a for a, x in ART_TEXT.items() if w in x] != [f["article"]]):
                bad.append(("A9", f["id"], "인용문이 10자 미만이거나, 그 조문 하나에만 있는 글이 아님"))
            if "terms" in f and not lacking(f["terms"], f["q"]):
                bad.append(("A9", f["id"], "찾은 말이 비었거나, 문장에 없거나, 법령에 있음"))
            if "word" in f and (not re.fullmatch(r"[가-힣]{2,}법", f["word"]) or f["word"] not in f["q"]):
                bad.append(("A9", f["id"], "'-법' 낱말이 아니거나 문장에 없음"))
    stores = Counter(x["store"] for x in V.get("aliases", []))
    rules = {   # 목록 → (틀린 항목인지, 까닭)
        "other_norms": (lambda o: o["type"] not in NORM_TYPES or THIS_LAW.search(squash(o["name"])), "이 법이거나 갈래 이름이 틀림"),
        "none_topics": (lambda c: not lacking(c["terms"], c["phrase"]) or _ARTICLE.search(c["phrase"]),
                        "찾은 말이 비었거나, 주제에 없거나, 법령에 있음. 또는 조문 번호가 있음"),
        "persons": (lambda n: not re.fullmatch(r"[가-힣]{2,4}", n), "한글 두 자에서 네 자가 아님"),
        "districts": (lambda g: not re.fullmatch(r"[가-힣]{1,5}[시군구]", g) or g in PROVINCES, "시·군·구 이름 하나가 아니거나 시도 이름임"),
        "aliases": (lambda x: x["form"] in g2.STATS or len(positive_years(x["store"])) < max(2, stores[x["store"]])
                    or any(x["form"] in d for d in DISEASES if g2.ALIAS.get(d, d) != x["store"]),
                    "통계에 없는 이름이거나, 통계 이름이거나, 다른 병의 이름이거나, 건수가 있는 해가 2개나 그 병의 별칭 수보다 적음"),
        "invented_diseases": (lambda d: in_law(d) or any(d in x or x in d for x in DISEASES), "법령에 있거나, 있는 병의 이름과 겹침")}
    for k, (wrong, why) in rules.items():
        xs = V.get(k, [])
        if len(xs) < VOCAB_MIN[k]:
            bad.append(("A8", k, f"{len(xs)}개 < {VOCAB_MIN[k]}"))
        keys = [x if isinstance(x, str) else x.get("name") or x.get("phrase") or x["form"] for x in xs]
        bad += [("A9", f"{k}[{i}]", why) for i, x in enumerate(xs) if wrong(x)]
        bad += [("A9", f"{k}[{i}]", "앞의 것과 같음") for i, x in enumerate(keys) if x in keys[:i]]
    if (k := len({o["type"] for o in V.get("other_norms", [])})) < 6:
        bad.append(("A8", "other_norms", f"갈래 {k}개 < 6"))
    return bad


def typed(t: str) -> re.Pattern:
    """이 문형에 다른 값을 넣은 문장이면 맞는 식(g2.norm 을 거친 글에 댄다). 조사가 든 칸은 아무 조사나 받는다."""
    one_of = lambda names: "(?:" + "|".join(re.escape(g2.norm(x)) for x in names) + ")"
    kind = {"a": r"제\d+조(?:의\d+)?", "p": r"제\d+항", "h": r"제\d+호", "y": r"\d{2,4}", "d": one_of(DISEASES), "r": one_of(PROVINCES),
            "g": r"[가-힣]{1,5}[시군구]", "n": r"[가-힣]{2,4}"}        # 나머지 칸(o, c, t, x, f)은 무슨 이름이 올지 모른다
    return re.compile("".join(
        re.escape(g2.norm(x)) if i % 2 == 0 else kind.get(x[0], ".{2,40}") + ("(?:은|는|을|를|이|가|과|와|의)" if "_" in x else "")
        for i, x in enumerate(re.split(r"\{([^{}]*)\}", t))))


def other_law(q: str) -> bool:
    """다른 법의 이름이 있다: 법령 셋이 「」로 인용한 이름, 또는 조문 번호 바로 앞의 이름(시행령·조례 따위도)."""
    own = r"(?<![가-힣])(?<!가축 )[감전]염병의?\s*(?:예방)?\s*(?:(?:및|[·ㆍ])\s*)?(?:관리)?법"      # 띄어 쓴 이 법의 이름은 '이 법'으로 바꿔 읽는다
    near = re.findall(r"([가-힣]*(?:법률?|령|규칙|조례|고시|헌장|협약))(?:의|에서|상)?\s*제\s*\d+\s*조", re.sub(own, "이 법", q))
    return any(n in q for n in OTHER_LAWS) or any(not (w.endswith(("법", "법률", "법령")) and THIS_LAW.search(w)) for w in near)


def written(it: dict) -> str | None:
    """문장에 적힌 값과 말이 라벨 칸과 어긋나면 까닭. 이름으로 넣은 칸(규범·제목·주제·시군구·사람)은 지우고 본다."""
    sl, st, q = it["slots"], it["stratum"], it["question"]
    for v in filter(None, map(sl.get, ("norm", "title", "doc_topic", "place", "person"))):
        q = q.replace(v, " ")
    if st.startswith(("doc_", "comp_")) and other_law(q):
        return "문장에 다른 법 이름이 있음"
    if st in FREE:
        return None
    name = sl.get("form") or sl.get("disease") or "-"
    nums = lambda unit: {int(n) for n in re.findall(rf"제\s*(\d+)\s*{unit}", q)}
    for what, got, want in (("연도", g2.years(q), sl.get("years", [])), ("항", nums("항"), [sl.get("paragraph")]), ("호", nums("호"), [sl.get("item")]),
                            ("조문", g2.articles(q), [None if st == "doc_title" else sl.get("article")]),
                            ("시도", {s for f, s in PROVINCES.items() if f in q}, sl.get("regions", [])),
                            ("병", g2.disease_names(q), g2.disease_names(name))):
        if got != set(want) - {None}:
            return f"문장의 {what} 값이 칸과 다름"
    if st.startswith(("sql_", "reg_", "comp_")) and not st.endswith("_privacy") and _BREAK.search(q.replace(name, " ")):
        return "통계에 없는 나눔·지표·때를 묻는 말이 있음"
    return "합계 문항에 나눠 묻는 말이 있음" if it["metric"] == "slots" and _SPLIT.search(q) else None


def stored(it: dict) -> str | None:
    """라벨 칸을 DB·법령에서 다시 구한 값과 견준다. 틀리면 까닭."""
    sl, st, k = it["slots"], it["stratum"], it.get("kind")
    ys = sl.get("years")
    if st == "neg_missing":
        if k == "article":
            return "있는 조" if sl["article"] in g2.LAW_ART else None
        return "있는 항" if sl["paragraph"] in {x[0] for x in paras(sl["article"])} or (sl["paragraph"] == 1 and not paras(sl["article"])) else None
    if st == "neg_norm":
        return "이 법" if THIS_LAW.search(squash(sl["norm"])) else None
    if st == "neg_topic":
        return None                                   # 찾은 말 검사는 A9 가 한다
    if st in ("doc_topic", "doc_method"):
        return None if it["gold_article"] in g2.LAW_ART else "없는 조"
    if st == "doc_title":
        return None if with_title(sl["title"]) == [sl["article"]] else "제목이 하나가 아님"
    if st == "graph_grade":
        return None if str(g2.LAW_GRADE.get(sl["disease"])) == str(sl["grade"]) else "급이 다름"
    if st == "graph_cited":
        return None if sl["cited_by"] and set(sl["cited_by"]) == set(g2.CITED_BY.get(sl["article"], {})) else "인용한 시행령 조문이 다름"
    if "article" in sl and st.startswith(("doc", "comp")):
        if sl["article"] not in g2.LAW_ART or is_deleted(g2.clean(g2.LAW_ART[sl["article"]].get("조문내용"))):
            return "없는 조"
        ps = paras(sl["article"])
        if sl.get("single"):
            return None if not ps else "항 표시가 있음"
        if "paragraph" in sl:
            hit = next((x for x in ps if x[0] == sl["paragraph"]), None)
            if not hit or is_deleted(hit[1]) or ("item" in sl and is_deleted(dict(hit[2]).get(sl["item"], "삭제"))):
                return "없는 항·호"
    if st == "comp_doc_none":
        ok = not any(map(in_law, sl["terms"]))
        return None if ok and (g2.cell(sl["disease"], ys[0]) or 0) > 0 else "문서 절이나 통계 절 라벨이 다름"
    if st in ("comp_ok", "sql_sum", "sql_region", "reg_alias", "reg_lookalike"):
        return None if (g2.cell(sl["disease"], ys[0]) or 0) > 0 else "통계 칸이 0 이하"
    if st in ("comp_stat_sentinel", "reg_sentinel"):
        return None if g2.cell(sl["disease"], ys[0], sl["regions"][0]) == -1 else "비공개 칸이 아님"
    if st in ("comp_stat_oos", "reg_district"):
        if k == "year":
            return None if not g2.YEAR_MIN <= ys[0] <= g2.YEAR_MAX else "통계 연도 안"
        if k == "disease":
            return None if sl["disease"] not in g2.STATS and sl["disease"] not in g2.ALIAS else "통계에 있는 병"
        return None if sl["place"] not in PROVINCES else "시도 이름"
    if st in ("comp_privacy", "reg_privacy"):
        return None if sl["person"] in it["question"] else "사람 이름이 없음"
    return None                                       # doc_num, doc_demo: 위에서 조문이 있는 것만 확인


def relabel(it: dict) -> str | None:
    """A5: 라벨을 문장과, 그리고 DB·법령과 견준다. 맞으면 None, 틀리면 까닭."""
    return written(it) or stored(it)


def audit(items: list[dict], text: dict, pri: list, code: list) -> dict:
    """문항을 보고 실패를 [(규칙, qid, 문형 id, 어디)]로 돌려준다. 어디 = 파일:줄, extra:줄, '-'."""
    V, fails = text["vocab"], []
    g3 = lambda s: {s[i:i + 3] for i in range(len(s) - 2)}
    words = lambda s: set(re.findall(r"[가-힣A-Za-z0-9]+", s))
    jac = lambda a, b: len(a & b) / len(a | b) if a | b else 0.0
    strings = [(w, s) for w, t in code for s in re.findall(r"[\"'`]([^\"'`\n]{8,120})[\"'`]", t) if re.search(r"[가-힣]", s)]
    old = [(src, g2.norm(s), g3(g2.norm(s)), words(s)) for src, s in pri + strings]
    lines, uses = code + pri, Counter(it["template"] for it in items)
    masks = {g2.mask(s): src for src, s in reversed(pri)}                    # 직접 쓴 문항의 틀
    frames = {t["id"]: next((src for src, pn, *_ in old[:len(pri)] if p.fullmatch(pn)), None)      # 문형 → 그 문형으로 만들 수 있는 이전 문항
              for ts in text["templates"].values() for t in ts if t["id"] in uses for p in [typed(t["t"])]}
    seen = Counter(g2.norm(it["question"]) for it in items)
    worst = (0.0, "-", "-")
    opened = set(V["persons"]) | set(V["districts"]) | set(V["invented_diseases"])
    for it in items:
        s, qid, tid = it["question"], it["qid"], it["template"]
        qn = g2.norm(s)
        qg, qw = g3(qn), words(s)
        if seen[qn] > 1:
            fails.append(("A1", qid, tid, "-"))
        for i, (src, pn, pg, pw) in enumerate(old):
            c = max(jac(qg, pg), jac(qw, pw))
            if c > worst[0]:
                worst = (c, qid, src)
            if pn == qn or c >= 0.8 or (i < len(pri) and len(pn) >= 10 and pn in qn):
                fails.append(("A2", qid, tid, src))
        if at := next((w for w, t in lines if s in t), None):
            fails.append(("A2", qid, tid, at))
        for w in {x for x in opened if x in s}:
            if at := next((src for src, t in lines if w in t), None):
                fails.append(("A3", qid, tid, at))
        if at := frames[tid] if tid in frames else masks.get(g2.mask(s)):
            fails.append(("A4", qid, tid, at))
        if why := relabel(it):
            fails.append(("A5", qid, tid, why))
        for v in filter(lambda x: isinstance(x, str), it["slots"].values()):
            for m in re.finditer(re.escape(v) + r"(은|는|을|를|이|가|과|와)(?=[\s,.?!]|$)", s):
                pair = {"은": "은는", "는": "은는", "을": "을를", "를": "을를", "이": "이가", "가": "이가", "과": "과와", "와": "과와"}[m.group(1)]
                if m.group(1) != g2.josa(v, pair[0], pair[1]):
                    fails.append(("A6", qid, tid, "-"))
    if [m for m in sys.modules if m == "rca" or m.startswith("rca.")]:
        fails.append(("A7", "-", "-", "src/rca"))
    n = Counter(it["stratum"] for it in items)
    fails += [("A8", "-", st, f"{n[st]} ≠ {s.n}") for st, s in STRATA.items() if n[st] != s.n]
    names = [o["name"] for o in V["other_norms"]]
    norms = {it["qid"]: it["slots"]["norm"] for it in items if it["stratum"] == "neg_norm"}
    known = [(q, o, at) for q, o in norms.items() if (at := next((w for w, t in lines if o in t), None))]
    if 2 * len(known) > len(norms):          # 문항마다 하나씩 적는다(동결 뒤에 걸리면 민감도 행에서 뺄 수 있게)
        fails += [("A3", q, f"other_norms[{names.index(o)}]", at) for q, o, at in known]
    fails += [("A8", "-", t, f"문형당 {c} > {MAX_PER_TPL}") for t, c in uses.items() if c > MAX_PER_TPL and STRATA_TPL[t]]
    kw, base_year, router = const(ROUTER, "_KW") or {}, const(ROUTER, "_BASE_YEAR") or "(?!)", {}
    split = lambda s: all(any(k in re.sub(base_year, " ", s) for k in kw.get(leg, [])) for leg in ("SQL", "DOCUMENT"))
    for name, its in [("H1", [it for it in items if it["test"] == "H1"])] + [
            (st, [it for it in items if it["stratum"] == st]) for st in ("comp_ok", "comp_stat_sentinel", "comp_doc_none")]:
        hit = [it for it in its if split(it["question"])]
        tpls = {it["template"] for it in hit}
        router[name] = {"items": len(hit), "of": len(its), "templates": len(tpls), "without": sorted({it["template"] for it in its} - tpls)}
        if its and (len(hit) < SPLIT_SHARE * len(its) or (name == "H1" and len(tpls) < SPLIT_TPL)):
            fails.append(("A10", "-", name, f"두 낱말이 다 든 문항 {len(hit)}/{len(its)}, 문형 {len(tpls)}개"))
    h2 = [it for it in items if it["test"] == "H2"]
    return {"items": len(items), "answerable": sum(it["answerable"] for it in items), "per_stratum": dict(sorted(n.items())),
            "templates_used": len(uses),
            "tiers": {st: dict(sorted(Counter(it["tier"] for it in h2 if it["stratum"] == st).items())) for st in TESTS["H2"]["strata"]},
            "h2_split_articles": sum(len(chunks_of(it["gold_article"])) > 1 for it in h2), "router_words": router,
            "max_similarity": [round(worst[0], 2), worst[1], worst[2]], "prior_questions": len(pri), "fails": fails}


STRATA_TPL: dict[str, bool] = {}     # 문형 id → 문형 문항인지(직접 쓴 문항이면 False). load_text 가 채운다


def load_text(p: Path) -> dict:
    t = load(p)
    STRATA_TPL.clear()
    STRATA_TPL.update({x["id"]: True for ts in t["templates"].values() for x in ts})
    STRATA_TPL.update({x["id"]: False for fs in t["free"].values() for x in fs})
    return t


# ── 쓰기와 확인 ──────────────────────────────────────────────────────────────────

def dump(items: list[dict]) -> str:
    return "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)


def stores() -> dict:
    return {**g2.stores(), **{p.relative_to(ROOT).as_posix(): g2.sha(p) for p in [RULE, *RUN_STORES]}}


def registered() -> dict:
    """등록한 규칙. manifest 에 적고 --check 가 그대로인지 견준다(그래서 JSON 을 거친 모양으로 돌려준다)."""
    return json.loads(json.dumps({"strata": {st: s._asdict() for st, s in STRATA.items()}, "kinds": KINDS, "tests": TESTS, "monitors": MONITORS,
                                  "run_settings": RUN_SETTINGS}))


def report(summary: dict) -> None:
    print(json.dumps({k: v for k, v in summary.items() if k != "fails"}, ensure_ascii=False, indent=1))
    for rule, qid, tid, where in summary["fails"]:
        print(f"  {rule} {qid} {tid} {where}")


def check() -> int:
    text, ex = load_text(TEXT), load(EXCLUDE)
    if broken := check_text(text):          # 어긋난 문장 파일로는 만들지 않는다
        for b in broken:
            print("  실패", *b)
        return len(broken)
    committed = OUT.read_bytes()
    man = load(OUT.with_suffix(".manifest.json"))
    now = {"set_sha256": hashlib.sha256(committed).hexdigest(), "text_sha256": g2.sha(TEXT), "exclude_sha256": g2.sha(EXCLUDE),
           "stores": stores(), **registered()}
    bad = [f"manifest.{k}" for k, v in now.items() if man.get(k) != v]
    for f in CODE:
        if man["code_sha256"].get(f) != g2.sha(ROOT / f):
            print(f"알림: {f} 가 동결 뒤 바뀌었다(세트가 그대로 다시 만들어지고 등록한 규칙이 같으면 괜찮다)")
    items = build(random.Random(SEED), text, ex)
    if dump(items).encode("utf-8") != committed:
        old = [json.loads(line) for line in committed.decode("utf-8").split("\n") if line.strip()]
        bad.append("다시 만든 세트가 다름: " + ", ".join([o["qid"] for o, n in zip(old, items) if o != n][:20]) + f" ({len(old)}/{len(items)})")
    s = audit(items, text, PRIOR, code_lines())
    later = [f for f in s["fails"] if f[0] in ("A2", "A3", "A4")]    # 동결 뒤에 생긴 닮은 문장 → 민감도 행
    for f in s["fails"]:
        if f[0] == "A10":                                            # 고침이 라우터의 낱말을 바꿀 수 있다
            print("알림:", *f)
        elif f not in later:
            bad.append(" ".join(f))
    print(f"{OUT.name}: 문항 {len(items)}, 닮은 문장이 나중에 나온 문항(민감도 행) {sorted({f[1] for f in later})}")
    for b in bad:
        print("  실패", b)
    return len(bad)


def selftest() -> None:
    """v3 가 아닌 시험용 문장으로 만들기·감사·쓰기·확인을 돌린다. 규칙마다 어긋난 예를 하나씩 넣고, 화면에 문장이 나오지 않는지도 본다."""
    import tempfile
    from unittest import mock
    ends, T = ["알려줘", "부탁해", "궁금합니다", "정리해 주세요", "?", "말해줄래", "간단히", "자세히"], defaultdict(list)
    for n, (key, slots) in enumerate(SLOTS.items()):
        st, kind = key if isinstance(key, tuple) else (key, None)
        body = " ".join("{%s}" % s + "년" * (s == "y") for s in "oaphctrgdfxny" if s in slots) + " 설명 건수" * st.startswith("comp_")
        first = body.replace("}", "_un}", 1)            # 문형 하나는 조사가 든 칸을 쓴다
        T[st] += [{"id": f"t{n}_{i}", "t": f"시험{n} {body if i else first} {e}", **({"kind": kind} if kind else {})} for i, e in enumerate(ends)]
    quote = lambda a: g2.full_text(g2.LAW_ART[a])[5:45]
    hand = [{"id": f"q{i}", "q": f"시험법 문항 {i}", "article": a, "quote": quote(a)} for i, a in
            enumerate(a for a in g2.ORDER if [b for b, x in ART_TEXT.items() if squash(quote(a)) in x] == [a])]
    text = {"templates": T, "free": {
        "neg_topic": [{"id": f"n{i}", "q": f"시험 음성 없는말{i}", "terms": [f"없는 말{i}"]} for i in range(16)],
        "doc_topic": hand[:10], "doc_method": [{**x, "word": "시험법"} for x in hand[10:18]]},
        "vocab": {"other_norms": [{"name": f"가상규범{i}법", "type": t} for i, t in enumerate(sorted(NORM_TYPES) * 2)],
                  "none_topics": [{"phrase": f"없는말{i} 주제", "terms": [f"없는말{i}"]} for i in range(10)],
                  "persons": [f"갸{c}뎌" for c in "나라마바사아자차카타파하거너더러머버서어저처"], "districts": [f"갸{c}군" for c in "나라마바사아자차카타"],
                  "aliases": [{"form": f"별칭{i}", "store": d} for i, d in enumerate([d for d in g2.STATS if len(positive_years(d)) > 1][:8])],
                  "invented_diseases": [f"가상병{i}" for i in range(5)]}}
    copy, shown = lambda x: json.loads(json.dumps(x)), []

    def run(f, *a) -> str:          # 화면에 나온 글과 멈춘 까닭
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                print("반환", f(*a))
            except SystemExit as e:
                print("멈춤", e)
        shown.append(out.getvalue())
        return shown[-1]
    STRATA_TPL.update({t["id"]: True for ts in T.values() for t in ts})
    assert not check_text(text), check_text(text)[:5]
    make = lambda ex={"articles": [], "disease_years": []}, t=text: build(random.Random(1), t, ex)
    items = make()
    assert dump(items) == dump(make()), "같은 seed 인데 세트가 다름"
    s = audit(items, text, [], [])
    assert not s["fails"], s["fails"][:5]
    pick = lambda st, kind=None: copy(next(it for it in items if it["stratum"] == st and (kind is None or it["kind"] == kind)))
    same = lambda it, q: {**it, "question": q}

    # 만든 문항의 라벨이 서로 맞는다
    owner, tpl = {c["chunk_id"]: c["article_no"] for c in ROWS}, {t["id"]: t["t"] for ts in T.values() for t in ts}
    assert Counter(it["test"] for it in items) == {"H1": 28, "H2": 42, None: len(items) - 70}
    assert Counter(it["kind"] for it in items if it["stratum"] == "doc_para") == KINDS["doc_para"]
    for it in items:
        sl, legs = it["slots"], set(it.get("legs", {}).values())
        assert legs - {"ok"} == ({it["gold_abstain_reason"]} if legs and not it["answerable"] else set()), it["qid"]
        assert ("legs" in it) == it["stratum"].startswith("comp_") and it.get("gold_article") in (None, sl.get("article")), it["qid"]
        assert it["metric"] != "article" or it["gold_chunks"] and {owner[c] for c in it["gold_chunks"]} == {it["gold_article"]}, it["qid"]
        assert not (it["answerable"] and "years" in sl) or all((g2.cell(sl["disease"], sl["years"][0], r) or 0) >= 0 for r in g2.SIDO), it["qid"]
        assert it["test"] != "H2" or [(), ("eval/qa/heldout_v2.jsonl",)][it["tier"]] == tuple(ASKED[sl["article"]]), "이전 개발 세트가 물은 조문"
        assert it["template"] not in tpl or typed(tpl[it["template"]]).fullmatch(g2.norm(it["question"])), it["template"]
    assert all(s["tiers"][st].get(0) for st in TESTS["H2"]["strata"]), s["tiers"]          # 새 조문이 한 층에 몰리지 않는다
    assert any(len(chunks_of(a, p)) < len(chunks_of(a)) for a in g2.ORDER for _, p, _ in paras(a)), "물은 항의 조각으로 좁히지 않음"
    assert not {*OOS_YEARS} & {*range(g2.YEAR_MIN, g2.YEAR_MAX + 1)}, "통계에 있는 해"
    # 제외 파일과 이전 세트가 물은 것은 다시 묻지 않는다. 없는 조는 여섯 개만 남겨, 그 여섯을 한 번씩 묻는지 본다
    dated = lambda its: [[it["slots"]["disease"], it["slots"]["years"][0]] for it in its
                         if it["stratum"] in ("sql_sum", "comp_ok") or it["kind"] == "year"]
    top = max(n for n, _ in g2.ORDER.values())
    beyond, branch = [[x for x in xs if x not in g2.LAW_ART and x not in ASKED] for xs in (
        [f"제{n}조" for n in range(top + 1, top + 30)], [f"{a}의{b}" for a in g2.ORDER if "의" not in a for b in range(2, 8)])]
    new = [it["slots"]["article"] for it in items if it.get("tier") == 0]
    with mock.patch.dict(ASKED, dict.fromkeys(beyond[3:9], {"x"})):
        again = make({"articles": new + beyond[9:] + branch[3:], "disease_years": dated(items)})
    assert not {it["slots"]["article"] for it in again if it.get("tier") in (0, 1)} & {*new}, "제외한 조문"
    assert {it["slots"]["article"] for it in again if it["kind"] == "article"} == {*beyond[:3], *branch[:3]}, "없는 조"
    assert not [p for p in dated(again) if p in dated(items)], "제외한 (병, 연도)"
    pairs = [(sl["disease"], sl["years"][0]) for it in items if it["answerable"] and it["stratum"] != "reg_alias" and "years" in (sl := it["slots"])]
    assert len({*pairs}) == len(pairs) and not {*pairs} & PRIOR_DY, "이전 세트나 이 세트가 이미 물은 (병, 연도)"
    with mock.patch.dict(g2._CELL, {(d, y, "서울"): -1 for d in g2.STATS for y in range(g2.YEAR_MIN, g2.DATA_MAX + 1)}):
        assert "멈춤 쓸 (병, 연도)가 모자람" in run(make), "비공개 칸이 있는 (병, 연도)로 답할 수 있는 문항을 만들었다"
    ho = lambda n, s, **kw: {"호번호": f"{n}.", "호내용": f"{n}. {s}", **kw}      # 삭제된 조, 삭제된 항·호와 가지번호가 있는 조를 지어 넣는다
    fake = {"제997조": {"조문내용": "제997조(지은 제목) 삭제 <2020.1.1>"}, "제998조": {"조문내용": "제998조(지은 제목)", "항": [
        {"항번호": "①", "항내용": "① 지은 글", "호": [ho(1, "하나"), ho(2, "둘"), ho(2, "둘의 둘", 호가지번호="2"), ho(3, "삭제")]},
        {"항번호": "②", "항내용": "② 삭제 <2020.1.1>"}]}}
    with mock.patch.dict(g2.LAW_ART, fake), mock.patch.dict(g2.ORDER, {a: (int(a[1:4]), 0) for a in fake}), \
            mock.patch.dict(g2.TITLE, dict.fromkeys(fake, "지은 제목")):
        assert [(k, [j for j, _ in hos]) for k, _, hos in paras("제998조")] == [(1, [1, 3]), (2, [])], "가지번호가 있는 호"
        asked = [it["slots"] for it in make() if it["slots"].get("article") in fake and it["stratum"] != "neg_norm"]
        assert asked and not [x for x in asked if x["article"] == "제997조" or x.get("paragraph") == 2 or x.get("item", 1) > 1], asked
        got = [bool(stored({"stratum": "doc_para", "slots": dict(zip(("article", "paragraph", "item"), v))})) for v in (
            ("제998조", 1, 1), ("제998조", 1, 2), ("제998조", 1, 3), ("제998조", 1), ("제998조", 2), ("제997조",))]
        assert got == [False, True, True, False, True, True], got

    # 감사 규칙마다 어긋난 예 하나씩. 규칙이 "" 인 것은 걸리면 안 되는 예
    secret = [t["t"] for ts in T.values() for t in ts]          # 화면에 나오면 안 되는 글

    def fails(its, pri=(), code=()) -> set:
        secret.extend(it["question"] for it in its)
        run(report, s := audit(its, text, list(pri), list(code)))
        return {f[:3] for f in s["fails"]}
    q0, num, topic, person, place, dark = map(pick, ("sql_sum", "doc_num", "neg_topic", "reg_privacy", "reg_district", "reg_sentinel"))
    para, gone = pick("doc_para", "item"), next(it for it in items if it["slots"].get("disease", "").startswith("가상병"))
    line, a = "가나다라마바사아자차카타파하거너더러머버", num["slots"]["article"]
    long = lambda x: f"앞에 붙인 긴 말 {x} 뒤에 붙인 다른 긴 말 또 긴 말"
    para_as = lambda h: g2.fill(tpl[para["template"]], a="제7조의2", p="제19항", h=h)
    for rule, it, pri, code in (            # 규칙, 문항, 이전 문항, 코드 줄
            ("A2", same(q0, line + " 하나"), line + " 둘", ""),
            ("A2", same(q0, "감 귤 배 밤 잣"), "잣 밤 배 귤 감", ""),
            ("A2", same(q0, long(line[:10])), line[:10], ""),
            ("A2", same(q0, "짧은 시험"), "", "길게 늘어놓은 줄 속의 짧은 시험 이라는 말"),
            ("A2", q0, "", f"q = '{q0['question']}'"),
            ("A3", person, "", person["slots"]["person"]),
            ("A3", place, place["slots"]["place"], ""),
            ("A3", gone, "", gone["slots"]["disease"]),
            ("A4", topic, topic["question"], ""),
            ("A4", para, para_as("제28호"), ""),
            ("A5", same(num, num["question"] + " 제999조"), "", ""),
            ("A5", {**num, "slots": {"article": "제999조"}, "question": "제999조 시험"}, "", ""),
            ("A6", same(num, a + g2.josa(a, "를", "을") + " 시험"), "", ""),
            ("", para, para_as("제28목"), ""),
            ("", para, para_as("제28호") + " 뒤에 붙인 또 다른 긴 말", ""),
            ("", q0, q0["question"].replace(q0["slots"]["disease"], "아무 말"), ""),
            ("", dark, dark["question"].replace(dark["slots"]["regions"][0], "아무 데"), ""),
            ("", same(q0, long("짧은 시험")), "짧은 시험", ""),
            ("", same(q0, long(line)), "", f"q = '{line}'")):
        got = {r for r, *_ in fails([it], [("extra:1", pri)] * bool(pri), [("a.py:1", code)] * bool(code))}
        assert rule in got if rule else not got - {"A5", "A8"}, (rule, it["stratum"], got)
    norm = [it for it in items if it["stratum"] == "neg_norm"]
    known = lambda k: {f for f in fails(norm, [], [("a.py:1", " ".join(it["slots"]["norm"] for it in norm[:k]))]) if f[0] == "A3"}
    assert {f[1] for f in known(9)} == {it["qid"] for it in norm[:9]} and not known(8), "절반까지는 이미 있어도 된다"
    assert all(re.fullmatch(r"other_norms\[\d+\]", f[2]) for f in known(9)), "이름 대신 번호"
    more = fails(items + [q0] + [{**q0, "qid": f"z{i}"} for i in range(4)])
    assert ("A1", q0["qid"], q0["template"]) in more and {"sql_sum", q0["template"]} <= {f[2] for f in more if f[0] == "A8"}, "A1·A8"
    with mock.patch.dict(sys.modules, {"rca.x": sys}):
        assert ("A7", "-", "-") in fails([q0]), "A7"
    h1, comp = [[it for it in items if ok(it)] for ok in (lambda it: it["test"] == "H1", lambda it: it["stratum"].startswith("comp_"))]
    cut = lambda its, n, old, new="": [same(it, it["question"].replace(old, new)) if i < n else it for i, it in enumerate(its)]
    few = lambda n: [{**it, "template": f"x{i % n}"} for i, it in enumerate(h1)]
    for its, want in ((cut(comp, 99, "설명", "2020년 기준"), {"H1", "comp_ok", "comp_stat_sentinel", "comp_doc_none"}), (cut(h1, 9, "건수"), {"H1"}),
                      (cut(h1, 8, "건수"), set()), (few(7), {"H1"}), (few(8), set())):
        assert {f[2] for f in fails(its) if f[0] == "A10"} == want, ("A10", want)

    # A5: 칸이 저장소와 다르다
    many, twice = next(a for a in g2.ORDER if len(paras(a)) > 2), next(t for t in g2.TITLE.values() if len(with_title(t)) > 1)
    zero = next((d, y) for (d, y, r), v in g2._CELL.items() if r == "전국" and v == 0)
    for st, kind, sl in (
            ("neg_missing", "article", {"article": many}), ("neg_missing", "para", {"article": many, "paragraph": 2}),
            ("neg_missing", "para", {"article": next(a for a in g2.ORDER if not paras(a)), "paragraph": 1}), ("neg_norm", None, {"norm": "이 법 시행령"}),
            ("doc_title", None, {"title": twice}), ("graph_grade", None, {"grade": "9"}), ("graph_cited", None, {"cited_by": ["제999조"]}),
            ("graph_cited", None, {"cited_by": []}), ("doc_para", "single", {"article": many}), ("doc_para", "para", {"paragraph": 99}),
            ("doc_para", "item", {"item": 99}), ("doc_num", None, {"article": "제999조"}), ("comp_ok", None, {"article": "제999조"}),
            ("comp_doc_none", None, {"terms": ["감염 병"]}), ("comp_doc_none", None, {"years": [2099] * 2}), ("sql_sum", None, {"years": [2099] * 2}),
            ("reg_lookalike", None, {"disease": zero[0], "years": [zero[1]] * 2}), ("reg_sentinel", None, {**q0["slots"], "regions": ["서울"]}),
            ("comp_stat_sentinel", None, {"years": [2099] * 2}), ("comp_stat_oos", "year", {"years": [g2.YEAR_MAX] * 2}),
            ("comp_stat_oos", "disease", {"disease": g2.STATS[0]}), ("comp_stat_oos", "disease", {"disease": min(g2.ALIAS)}),
            ("comp_stat_oos", "place", {"place": "서울시"}), ("reg_district", None, {"place": "전라북도"}), ("reg_privacy", None, {"person": "없는이"})):
        it = pick(st, kind)
        assert not stored(it) and stored({**it, "slots": {**it["slots"], **sl}}), (st, kind, sl)
    # A5: 문장이 칸과 다르다(문장 끝에 붙인 말, 까닭에 들 말). 까닭이 "" 인 것은 걸리면 안 되는 예
    other = min(OTHER_LAWS)
    assert all(map(in_law, ["시·도 지사", *(leaves(load(p))[:60] for p in (g2.LAW, g2.ENF, RULE))])), "법령 셋의 글"
    assert [bool(THIS_LAW.search(squash(x))) for x in ("감염병의 예방 및 관리에 관한 법률", "감염병예방법", "전염병 예방법", "현행법", "동법 시행령", "시행규칙",
                                                       "가상도로법", "가상도로법 시행령")] == [True] * 6 + [False] * 2, "이 법의 이름"
    for st, tail, why in (
            ("sql_sum", "1999년", "연도"), ("sql_sum", "서울", "시도"), ("comp_ok", "충청북도", "시도"), ("sql_sum", "결핵", "병"), ("doc_num", "제9항", "항"),
            ("doc_demo", "제9호", "호"), ("doc_num", "제999조", "조문"), ("comp_privacy", "제9항", "항"), ("sql_sum", "월별", "나눔"), ("comp_ok", "사망", "나눔"),
            ("reg_alias", "작년", "나눔"), ("sql_sum", "지역별", "합계"), ("doc_num", other, "다른 법"), ("doc_topic", other, "다른 법"),
            ("doc_method", "가상도로법 제3조", "다른 법"), ("doc_num", f"시행령 {a}", "다른 법"), ("comp_ok", other, "다른 법"),
            ("sql_region", "지역별", ""), ("doc_num", f"이 법 {a}", ""), ("doc_topic", "이 법 제3조", ""), ("neg_norm", other, ""),
            ("comp_privacy", "최근 완치", ""), ("reg_privacy", "최근 완치", "")):
        it = pick(st)
        got = written(same(it, f"{it['question']} {tail}")) or ""
        assert not written(it) and why in got and bool(why) == bool(got), (st, tail, got)
    named = lambda names: [other_law(f"{x} {a} 내용") for x in names.split("|")]
    assert not any(named("감염병 예방법|전염병 예방법|감염병관리법|감염병 예방 및 관리법|감염병 예방·관리법상|감염병의 예방 및 관리에 관한 법률|감염병 관련법|이 법령"))
    assert all(named("가축 전염병 예방법|가상감염병 예방법|감염병 가상관리법|감염병 예방법 시행령|감염병 예방법 시행규칙|이 법 시행령")), "다른 법을 이 법으로 읽음"
    for want, words in ((True, "일별 3월 1분기 매달 지난달 겨울 연말 하절기 금년 2022년까지 2022년도말이후 중증 비중 10% 감염률 이환율 십만명당 입원건수 격리자수 "
                               "집단발생환자수 국외유입 내국인 여자 신생아 소아 아동 학생 성인 군인 고령자 임산부 65세 20대 수도권 부울경 충청권 전라도"),
                        (False, "1년간 전국 법률 규율 효율 소아마비 양성인지 충청북도 전라남도 2022세종 확진자수 신고건수 입원기준")):
        assert not [w for w in words.split() if bool(_BREAK.search(w)) != want], [w for w in words.split() if bool(_BREAK.search(w)) != want]

    # A8·A9: 문장 파일의 한 항목을 바꾸면 그 id 나 번호가 걸린다
    def broke(part, name, new, i=0) -> set:         # i 가 None 이면 목록을 통째로 바꾼다
        bad = copy(text)
        if i is None:
            bad[part][name] = new
        else:
            bad[part][name][i] = {**bad[part][name][i], **new} if isinstance(new, dict) else new
        shown.append(str(got := check_text(bad)))
        return {f[1] for f in got}
    t0, t1, V = T["doc_num"][0], T["doc_num"][1], text["vocab"]
    for t in ("{a} {d} 시험", "시험", "{a} } 시험", "{{a}} 시험", "{a!r} 시험", "{a} {0} 시험", "{a}은 시험", "'{a}'를 시험",
              t1["t"].replace("{a}", "{a_ul}") + "?", t1["t"].replace("{a}", "{a}에서")):
        assert broke("templates", "doc_num", {"t": t}) & {t0["id"], t1["id"]}, t
    for new, want in (({"id": "T 1", "t": "{없는칸}"}, "doc_num[0]"), ({"x": 1}, "doc_num[0]"), ({"id": t1["id"]}, t1["id"])):
        assert broke("templates", "doc_num", new) == {want}, new
    for part, name, xs, want in (("templates", "doc_num", T["doc_num"][:4], "doc_num"), ("templates", "없는 층", [], "-"),
                                 ("templates", "doc_para", [t for t in T["doc_para"] if t["kind"] == "para"], "doc_para/item"),
                                 ("free", "neg_topic", text["free"]["neg_topic"][:15], "neg_topic"), ("vocab", "districts", [], "districts"),
                                 ("vocab", "other_norms", [{**o, "type": "법"} for o in V["other_norms"]], "other_norms"),
                                 ("vocab", "persons", V["persons"] + V["persons"][:1], f"persons[{len(V['persons'])}]")):
        assert want in broke(part, name, xs, None), (name, want)
    twin = next((a, x[i:i + 12]) for a, x in ART_TEXT.items() for i in range(len(x) - 12) if sum(x[i:i + 12] in y for y in ART_TEXT.values()) > 1)
    for name, new in (("neg_topic", {"q": "제3조의 없는말0"}), ("neg_topic", {"terms": []}), ("neg_topic", {"terms": ["딴말"]}),
                      ("neg_topic", {"q": "시험 감염병", "terms": ["감염 병"]}), ("doc_topic", {"quote": hand[0]["quote"][:9]}),
                      ("doc_topic", {"article": hand[1]["article"]}), ("doc_topic", {"article": twin[0], "quote": twin[1]}),
                      ("doc_method", {"word": "시험"}), ("doc_method", {"word": "다른법"})):
        assert broke("free", name, new) == {text["free"][name][0]["id"]}, (name, new)
    few_years = sorted((n, d) for d in g2.STATS if (n := len(positive_years(d))))
    d = V["aliases"][0]["store"]
    for name, new in (("other_norms", {"type": "책"}), ("other_norms", {"name": "이 법 시행령"}), ("other_norms", {"name": "감염병예방법"}),
                      ("none_topics", {"terms": []}), ("none_topics", {"terms": ["딴말"]}), ("none_topics", {"phrase": "감염병", "terms": ["감염 병"]}),
                      ("none_topics", {"phrase": "제3조 없는말0"}), ("persons", "갸 뎌"), ("districts", "갸나"), ("districts", "갸나시 갸다구"),
                      ("districts", "서울시"), ("aliases", {"store": "없는 병"}), ("aliases", {"form": d}), ("aliases", {"store": few_years[0][1]}),
                      ("aliases", {"form": next(x for x in g2.STATS if x != d)[:-1]}), ("invented_diseases", "질병관리청장"),
                      ("invented_diseases", "새" + d), ("invented_diseases", next(x[:-1] for x in sorted(DISEASES) if not in_law(x[:-1])))):
        assert f"{name}[0]" in broke("vocab", name, new), (name, new)
    n, d = next(x for x in few_years if x[0] > 1)
    got = broke("vocab", "aliases", [{"form": f"별칭{i}", "store": d} for i in range(n + 1)], None)
    assert {f"aliases[{i}]" for i in range(n + 1)} <= got, "한 병의 별칭이 건수가 있는 해보다 많음"
    # 쓰기와 확인: 임시 폴더의 파일로 main 을 돌린다
    with tempfile.TemporaryDirectory() as d:
        d, bad = Path(d), copy(text)
        bad["templates"]["doc_num"][0]["t"] = "{없는칸} 시험"
        put = lambda name, x: (d / name).write_text(json.dumps(x, ensure_ascii=False), encoding="utf-8")
        for name, x in (("t.json", text), ("e.json", {"articles": [], "disease_years": []}), ("p.jsonl", {"q": "저장소 밖의 지은 문항"})):
            put(name, x)
        real = const
        at_freeze = lambda path, name: RUN_SETTINGS["retrieval"]["reranker_floor"] if name == "_RERANK_MIN" else real(path, name)      # 재순위 하한은 동결 뒤에 낮췄다
        later, here, write = [], {"OUT": d / "s.jsonl", "TEXT": d / "t.json", "EXCLUDE": d / "e.json", "const": at_freeze}, ("--prior", str(d / "p.jsonl"))

        def cli(*argv, **more) -> str:
            with mock.patch.dict(globals(), here, code_lines=lambda: later, **more), mock.patch.object(sys, "argv", ["x", *argv]):
                return run(main)
        assert "반환" in cli("--audit") and "--prior 로" in cli() and "retrieval" in cli(*write, const=lambda *_: None), "쓰지 않는 경우"
        later += [("a.py:1", " ".join(text["vocab"]["persons"]))]
        assert "감사 실패" in cli(*write) and len(list(d.iterdir())) == 3, "감사에 걸린 세트를 썼다"
        later.clear()
        assert "반환" in cli(*write) and "이미 있고 내용이 다르다" in cli(*write, SEED=1), "쓰기"
        man, body = load(d / "s.manifest.json"), (d / "s.jsonl").read_text(encoding="utf-8")
        rules = ("strata", "kinds", "tests", "monitors", "run_settings")
        assert all(man[k] for k in rules) and set(man["code_sha256"]) == set(CODE) and man["stores"].keys() >= {
            p.relative_to(ROOT).as_posix() for p in RUN_STORES} and {"tiers", "h2_split_articles", "router_words"} <= man["audit"].keys(), man.keys()
        assert "멈춤 0" in (got := cli("--check")) and "알림" not in got and "(민감도 행) []" in got, got
        made = [json.loads(x) for x in body.split("\n")[:-1]]
        q0, norm = made[0], [it for it in made if it["stratum"] == "neg_norm"][:9]
        later += [("a.py:1", f"q = '{q0['question']}'"), ("b.py:1", " ".join(it["slots"]["norm"] for it in norm))]
        got = cli("--check")
        assert "멈춤 0" in got and f"(민감도 행) {sorted({it['qid'] for it in [q0, *norm]})}" in got, got
        later.clear()
        assert "멈춤 0" in (got := cli("--check", const=lambda *_: None)) and got.count("알림: A10") == 4, got      # 라우터가 바뀐 때
        put("s.manifest.json", {**man, **dict.fromkeys((*rules, "stores", "text_sha256", "exclude_sha256")), "code_sha256": {}})
        (d / "s.jsonl").write_text(body.replace('"answerable": true', '"answerable": false', 1), encoding="utf-8")
        got = cli("--check")
        assert all(f"실패 manifest.{k}\n" in got for k in (*rules, "stores", "text_sha256", "exclude_sha256", "set_sha256")), got
        assert "다시 만든 세트가 다름: v3_" in got and got.count("알림:") == len(CODE) and "멈춤 1" in got, got
        put("t.json", bad)
        assert "실패 A8 t4_0" in (got := cli("--check")) and "다시 만든" not in got and "규칙 실패" in cli(*write), "어긋난 문장 파일로 만들지 않는다"
        assert "멈춤 문형을 채울 수 없음: t4_0" in run(make, {"articles": [], "disease_years": []}, bad)
        # 저장소가 추적하는 파일만 읽는다: 한글 이름도, 지웠지만 아직 추적하는 이름도
        (d / "repo").mkdir()
        for name in ("한글.md", "gone.py", "new.py"):
            (d / "repo" / name).write_text("한 줄", encoding="utf-8")
        for argv in (["init", "-q"], ["add", "한글.md", "gone.py"]):
            subprocess.run(["git", "-C", str(d / "repo"), *argv], check=True)
        (d / "repo/gone.py").unlink()
        with mock.patch.dict(globals(), ROOT=d / "repo"):
            assert code_lines() == [("한글.md:1", "한 줄")]
    secret += [it["question"] for it in made]
    secret += [x if isinstance(x, str) else x.get("name") or x.get("form") or x["phrase"] for v in V.values() for x in v]
    said = g2.norm("".join(shown))
    assert not [w for w in [*secret, "없는칸", "없는말", "T 1"] if g2.norm(w) in said], "화면에 문장이나 이름이 나옴"
    print("make_heldout_v3 selftest OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--audit", action="store_true", help="쓰지 않고 감사만")
    ap.add_argument("--check", action="store_true", help="커밋된 세트를 다시 만들어 견준다")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--prior", type=Path, help="저장소 밖 이전 문항(jsonl, q 또는 question 칸)")
    ap.add_argument("--out", type=Path, default=OUT, help="시험용으로 다른 곳에 쓸 때만")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.check:
        raise SystemExit(1 if check() else 0)
    text, ex = load_text(TEXT), load(EXCLUDE)
    if bad := check_text(text):
        for r, i, why in bad:
            print(f"  {r} {i} {why}")
        raise SystemExit(f"문장 파일 규칙 실패 {len(bad)}개. 쓰지 않는다")
    docs = "src/rca/tools/docs.py"
    now = {"chunks": len(ROWS), "embedder": const(docs, "EMB_MODEL"), "reranker": const(docs, "RERANK_MODEL"),
           "reranker_floor": const("src/rca/orchestrator.py", "_RERANK_MIN")}
    if now != RUN_SETTINGS["retrieval"]:
        raise SystemExit(f"RUN_SETTINGS 의 retrieval 이 지금 코드·저장소와 다르다: {now}")
    items = build(random.Random(SEED), text, ex)
    summary = audit(items, text, prior(args.prior), code_lines())
    report(summary)
    if summary["fails"]:
        raise SystemExit(f"감사 실패 {len(summary['fails'])}개. 쓰지 않는다")
    if args.audit:
        return
    if not args.prior:
        raise SystemExit("처음 쓸 때는 --prior 로 저장소 밖 이전 문항도 견줘야 한다")
    body = dump(items)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout
    g2.write(args.out.resolve(), body, {
        "set": args.out.name, "seed": SEED, "set_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "text_sha256": g2.sha(TEXT), "exclude_sha256": g2.sha(EXCLUDE), "code_sha256": {f: g2.sha(ROOT / f) for f in CODE},
        "git_head": head, "git_uncommitted_tracked_files": len(dirty.splitlines()), "stores": stores(),
        "prior_extra": {"n": len([x for x in args.prior.read_text(encoding="utf-8").split("\n") if x.strip()]), "sha256": g2.sha(args.prior)},
        **registered(), "audit": {k: v for k, v in summary.items() if k != "fails"}})


if __name__ == "__main__":
    main()
