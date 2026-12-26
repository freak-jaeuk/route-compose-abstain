"""Orchestrator — 질의를 라우팅·실행·검증하고 ANSWER/ABSTAIN을 결정한다.
CLARIFY는 상태 모델에만 정의돼 있고 내보내는 코드 경로가 없다.

흐름:  PII 게이트 → route(+라우터 신뢰도 게이트) → 고정 계획(COMPOSITE는 문서 경로 다음 SQL 경로. 질문을 문서 절
       하나와 통계 절 하나로 나눌 수 있으면 각 경로에 제 절을 준다 — split_composite, 결과를 합치거나 서로 맞춰 보지는
       않는다) → 경로마다 예산(deadline) 확인 → 도구 실행(켜진 실패 사유면 거절) → 근거 게이트 → (generate=True면) 답변 생성.
거절은 답변 생성 전에 판정한다. 답을 쓴 뒤의 거절은 _generate 가 정하는 것뿐이다: 답을 쓴 LLM 이 근거로는 답할 수 없다고 하거나,
확신을 0.1 이하로 적거나, 통계만 보고 쓴 답이 환자라고 하지 않은 사람을 센 것이 글 검사(_PEOPLE)에 걸린 경우다.
모든 도구 호출은 tracer.step으로 계측된다. AbstainReason 으로 매핑되는 예외는 SQL 도구의 SqlError 뿐이고
(저장소를 읽지 못한 sqlite 오류도 SqlError 로 바뀐다), 문서·그래프 검색의 예외는 run_query 밖으로 전파된다.
답변 생성의 LLM 오류와 형식이 틀린 응답은 근거 나열 답으로 대신하고 st.degraded 로 표시한다. trace 에 ok=false
줄이 남는 것은 tracer.step 블록 안에서 난 예외뿐이다.

계획형(planned) 오케스트레이션이다. 켜진 관문에서 예산 초과·근거 부족·범위 밖은 답이 아니라 거절이다
(꺼진 관문은 질의를 다음 단계로 넘긴다).
"""

from __future__ import annotations

import re
import time
import unicodedata
from functools import lru_cache
from typing import NamedTuple

from . import llm, router
from .state import Budget, RunState
from .tools import docs as docs_tool
from .tools import graph as graph_tool
from .tools import sql as sql_tool
from .tools.statute import Look
from .trace import Tracer

# 예외/상황 → 거절 사유 코드
EXC_REASON = {
    "OUT_OF_SCHEMA": "OUT_OF_SCHEMA",
    "PRIVACY_RESTRICTED": "PRIVACY_RESTRICTED",
    "SQL_EXECUTION_FAILURE": "SQL_EXECUTION_FAILURE",
}
COMPOSITE_PLAN = {"COMPOSITE": ["DOCUMENT", "SQL"]}   # v0.1: 서술+통계

# 거절 트리거 전체. leave-one-trigger-out ablation은 여기서 하나씩 빼서 실행한다.
ALL_TRIGGERS = frozenset({
    "INSUFFICIENT_EVIDENCE", "PRIVACY_RESTRICTED", "OUT_OF_SCHEMA",
    "GRAPH_PATH_NOT_FOUND", "SQL_EXECUTION_FAILURE", "SOURCE_CONFLICT",
    "LOW_ROUTER_CONFIDENCE", "BUDGET_EXCEEDED",
})

_RERANK_MIN = 0.02     # 문서 rerank 점수 하한 (근거 게이트). 답 없는 개발 질문은 0.02 와 0.15 사이에 거의 없다(docs/IMPLEMENTATION.md §7)


class Agents:
    """도구 3종을 한 번 로드해 재사용. 모델·DB 로드가 비싸므로 프로세스당 1회."""

    def __init__(self):
        if not sql_tool.DB.exists():   # SQL 저장소는 질의마다 연다: 그래프·문서처럼 시작할 때 없거나 읽지 못하면 멈춘다
            raise FileNotFoundError(f"SQL 저장소 없음: {sql_tool.DB} (RCA_DATA_DIR 폴더에도 structured/kdca.db 가 있어야 한다)")
        try:
            sql_tool._domain(sql_tool.DB)
        except sql_tool.SqlError as e:
            raise RuntimeError(f"SQL 저장소를 읽지 못한다: {sql_tool.DB} ({e})") from e
        self.docs = docs_tool.DocAgent()
        self.graph = graph_tool.GraphAgent()

    # ── NL → QuerySpec (SQL 경로) ────────────────────────────
    def parse(self, q: str, context: str | None = None) -> "Parsed":
        """질문에서 질병·연도·지역·집계를 규칙으로 읽는다(LLM 없음). 읽지 못한 조건이 있으면 unresolved 에 적는다 —
        조건을 버리고 더 넓은 범위(전체 질병·전국·모든 해)의 합계를 답하지 않게 SQL 다리가 범위 밖으로 거절한다.
        context(복합 질문 전체)를 주면 q(통계 절)에 없는 병·연도·시도를 거기서 채운다."""
        kiwi = getattr(getattr(self, "docs", None), "kiwi", None) or _kiwi()
        return parse_question(q, self.graph.aliases, kiwi, context)

    def nl_to_queryspec(self, q: str) -> tuple[sql_tool.QuerySpec, int, int]:
        """parse 의 QuerySpec(토큰 수는 0 — LLM 을 쓰지 않는다)."""
        return self.parse(q).spec, 0, 0


_REGIONS = list(sql_tool.SIDO)   # 시도 17곳(저장소의 지역 이름). 개인정보 게이트와 같은 목록
# 시도의 다른 표기 → 저장소 이름(닫힌 목록: 정식 명칭, 옛 명칭, 흔한 줄임). '전남광주'는 저장소에 따로 있는 칸이다
# (2026년부터 19개 질병에 전남·광주와 별개의 값이 있다). 시도별(by_region) 집계는 그 칸이 0이 아닐 때만 행으로 낸다.
_SIDO_FORMS = {r: r for r in _REGIONS} | {"전남광주": "전남광주"} | {
    "서울시": "서울", "서울특별시": "서울", "부산시": "부산", "부산광역시": "부산", "대구시": "대구",
    "대구광역시": "대구", "인천시": "인천", "인천광역시": "인천", "광주시": "광주", "광주광역시": "광주",
    "대전시": "대전", "대전광역시": "대전", "울산시": "울산", "울산광역시": "울산", "세종시": "세종",
    "세종특별자치시": "세종", "경기도": "경기", "강원도": "강원", "강원특별자치도": "강원", "충청북도": "충북",
    "충청남도": "충남", "전라북도": "전북", "전북특별자치도": "전북", "전라남도": "전남", "경상북도": "경북",
    "경상남도": "경남", "제주도": "제주", "제주특별자치도": "제주"}
_FORMS_BY_LEN = sorted(_SIDO_FORMS, key=len, reverse=True)
_MERGED_YEAR = 2026   # 이 해부터 광주·전남 건수의 일부가 '전남광주' 칸에 따로 있다(그 앞 해의 칸은 0 이거나 −1 표식)
# 시도 이름 바로 뒤에 붙는 조사·말. 여럿이 이어 붙어도 된다('서울에서만', '부산이나', '서울시민')
_PARTICLES = re.compile(r"(?:에서|에게|에선|에는|에도|에만|엔|에|서|의|은|는|이|가|을|를|과|와|도|만|까지|부터|으로|로|"
                        r"하고|이랑|랑|이나|나|보다|처럼|지역|내|시민|도민|주민)+")
_SUB_UNIT = ("시", "군", "구", "읍", "면", "동", "리")   # 시도 아래 행정구역 이름 끝
_DIRECTION = re.compile(r"(?:동|서|남|북|중|동남|동북|서남|서북)(?:부|쪽|측)|영동|영서")   # '경기 북부' 따위
_NOT_GYEONGGI = re.compile(r"침체|불황|호황|회복|부양|대회|시합|일정|결과|기간|중계|일으|나빴|좋았|좋지|어려")
_REGION_GROUP = re.compile(r"수도권|호남|영남|충청권|충청도|경상도|전라도|경상권|전라권|대경권|동남권|서남권|부울경|권역|"
                           r"(?<![가-힣])(?:충청|경상|전라)(?![북남가-힣])|(?<![가-힣])광역시(?!도)")   # 시도 여럿을 묶은 이름(읽지 않는다)
_EXCLUDE = re.compile(r"제외|빼고|빼면|뺀|말고|이외|아닌|(?<![가-힣])외(?![가-힣])")   # '서울 제외' — 빼고 셀 수 없다
# '나이는 따지지 말고'는 조건이 아니라서 읽기 전에 지운다('서울만 따지지 말고'는 남아서 _EXCLUDE 가 거절한다)
_NO_MATTER = re.compile(r"((?:^|[,.?!\n]|년[에도]?)\s*)(?:(?:나이|연령대?|성별|남녀|지역|시도|국적|어디서\s*[가-힣]{1,4}(?:는지|든지?))(?:별로|[은는을를도로])?[\s,]*){1,3}"
                        r"(?:따지|가리|나누)지\s*말고")
# 저장소에는 발생 건수만 있다. 다른 측정값(사망·비율·평균)을 물으면 건수로 답하지 않는다. 풀어 쓴 말도 본다('입원한 수두 환자 수', '몇 명이 숨졌나').
# 풀어 쓴 말은 그 사람들의 수를 물을 때만(_ASK) 거절한다. '걸린 아이를 키워요. 2022년 …' 같은 배경 이야기는 지나친다
_OUTCOME = (r"접종|백신|주사|입원|집단\s*발생|검사(?!\s*(?:받은|한)\s*(?:사람|분)\s*(?:중|가운데)\S{0,2}\s*(?:확진|양성))|"
            r"격리|완치|재감염|회복|퇴원|접촉|의심\s*(?:신고|사례)")
# 절이 끝나는 말. '가운데·에서·다 해서·합쳐서·신고·보고·앓고 있는'은 끝이 아니다
_END = (r"[가-힣](?:(?:(?<!가운)데|(?<!에)(?<!다 해)(?<!합쳐)서|(?<![신보])고(?!\s*[있계])|니까|지만|길래)요?|"
        r"(?<=[에예어아해네래대까여워셔돼든])(?<!년에)요|죠|니다)[\s,]")
# 사람의 수를 묻는 말('몇 주·몇 건·얼마나 쉬어야'는 아니다). 바로 뒤에서 '필요 없다·아니라'고 하면 묻는 것이 아니다
_COUNT = (r"(?:몇(?=\s*(?:명|분|사람|인|이|일까|되|돼|[?.!]|$))|"
          r"얼마(?=나?요?\s*(?:[?.!]|$)|나\s*(?:되|돼|됐|된|있(?!다가|어야)|많|나[오온왔])|인[가지데]|[예였]|입|쯤|\s*정도)|"
          r"(?<=[\s자람들분])수(?:(?![가-힣])|[는가를도와랑로나죠야]|의(?!사)|요(?!일)|하고|예요|인[가지데]|일까|입니|만(?!\s*명))|숫자|인원)(?!\S{0,2}\s*(?:필요\s*없|없어도|아니라))")
# 그 사람들 이야기가 끝나는 곳: 환자·걸린 사람·건수를 따로 세거나, 절차·기준을 묻거나, '많은 OO병은'처럼 병을 꾸미거나, 절이 바뀐다
_STOP = (r"(?:환자|확진자|감염자)(?:들)?(?:[은는이가]|\s*[수몇])|(?:걸린|감염된|확진된)\s*(?:사람|분)(?:들)?(?!\s*(?:중|가운데))|건수|발생|아니라|"
         r"절차|수칙|지침|(?<!년)(?<!년 )기준(?=[,과와을를은는이])|(?<!가장 |제일 )(?:많(?:은|다는|던)|대부분이라는)\s|[과와랑]\s+(?=\d{4})|"
         rf"[은는]\s*(?:모두\s*)?몇\s*명\S{{0,2}}\s*(?:걸[렸리]|감염|확진|번졌)|{_END}")
# '입원 현황·입원한 사람 통계·아이들 이야기예요'. 뒤에서 환자를 따로 세면 배경 이야기다
_STAT = (r"\s*(?:(?:통계|건수|현황|추이|규모)(?!\S{0,2}\s*없)|(?:얘기|이야기)(?=이?[예에]요|요|입니다|인데))"
         rf"(?![^.?!\n]*(?:[.?!]|데|다가|다만,?|없고)\s.*(?:건수|(?:환자|감염자|걸[린렸]).{{0,12}}?{_COUNT}|{_COUNT}.{{0,6}}걸[린렸]))")
# 사람들을 말한 바로 뒤가 그 수를 묻는 말인가: 글이 끝남('…입원한 분만요'), _STAT, '만', '가운데', 수, 있나요
_ASK = (r"(?:들)?(?:으로요|[은는이]?요?[.!?\s]*$|"
        rf"{_STAT}|"
        r"만(?=[^.?!\n]{0,12}(?:알[려고]|보[여려]|따로|골라|추려|뽑|세[면어서고려]|쳐서|한정|궁금|부탁|필요|주세|요?[.?!\s]*$))|"
        rf"\s*(?:중|가운데)(?=(?:(?!{_END})[^.?!\n]){{0,40}}?(?:{_COUNT}|통계|알려|[.?!\s]*$))|"
        rf"[은는이가의만]?요?(?=[\s,몇얼수숫인])(?:(?!{_STOP})[^.?!\n]){{0,30}}?{_COUNT}|"
        r"[은는이가도]?(?:\s*(?:혹시|정말|진짜|많이|더|또|그\s*해|그때|\d{4}\s*년\S{0,2}|[가-힣]{1,8}(?:에서?|으?로)[는도]?|(?:하나|한\s*(?:명|분|사람))\S{0,3})){0,4}"
        r"\s*[있계][^.?!\n]{0,8}(?:\?|나요|까요))")
_WHO = rf"(?:\s*(?!뒤|후|다음|때|결과)[가-힣A-Za-z()]{{1,15}}(?<!데))?\s*(?:분|사람|환자|이들|경우|아이|아기|애|어른){_ASK}"
# 옮은 곳을 말한 뒤: 그 사람들의 수나 그 병의 건수('외국에서 걸려 들어온 뎅기열은 몇 건')
_FROM = rf"(?:{_WHO}|\s*[가-힣A-Za-z\d()]{{1,15}}(?<!데)(?:\s+(?:\d{{4}}년\S{{0,2}}|발생|모두)){{0,2}}\s*(?:몇\s*(?:건|명)|건수))"
_MEASURE = re.compile(r"사망|치명|발생률|유병률|발병률|감염률|이환율|비율|비중|점유율|증가율|감소율|[\d천백만]+\s*명\s*당|"
                      r"\d*\s*인\s*당|인구\s*수?\s*(?:대비|비례)|평균|중앙값|백분율|퍼센트|%|중증\s*환자|"
                      rf"(?:{_OUTCOME})\s*(?:건수|횟수|인원|환자{_ASK}|자{_ASK}|자\s*수|수(?:(?![가-힣])|[는가를])|률|율)|(?:{_OUTCOME})(?:{_STAT}|[은는이]?요?[.!?\s]*$|[은는을를이가]?\s*몇\s*(?:명|분|건))|"
                      rf"(?:희생자|중환자|의심\s*환자(?!\s*(?:중|가운데)\S{{0,2}}\s*(?:실제|확진|양성))){_ASK}|"
                      rf"(?:돌아가(?:신|셨던)|숨(?:진|졌던)|죽(?:은|었던)|희생된|나은|목숨을?\s*잃은|숨을?\s*거둔|세상을?\s*(?:떠난|뜬)|"
                      rf"(?:{_OUTCOME})[을를]?\s*(?:(?:받|맞)(?:은|았던|고\s*[간온]|아\s*본)|한|했던|하셨던|된|됐던|되셨던|중인)){_WHO}|"
                      r"(?:몇\s*(?:명(?!으로)|분|사람|건)|얼마나(?!\s*(?:심|아프)))(?:(?![요죠고데지]\s)[^.?!,]){0,12}(?:돌아가[시셨]|숨[지졌]|죽[었는나]|목숨을|세상을\s*[떠뜨떴]|희생|"
                      rf"(?:{_OUTCOME})(?:[을를]?\s*(?:받|맞)았|했|됐|되었|하였))")
# 저장소에는 모든 환자를 합한 건수만 있다. 일부 집단(유입 경로·성별·연령…)의 건수를 물으면 전체 건수로 답하지 않는다
_SUBSET = re.compile(r"해외\s*유입|국내\s*(?:발생|감염(?!병))|국외\s*(?:유입|감염)|외국인|내국인|남성|여성|남자|여자|어린이|"
                     r"영유아|유아|아동|신생아|영아|청소년|노인|고령자|고령층|성인|학생|유치원생|군인|장병|임신부|임산부|남녀|"
                     r"소아(?!마비)|(?<!\d)\d{1,3}\s*세(?!종)|(?<!\d)[1-9]0\s*대|(?:몇|\d)\s*마리|"
                     rf"\d{{1,3}}\s*살\s*(?:이상|이하|미만|넘은|안\s*된)(?=(?:(?!{_END}|[과와랑]\s+\d{{4}})[^.?!\n]){{0,40}}?(?:{_COUNT}|건수|현황|추이|통계)|[가-힣\s]{{0,8}}[.?!\s]*$)|"
                     rf"해외\s*감염(?!\s*포함)(?:자\s*수|\s*(?:건수|현황|추이|통계|만)|{_FROM})|"
                     rf"(?:국내|나라\s*안|한국\s*땅)에서\s*(?:걸린|감염된|(?:[가-힣]+\s+){{0,4}}(?:옮은|(?:물[려린]|먹[은고])[가-힣\s]{{0,20}}걸린)){_FROM}|"
                     rf"여기서\s*(?:[가-힣]+\s+){{0,3}}(?:옮은|물려[가-힣\s]{{0,15}}걸린){_FROM}|"
                     rf"(?:외국|해외|국외)\s*(?:(?!유[행명]|시작|번[지진]|퍼[지진]|흔한|[가-힣]*병인)[가-힣]+\s+){{0,3}}(?:걸린|감염된|옮은|유입된|입국한|(?:들어|다녀)?온){_FROM}|"
                     rf"(?:(?:걸려|옮아|얻어|달고)[가-힣]*|걸린\s*채로?)\s*(?:(?!병원|보건소|응급실|신고|진료)[가-힣]+\s+){{0,3}}(?:(?:들어|돌아)?온|귀국한|입국한){_FROM}|"
                     rf"(?:걸린|앓은|감염된|확진된)\s*(?:아이|아기|애|어른)(?!\s*어른\s*(?:다|모두|합)){_ASK}|"
                     rf"(?:아이|아기|애|어른)(?:들)?(?:{_STAT}|(?:\s+[가-힣A-Za-z()]{{1,15}})?\s*(?:환자|확진자){_ASK}|[은는]\s*몇\s*명|"
                     r"[이가]?\s*몇\s*명(?!이\s|(?:이나)?\s*(?:결석|아[파프픈]|빠|쉬)|인\s*반))|어른(?:들)?[은이]\s*몇\s*분")
# 'X별'·'X 단위'의 X 가운데 저장소가 가진 집계 축(연도 × 시도). 다른 X(연령·월·시군구·보건소…)는 저장소에 없다
_AXES = {"시도": "by_region", "광역시도": "by_region", "지역": "by_region",
         "연도": "by_year", "년도": "by_year", "연": "by_year", "년": "by_year", "연간": "by_year"}
_NOT_AXIS = {"개", "차", "선", "판", "분", "감", "각", "유", "작", "조"}   # 개별·차별·선별·판별·분별·감별·각별·유별·작별·조별
_BY_YEAR_W = re.compile(r"추이|추세|동향|변화|흐름|매년|매해|해마다|연도\s*마다|년도\s*마다|각\s*연도|"
                        r"어느\s*해(?![가-힣])|(?:가장|제일)\s*(?:많|적)[가-힣\s]{0,12}(?<![가-힣])(?:해|연도)(?:[는가를도의에엔인]|였)?(?![가-힣])")
_BY_REGION_W = re.compile(r"각\s*(?:광역)?(?:시도|지역)|(?:시도|지역)\s*(?:마다|중|별?\s*순위)|어느\s*(?:시도|지역)|"
                          r"\d+\s*개\s*(?:시도|지역)|(?:가장|제일)\s*(?:많|적)[가-힣\s]{0,12}(?:시도|지역|곳)|"
                          r"(?:이상|이하|넘는|넘은|초과|미만)[가-힣\s]{0,8}(?:시도|지역)")
_COMPARE_W = re.compile(r"비교|대비|증감|차이|보다|몇\s*배|더\s*(?:많|적)|중\s*(?:어디|어느)|각각")
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d\d)(?!\d)(?!명|개|회|번|원|%|건(?!수))")   # 붙여 쓴 '2000명'은 연도가 아니다
_RECENT = re.compile(r"최근\s*(\d{1,2})\s*(?:개\s*)?년")
_BASE_YEAR = re.compile(r"(?:19|20)\d\d\s*년?\s*(?:도\s*)?기준")
_RANGE = re.compile(r"(?:19|20)\d\d\s*년?\s*(?:도\s*)?(?:부터|에서|~|∼|〜|-|–|—)\s*(?:19|20)\d\d|"
                    r"(?:19|20)\d\d\s*년?\s*(?:과|와|및)\s*(?:19|20)\d\d\s*년?\s*사이")
_OPEN = re.compile(r"(?:19|20)\d\d\s{0,3}년?\s{0,3}(?:도\s{0,3})?(?:이후|이전|이래|부터|까지|전(?:에|엔|의|까지|부터)|후(?:에|엔|의|로|부터)|"
                   r"~(?!\s{0,3}(?:19|20)\d\d))|이후|이전|이래(?!요)|현재까지|지금까지")   # 연도가 하나일 때만 본다
# 4자리 연도로 읽지 못하는 시간 표현: 두 자리 연도('23년), 상대 시점, 반기·분기·월·주차·계절, '최근'만
_OTHER_TIME = re.compile(r"(?<!\d)\d{1,3}\s*년|재작년|작년|지난\s*해|올해|올\s*한\s*해|금년|전년|내년|상반기|하반기|분기|"
                         r"(?<!\d)\d{1,2}\s*월|이번\s*달|지난\s*달|\d{1,2}\s*주\s*차|"
                         r"(?<![가-힣])(?:봄|여름|가을|겨울|환절기|연말|연초)|하절기|동절기|장마철|추석|설날|명절|연휴|방학|년대|"
                         r"(?<=년)\s{0,2}(?:초|말|상순|중순|하순|초반|중반|후반|전반)(?:에|엔|의|까지|부터|쯤|경)(?:[는은도만])?(?![가-힣])|"   # '2024년 초에'
                         r"제\s*\d+\s*주|(?<![가-힣])(?:초|말|상순|중순|하순|초반|중반|후반|전반)(?![가-힣])|최근")
_KIWI = None


def _kiwi():
    global _KIWI
    if _KIWI is None:
        from kiwipiepy import Kiwi
        _KIWI = Kiwi()
    return _KIWI


class Parsed(NamedTuple):
    spec: sql_tool.QuerySpec
    unresolved: str | None   # 읽지 못한 조건(있으면 SQL 다리는 OUT_OF_SCHEMA)


@lru_cache(maxsize=8192)
def _sido_go(rest: str) -> tuple[tuple[str, ...], bool] | None:
    """rest 를 시도 표기 0개 이상 + 조사로 끝까지 읽는다(앞 조각마다 한 번만 계산한다)."""
    if not rest:
        return (), False
    if _PARTICLES.fullmatch(rest):
        return (), True
    for form in _FORMS_BY_LEN:
        if rest.startswith(form) and (r := _sido_go(rest[len(form):])) is not None:
            return (_SIDO_FORMS[form],) + r[0], r[1]
    return None


def _sido_seq(token: str) -> tuple[tuple[str, ...] | None, bool]:
    """낱말 하나를 시도 표기 하나 이상과 조사로 읽는다('서울에서만', '대구경북', '서울시민'). 반환 (시도들, 조사가
    붙었나). 시도 표기로 시작하지 않으면 ((), False), 시도 표기로 시작하지만 끝까지 읽지 못하면 (None, False)
    ('서울대병원', '경기남부' — 버리지 않고 거절하게). 24자보다 긴 낱말은 읽지 않는다(조사 식의 되짚기를 묶어 둔다)."""
    if not token.startswith(tuple(_FORMS_BY_LEN)):
        return (), False
    return (len(token) <= 24 and _sido_go(token)) or (None, False)


def _tokens(text: str) -> list[tuple[str, bool]]:
    """(낱말, 바로 앞에 목록 구분 기호가 있었나). 공백과 ·ㆍ,/、&+ 에서 자르고 낱말 앞뒤의 문장부호는 뗀다."""
    out, sep = [], False
    text = re.sub(r"((?:19|20)\d\d(?:\s{0,3}년(?:도)?)?)(?=[가-힣])", r"\1 ", text)   # '2023년서울'·'2023서울' 의 연도와 시도를 뗀다
    for piece in re.split(r"(\s+|[·ㆍ,/、&+])", text):
        if not piece or piece.isspace():
            continue
        if len(piece) == 1 and piece in "·ㆍ,/、&+":
            sep = True
            continue
        if (t := re.sub(r"^[^가-힣A-Za-z0-9]+|[^가-힣A-Za-z0-9]+$", "", piece)):
            out.append((t, sep))
        sep = False
    return out


def _regions(text: str, aliases: dict, kiwi, names: set) -> tuple[list[str], str | None, str | None]:
    """(시도 목록, 시도 아래 지명, 시도 표기로 시작하지만 읽지 못한 낱말). 낱말 단위로 읽는다(다른 지명 안의 시도
    이름은 시도가 아니다: 해운대구 ≠ 대구). 조사·구분 기호 없이 시도 뒤에 붙은 시도는 목록이고('서울 부산'), 지명·방위는
    시도 아래 지역이다('서울 은평', '경기 북부', 경기도 바로 뒤의 '광주시')."""
    toks = _tokens(text)
    regions, place, bad = [], None, None
    for i, (t, _) in enumerate(toks):
        rs, particle = _sido_seq(t)
        if rs is None:
            bad = bad or t
            continue
        nxt = toks[i + 1][0] if i + 1 < len(toks) and not toks[i + 1][1] else ""
        if rs == ("경기",) and not t.startswith("경기도") and _NOT_GYEONGGI.match(nxt):
            continue   # 경기 침체·경기 대회·경기를 일으킨: 경기도가 아니다
        for r in rs:
            if r not in regions:
                regions.append(r)
        if not rs or not nxt:
            continue
        if (nrs := _sido_seq(nxt)[0]):
            if rs[-1] == "경기" and nrs[0] == "광주" and not particle:   # '경기 광주' (조사가 낀 '경기도의 광주시'는 아래)
                place = place or f"{t} {nxt}"
        elif (re.match(r"[가-힣]", nxt) and not any(graph_tool.find_diseases(nxt, aliases))
              and any(x.tag == "NNP" for x in kiwi.tokenize(nxt)[:1])):   # 방위어는 parse_question 이 질문 전체에서 본다
            place = place or f"{t} {nxt}"
    for tk in kiwi.tokenize(text):   # 시도가 아닌 고유명사가 행정구역 이름 끝(시·군·구…)이면 시도 아래 지역이다
        if (tk.tag == "NNP" and tk.form.endswith(_SUB_UNIT) and tk.form not in _SIDO_FORMS
                and not tk.form.endswith("기구")   # 세계보건기구
                and not any(tk.form in n or graph_tool.compact(tk.form) in graph_tool.compact(n) for n in names)
                and not any(graph_tool.find_diseases(tk.form, aliases))):
            place = place or tk.form
    return regions, place, bad


def _years(text: str) -> tuple[list[int] | None, str | None, str | None]:
    """([시작, 끝] 또는 None(연도 없음), 읽지 못한 연도 조건, 떨어진 연도들). '최근 N년' = 데이터 최신연도(또는
    'YYYY년 기준')까지 N년. 한쪽만 열린 기간('2020년 이후', '2023년까지')은 읽지 않는다. 떨어진 연도 여럿('2019년과
    2023년')은 범위 말(부터·~·사이)이 없으면 셋째 값으로 알린다 — 연도별로 보일 때만 그 사이를 다 보여 답한다."""
    ys = sorted({int(y) for y in _YEAR.findall(text)})
    if (m := _RECENT.search(text)):
        n = int(m.group(1))
        if n < 1 or (ys and not (len(ys) == 1 and _BASE_YEAR.search(text))):
            return None, f"읽지 못한 '최근 N년'({m.group(0)})", None
        end = ys[0] if ys else sql_tool.YEAR_MAX
        return [end - n + 1, end], None, None
    if not ys:
        return None, None, None
    if len(ys) == 1:
        if (m := _OPEN.search(text)):
            return None, f"열린 기간({m.group(0)})", None
        return [ys[0], ys[0]], None, None
    gap = not (ys == list(range(ys[0], ys[-1] + 1)) or (len(ys) == 2 and _RANGE.search(text)))
    return [ys[0], ys[-1]], None, (f"떨어진 연도 여럿({', '.join(map(str, ys))})" if gap else None)


def _axes(q: str) -> tuple[set, str | None]:
    """'X별'·'X 단위'에서 집계 축을 읽는다(가운뎃점·빗금은 뺀다: 시ㆍ도별 = 시/도별 = 시도별). (축 집합, 저장소에 없는
    단위). '별도로'·'별로', 특별시, 개별·선별 따위와 '전국 단위'(= 전국 합계)는 축이 아니다."""
    qn = re.sub(r"[·ㆍ/]", "", q)
    axes, unknown = set(), None
    for m in re.finditer(r"([가-힣]+)(\s*)(별|단위)", qn):
        x, spaced, kind = m.groups()
        if (y := re.sub(r"^(?:각|전국|개)", "", x)) in _AXES:   # 각시도별·전국시도별·17개시도별·각연도별
            x = y
        if (a := _AXES.get(x)):
            axes.add(a)
        elif not ((kind == "단위" and x == "전국") or x.endswith(("특", "식")) or x in _NOT_AXIS
                  or (kind == "별" and spaced and qn[m.end():m.end() + 1] in ("도", "로"))):
            unknown = unknown or m.group(0).strip()
    return axes, unknown


# 높임말은 예사말로도 바꿔 본다('입원하신 분' = '입원한 분', '맞으신 분' = '맞은 분', '어르신' = '어른'. '돌아가신'은 그대로 둔다). '등교할 수 있는지'의 수는 사람 수가 아니므로 뺀다
_POLITE = re.compile(r"(?<!돌아(?=가))([가-힣])(으?)신")
_CAN = re.compile(r"([가-힣])\s*수[가는도]?\s*[있없]")


def _plain(t: str) -> str:
    end = lambda c: (ord(c) - 0xAC00) % 28   # 받침: 0 없음, 8 ㄹ
    t = _CAN.sub(lambda m: m[1] if end(m[1]) == 8 and m[1] != "들" else m[0], t)
    p = _POLITE.sub(lambda m: m[1] + "은" if m[2] else chr(ord(m[1]) + 4) if end(m[1]) == 0 else m[0], t)
    return t if p == t else f"{t}\n{p}"   # 원래 글도 본다('70대신 분'을 '70댄 분'으로만 보면 나이를 놓친다)


def parse_question(q: str, aliases: dict, kiwi, context: str | None = None) -> Parsed:
    """질병(별칭 포함, 하나만)·연도·시도·집계를 읽고, 저장소 범위로 읽을 수 없는 조건을 찾는다. context(복합 질문
    전체)가 있으면 q(통계 절)에 병 이름·연도·시도가 없을 때 context 의 것을 쓴다. 전각 숫자·호환 글자는 NFKC 로 바꾸고,
    1000자보다 긴 질문은 읽지 않는다(규칙 식들의 되짚기를 묶어 둔다)."""
    q = unicodedata.normalize("NFKC", q.replace("ㆍ", "·"))   # NFKC 는 ㆍ(U+318D)를 중성 아래아로 바꾼다: 먼저 · 로
    context = unicodedata.normalize("NFKC", context.replace("ㆍ", "·")) if context else context
    if len(q) > 1000 or len(context or "") > 1000:
        return Parsed(sql_tool.QuerySpec(), "질문이 너무 길다(1000자 넘음)")
    q, context = (_NO_MATTER.sub(r"\1 ", x) if x else x for x in (q, context))
    names, ambiguous = graph_tool.find_diseases(q, aliases)
    ctx_d = ctx_rest = ""   # 질문 전체에서 병·연도를 빌려 오면 그 병·연도에 붙은 조건도 질문 전체에서 본다
    if context and not names and not ambiguous:
        names, ambiguous = graph_tool.find_diseases(context, aliases)
        ctx_d = context
    disease = next(iter(names)) if len(names) == 1 and not ambiguous else None
    yrs, year_problem, gap = _years(q)
    if context and yrs is None and not year_problem and not _RECENT.search(q):
        yrs, year_problem, gap = _years(context)
        ctx_rest = _RECENT.sub(" ", _YEAR.sub(" ", context)) if (yrs or year_problem) else ""
    rest = _RECENT.sub(" ", _YEAR.sub(" ", q))
    axes, unknown_axis = _axes(q)
    unknown_axis = unknown_axis or (_axes(ctx_d)[1] if ctx_d else None)
    qn = re.sub(r"[·ㆍ/]", "", q)   # 시·도 = 시도
    by_region = "by_region" in axes or bool(_BY_REGION_W.search(qn))
    regions, place, bad = _regions(q, aliases, kiwi, names)
    rtext = q
    # 통계 절이 범위를 스스로 밝혔으면('전국', 시도별·각 시도) 문서 절의 시도를 물려받지 않는다
    if context and not (regions or place or bad or by_region) and "전국" not in q:
        regions, place, bad = _regions(context, aliases, kiwi, names)
        rtext = context
    if regions and (m := _DIRECTION.search(rtext)) and not place:   # 시도와 함께 든 방위('경기도의 북부 지역')
        place = m.group(0)
    if {"경기", "광주"} <= set(regions) and "광주시" in rtext:   # 경기도의 광주시일 수 있다
        place = place or "경기도 광주시"
    # 광주·전남: 둘 다 물으면 '전남광주' 칸까지 더한다(그 칸은 2026년 앞에는 0 이거나, 광주·전남과 함께 −1 이다).
    # 하나만 물으면서 기간이 2026년에 닿으면 그 칸의 몫을 나눌 수 없다
    split_merged = None
    if "전남광주" in regions or {"광주", "전남"} <= set(regions):
        regions = [r for r in regions if r != "전남광주"]
        regions += [r for r in ("광주", "전남") if r not in regions] + ["전남광주"]
    elif {"광주", "전남"} & set(regions) and (yrs is None or yrs[1] >= _MERGED_YEAR):
        split_merged = f"{_MERGED_YEAR}년부터 광주·전남 건수 일부는 전남광주 칸에 함께 있어 나눌 수 없다"
    by_year = "by_year" in axes or bool(_BY_YEAR_W.search(qn))
    if not (by_region or by_year) and _COMPARE_W.search(q):   # 비교·대비·증감: 둘 이상인 쪽으로 나눠 보인다
        by_region = len(set(regions) - {"전남광주"}) > 1
        by_year = not by_region and bool(yrs) and yrs[1] > yrs[0]
    agg = "by_region" if by_region else "by_year" if by_year else "sum"
    if gap and agg != "by_year":   # 떨어진 두 해의 합을 그 사이 해까지 더해 답하지 않는다
        year_problem = year_problem or gap
    unresolved = ("병 이름이 모호하다" if ambiguous else f"병 이름 둘 이상({', '.join(sorted(names))})" if len(names) > 1
                  else "병 이름을 찾지 못했다" if not names
                  else f"저장소에 없는 집계 단위({unknown_axis})" if unknown_axis
                  else "집계 축 둘(시도별·연도별)" if {"by_region", "by_year"} <= axes
                  else f"저장소에 없는 측정값({m.group(0)})" if (m := _MEASURE.search(_plain(q)) or _MEASURE.search(_plain(ctx_d)))
                  else f"저장소에 없는 대상 집단({m.group(0)})" if (m := _SUBSET.search(_plain(q)) or _SUBSET.search(_plain(ctx_d)))
                  else f"시도 아래 지역({place})" if place
                  else f"시도로 읽지 못한 지명({bad})" if bad
                  else f"시도 묶음({m.group(0)})" if (m := _REGION_GROUP.search(rtext))
                  else f"제외 조건({m.group(0)})" if (m := _EXCLUDE.search(rtext))
                  else year_problem if year_problem
                  else f"4자리 연도로 읽지 못한 시간 표현({m.group(0)})" if (m := _OTHER_TIME.search(rest) or _OTHER_TIME.search(ctx_rest))
                  else split_merged)
    spec = sql_tool.QuerySpec(disease=disease, year_from=yrs[0] if yrs else None, year_to=yrs[1] if yrs else None,
                              regions=regions, agg=agg)
    return Parsed(spec, unresolved)


_CLAUSE_JOIN = re.compile(r"(하고|하며|주고|이고|이며)\s*,?\s+|,\s+|(?<=[가-힣])(와|과)\s+")


def split_composite(q: str) -> tuple[str, str] | None:
    """COMPOSITE 질문을 (문서 절, 통계 절)로 나눈다. 연결 어미·쉼표·'와/과'에서 끊어, 한쪽에만 문서 키워드가 있고
    다른 쪽에 통계 키워드가 있을 때. 문서 절이 '설명'으로 끝나면 '설명해줘' 꼴로 둔다. 못 나누면 None(질문 전체를 쓴다).
    키워드는 규칙 라우터의 것(router._KW)이다."""
    doc_kw, sql_kw = router._KW["DOCUMENT"], router._KW["SQL"]
    has = lambda t, kw: any(k in t for k in kw)
    item = lambda w: bool(_sido_seq(w)[0] or re.match(r"(?:19|20)\d\d", w) or re.search(r"[가-힣]별", w))
    for m in _CLAUSE_JOIN.finditer(q):
        before, after = q[:m.start()].split()[-1:], q[m.end():].split()[:1]
        if before and after and item(before[0]) and item(after[0]):
            continue   # 목록 안은 자르지 않는다('서울과 부산', '2022년과 2023년', '시도별, 연령별')
        left, right = q[:m.start()].strip(), q[m.end():].strip()
        if has(left, doc_kw) and not has(left, sql_kw) and has(right, sql_kw):
            doc, stat = left, right
        elif has(left, sql_kw) and not has(left, doc_kw) and has(right, doc_kw) and not has(right, sql_kw):
            doc, stat = right, left
        else:
            continue
        return (doc + "해줘" if doc.endswith(("설명", "요약", "정리")) else doc), stat
    return None


def safe_terms(agents) -> tuple:
    """개인정보 패턴 앞에서 가릴 말(병 이름·조문 제목). 그래프가 없는 시험용 agents 면 빈 목록."""
    return getattr(getattr(agents, "graph", None), "safe_terms", ())


def _look(question: str, agents) -> Look:
    """질문에 적힌 조문 번호를 저장소의 조문 목록과 맞댄 것(docs.DocAgent.look). 문서 도구가 없는 시험용 agents 면 빈 것."""
    look = getattr(getattr(agents, "docs", None), "look", None)
    return look(question) if look else Look()


def route(question: str, agents, use_llm: bool) -> dict:
    """router.route 와 같다. 다만 이 법의 조문을 번호로 물은 질문 둘은 문서로 보낸다. ① 조문의 내용만 물은 것('제23조는 무엇을 규정하나'):
    라우터가 무엇이라 했든, 얼마나 믿든. 규칙 라우터는 조문 제목의 글자에 끌리기도 한다('제3조(다른 법률과의 관계)'의 '관계'). ② 규칙 라우터가 아는 낱말이
    없어 거절하려던 것('제82조에서 회사도 벌금을 내나요'): 답이 될지는 뒤의 근거 하한이 정한다. 다른 것도 함께 물었으면(Look.mixed) 그대로 둔다.
    바꾸었으면 라우터가 낸 경로와 신뢰도를 said 에 남긴다. why 는 이 저장소로 답할 수 없는 조문을 물었을 때 그 까닭이다(거절하면 화면에 보인다)."""
    r, look = router.route(question, use_llm=use_llm), _look(question, agents)
    if look.exact and (r["route"] != "DOCUMENT" or r["conf"] < 0.55) or (r["route"], r["via"]) == ("ABSTAIN", "rules") and look.lead and not look.mixed:
        r = r | {"route": "DOCUMENT", "conf": 0.55, "said": [r["route"], r["conf"]]}
    return r | {"why": look.why}


def _rows_text(spec: sql_tool.QuerySpec, rows: list[dict]) -> str:
    """SQL 근거 문장: 무엇을 셌는지와 행마다 '연도 또는 시도: 건수'(이 단계의 행은 no_figure 가 늘 0 이라 뺀다).
    기간이 부분 집계인 해에 닿으면 그렇다고 적는다."""
    y0, y1 = spec.year_from or sql_tool.YEAR_MIN, spec.year_to or sql_tool.YEAR_MAX
    where = "·".join(spec.regions) or ("시도별" if spec.agg == "by_region" else "전국")
    vals = ", ".join(f"{r.get('year') or r.get('region') or '합계'}: {r['cases']}" for r in rows[:20])
    note = f" ({sql_tool.PARTIAL_YEAR}년 수치는 {sql_tool.AS_OF}까지의 부분 집계)" if y1 >= sql_tool.PARTIAL_YEAR else ""
    return f"{spec.disease}, {y0}~{y1}년, {where} — {vals}{note}"


def _leg(st: RunState, tr: Tracer, agents: Agents, leg: str) -> str | None:
    """한 경로 실행. 근거를 st.evidence에 쌓고, 실패 시 abstain 사유를 반환(성공=None)."""
    # COMPOSITE 는 질문을 문서 절과 통계 절로 나눠 각 다리에 준다(나누지 못하면 두 다리 모두 질문 전체)
    parts = split_composite(st.question) if st.route_pred == "COMPOSITE" else None
    if leg == "SQL":
        # 읽지 못한 조건(모르는·모호한·둘 이상의 병, 시도 아래 지역, 읽지 못한 시도 낱말, 없는 집계 단위, 건수가 아닌
        # 측정값, 제외 조건, 떨어진 연도·열린 기간·4자리 연도가 아닌 시간, 나눌 수 없는 광주·전남)이 있으면 그 조건을
        # 버린 더 넓은 범위의 합계를 답하지 않는다.
        parsed = agents.parse(parts[1], context=st.question) if parts else agents.parse(st.question)
        if parsed.unresolved:
            # 읽지 못한 조건을 trace 에 남긴다. 도구를 부르지 않으므로 이 줄이 없으면 거절 이유가 어디에도 없고, 범위 밖
            # 장치(S)를 끈 조건에서는 _run 의 사유가 다른 장치의 것으로 바뀌어 원래 이유가 가려진다
            with tr.step("parse_question", {"q": parts[1] if parts else st.question}, kind="rules",
                         route_pred=st.route_pred) as rec:
                rec["ok"], rec["error"] = False, f"OUT_OF_SCHEMA: {parsed.unresolved}"
            st.abstain_detail = parsed.unresolved
            return "OUT_OF_SCHEMA"
        try:
            spec = parsed.spec
            with tr.step("query_structured_data", spec.model_dump(exclude_none=True),
                         kind="tool", route_pred=st.route_pred) as rec:
                out = sql_tool.answer(st.question, spec, safe_terms=safe_terms(agents))
                rec["output"] = {"row_count": out["row_count"]}
                rec["tokens_in"], rec["tokens_out"] = 0, 0
            rows = out["rows"]
            # 수치 없음 표식(-1)이 든 칸이 하나라도 있으면 답하지 않는다: 그 칸을 빼고 더한 값은 물은 범위의 합이 아니다.
            # 실제 0건은 '발생 없음'이라는 답이다(값이 없는 것만 근거 부족이다)
            if not rows or any(r.get("no_figure") for r in rows) or all(r.get("cases") is None for r in rows):
                st.abstain_detail = "물은 범위에 원자료가 수치를 싣지 않은 칸이 있다" if any(r.get("no_figure") for r in rows) else "물은 범위의 통계가 없다"
                return "INSUFFICIENT_EVIDENCE"
            st.evidence.append({"source_type": "sql", "source_id": out["source_id"],
                                "text": _rows_text(spec, rows), "sql": out["sql"]})
            st.cited.append(out["source_id"])
            return None
        except sql_tool.SqlError as e:
            if e.reason == "OUT_OF_SCHEMA":   # 다른 사유의 글에는 파일 경로가 들 수 있다
                st.abstain_detail = str(e).partition(": ")[2] or None
            return EXC_REASON.get(e.reason, "INSUFFICIENT_EVIDENCE")

    if leg == "DOCUMENT":
        # 문서 절은 그대로 찾는다. 통계 절의 병 이름을 앞에 붙이면 특정 조문을 묻는 절('제70조의3의 내용을 설명해줘')의
        # 검색이 그 병 이름에 끌려 점수 하한을 못 넘는다(heldout_v1 복합 문항 10개가 그렇게 거절됐다)
        query = parts[0] if parts else st.question
        with tr.step("retrieve_documents", {"query": query, "k": 5},
                     kind="tool", route_pred=st.route_pred) as rec:
            hits = agents.docs.search(query, k=5, min_score=_RERANK_MIN)
            # 고른 청크마다 재순위 점수와, 번호로 찾았는지(exact) 점수로 찾았는지(search)
            rec["output"] = {"hits": len(hits), "chunks": [[h["source_id"], h.get("score"), h.get("via")] for h in hits]}
            if why := _look(query, agents).why:
                rec["output"]["why"] = why      # 이 저장소로 답할 수 없는 조문을 물어서 찾지 않았다
        if not hits:
            return "INSUFFICIENT_EVIDENCE"
        # 번호로 댄 조문의 조각은 다 쓰고(내용을 번호로만 물었으면 그 조문 전부), 점수로 찾은 것은 위의 셋을 쓴다. 번호로 댄 조문이 답이 든 조각을 밀어내지 않는다
        top = sorted(hits, key=lambda h: (-(h.get("score") or 0.0), h.get("via") == "exact"))[:3]
        used = [h for h in hits if h.get("via") == "exact" or h in top]
        for h in used:
            st.evidence.append({"source_type": "document", "source_id": h["source_id"],
                                "text": h["text"], "article_no": h["article_no"]})
        st.cited += [h["source_id"] for h in used]
        return None

    if leg == "GRAPH":
        with tr.step("query_knowledge_graph", {"query": st.question}, kind="tool",
                     route_pred=st.route_pred) as rec:
            res = agents.graph.query(st.question)
            rec["output"] = {"template": res["template"], "paths": len(res["paths"])}
        if not res["paths"]:
            return "GRAPH_PATH_NOT_FOUND"
        st.evidence.append({"source_type": "graph", "source_id": ",".join(res["source_ids"]),
                            "text": str(res["paths"])})
        st.cited += res["source_ids"]
        return None
    return "INSUFFICIENT_EVIDENCE"


# 답을 쓰는 LLM 과 읽는 이에게 통계의 수가 무엇인지 밝힌다. 표 이름만 주면 '돌아가신 분은 몇 분'에 환자 수를 사망자 수라고 답한다
_COUNTS = "신고된 환자 수(사망·완치·입원·격리·검사·접종한 사람 수나 옮은 곳·나이·성별로 나눈 수는 없다)"
# 그래도 답이 환자 아닌 사람을 세면('파상풍 주사를 맞은 사람은 30명', '돌아가신 분은 없었다') 환자 수에 딴 이름을 붙인 것이다
_PEOPLE = re.compile(r"(?:사람|(?<!대부)분|(?!숫자)[가-힣]자)들?\s*(?:은|는|이|가|의|수)[^.\n]*(?:\d\s*(?:명|분)|없|지\s*않)")
_PATIENTS = re.compile(r"환자|발생|발병|확진|건수|\d\s*건|신고자|(?<!재)감염자|"
                       r"(?:걸린|걸렸던|앓은|앓았던|겪은|(?:신고|보고|진단|집계|(?<!재)감염)(?:된|(?:을\s*)?받은))\s*(?:사람|분)")


def label(e: dict) -> str:
    """근거의 이름. 통계는 표 이름이 아니라 그 수가 무엇인지 말한다."""
    return _COUNTS if e["source_type"] == "sql" else e.get("article_no") or e["source_id"]


def _generate(st: RunState, tr: Tracer, note: str = "") -> tuple[str, float]:
    """근거로 답변 생성 + 자기 신뢰도. LLM 에 닿지 못하거나 형식이 틀린 응답(answer 가 빈 문자열이거나 문자열이 아님,
    supported 가 true/false(불리언 또는 그 문자열)가 아님, confidence 가 0~1 의 수(불리언·문자열 제외)가 아님 —
    빠진 것도 틀린 것이다)을 받으면 근거를 나열하고, 그 답을 trace(kind='fallback' 줄)와 st.degraded 에 표시한다.
    supported=false 이거나 통계만 보고 쓴 답이 환자 아닌 사람을 세면 confidence 는 0.1 이다. 0.1 이하면 거절할 답이고, 그 글은
    까닭으로도 보이지 않는다('돌아가신 분은 없었다'고 적기도 한다): st.abstain_detail 에 정해진 글을 적는다. 근거는 자르지 않고 다 넣는다(조문 청크는 길어야 1,200자 남짓, SQL 은 20행):
    앞 300자만 넣었을 때는 제11조의 신고 기한(598자째)이 빠져 '근거에 없다'고 답했다. note 는 근거와 함께 알려 줄 사실이다('볼거리는 유행성이하선염')."""
    ev = "\n".join(f"[{e['source_type']}] {label(e)}: {e['text']}" for e in st.evidence)
    asked = re.sub(r"(조(?:\s*의\s*\d+)?)\s*의\s*(?=제?\s*\d+\s*[항호](?!목))", r"\1 ", st.question)   # '제49조의 1항'이라고 적으면 근거에 없는 조문으로 읽는다(6번 가운데 6번, '의'를 빼면 0번)

    def fallback(why: str) -> tuple[str, float]:
        with tr.step("generate_answer", {"evidence_n": len(st.evidence)}, kind="fallback") as rec:
            rec["output"] = {"degraded": True, "why": why}
        st.degraded = True
        return f"근거:\n{ev}", 0.5

    if not llm.ping():
        return fallback("LLM 서버에 닿지 않는다")
    msgs = [
        {"role": "system", "content":
         "너는 한국 감염병 공공데이터 도우미다. 주어진 근거만으로 한국어로 간결히 답하라. "
         "근거에 없는 내용은 지어내지 말고, 부족하면 그렇다고 말하라. "
         "이 답변은 의료·법률 자문이 아니다. "
         "통계 근거의 수는 신고된 환자 수뿐이다. asked 에 질문이 알려 달라는 것을 먼저 적고, 그것이 근거에 없으면 비슷한 수를 대신 답하지 말고 없다고 말하며 supported 를 false 로 하라. answer 는 온전한 문장으로 쓰라. "
         'JSON만 출력: {"asked":"...","answer":"...","supported":true/false,"confidence":0~1}'},
        {"role": "user", "content": f"질문: {asked}\n\n근거:\n{ev}" + (f"\n\n참고: {note}" if note else "")},
    ]
    try:
        with tr.step("generate_answer", {"evidence_n": len(st.evidence)}, kind="llm") as rec:
            # 조문을 통째로 넣은 뒤로 800 이면 추론만 하다 끊기는 일이 있었다(116번 가운데 8번). 여러 조각으로 나뉜 조문을 다 준 답은
            # 그 글을 옮겨 적느라 2000 으로도 끊긴다(45번 가운데 8번, 4000 이면 90번 가운데 9번이고 조문을 둘 이상 물었거나 가장 긴 제2조다)
            res = llm.chat_json(msgs, max_tokens=4000 if sum(e["source_type"] == "document" for e in st.evidence) > 3 else 2000)
            rec["tokens_in"], rec["tokens_out"] = res["tokens_in"], res["tokens_out"]
            rec["model"] = res.get("model")
            j = res["json"]
            answer, sup, c = j.get("answer"), j.get("supported"), j.get("confidence")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"answer 가 비었거나 문자열이 아니다: {repr(answer)[:60]}")   # repr: 깨진 글자도 trace 에 쓸 수 있게
            answer.encode("utf-8")   # 홀로 선 서로게이트('\ud800')는 응답·trace 에 실을 수 없다(UnicodeEncodeError → 근거 나열)
            if isinstance(sup, str) and sup.strip().lower() in ("true", "false"):   # 문자열 'false' 를 참으로 읽지 않는다
                sup = sup.strip().lower() == "true"
            if not isinstance(sup, bool):
                raise ValueError(f"supported 가 true/false 가 아니다: {repr(sup)[:60]}")
            if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0.0 <= float(c) <= 1.0:   # NaN 도 걸린다
                raise ValueError(f"confidence 가 0~1 의 수가 아니다: {repr(c)[:60]}")
            if all(e["source_type"] == "sql" for e in st.evidence) and _PEOPLE.search(answer) and not _PATIENTS.search(_plain(answer)):
                sup = False
            conf = float(c) if sup else 0.1
            if conf <= 0.1:
                st.abstain_detail = "찾은 근거에 물은 것이 없다"
    except (llm.LLMError, ValueError, TypeError, ArithmeticError) as e:   # 아주 큰 정수 confidence 는 OverflowError
        return fallback(f"{type(e).__name__}: {e}")
    return answer, conf


def run_query(question: str, qid: str, tr: Tracer, agents: Agents,
              system: str = "proposed", threshold: float = 0.5,
              abstention: bool = True, use_llm: bool = True,
              generate: bool = True,
              abstain_on: frozenset[str] | None = None) -> RunState:
    """tr.query(qid) 컨텍스트 안에서 호출한다(step 번호가 질의마다 1부터).

    generate=False면 답변 텍스트 생성(느린 LLM 콜)을 건너뛴다. 평가에서
    route·verdict·거절 지표만 필요할 때 120회 × 20초를 피한다. 이때 confidence는
    근거 수 기반 휴리스틱으로, AURC의 연속 점수 역할을 한다.

    abstain_on: 활성화할 거절 사유 집합. None이면 `abstention` 불리언을 따른다
    (True=전부, False=없음). leave-one-trigger-out ablation은 여기에
    `ALL_TRIGGERS - {제거할 사유}` 를 넘긴다.
    """
    on = (ALL_TRIGGERS if abstention else frozenset()) if abstain_on is None else abstain_on
    # CPU 검색·리랭킹이 느려 기본 30초 deadline이 평가 중 발동했다. 예산 트리거가
    # 거절 효과 측정에 섞이지 않도록 run_query 는 모든 호출(평가·API)에 180초를 준다. 시간은
    # 경로를 시작하기 전에만 확인한다. step·토큰 한도는 st.steps 가 채워지지 않아 발동하지 않는다
    # — 계획이 최대 2경로라 루프가 없다.
    st = RunState(run_id=tr.run_fields.get("run_id", "?"),
                  qid=qid, question=question, system=system,
                  budget=Budget(deadline_ms=180_000))
    t0 = time.perf_counter()

    def finish(**kw) -> RunState:
        for k, v in kw.items():
            setattr(st, k, v)
        return st

    # 0) PII 게이트 — 라우팅보다 앞에 둔다. 개인 식별 질의가 라우터에서 우연히
    #    ABSTAIN 처리되면 사유가 PRIVACY_RESTRICTED 대신 다른 코드로 찍혀 측정이 왜곡된다.
    #    abstention=False 는 실험 통제 조건이며 정책 거절까지 끈다(배포 설정이 아니다).
    try:
        sql_tool.guard_pii(question, safe_terms(agents))
    except sql_tool.SqlError as e:
        if e.reason in on:
            return finish(verdict="ABSTAIN", abstain_reason=e.reason, answer_confidence=0.02)

    # 1) 라우팅
    with tr.step("route", {"q": question}, kind="llm") as rec:
        r = route(question, agents, use_llm)
        # kind 는 무엇이 실제로 돌았는지여야 한다. 라우터는 LLM 이 없거나 실패하면 규칙으로
        # 폴백하는데, kind 를 진입 시점에 'llm' 으로 굳혀두면 같은 줄 안에서 via='rules',
        # tokens 0/0 과 모순되는 로그가 남는다 — 실제로 남았다.
        rec["kind"] = "llm" if r["via"] == "llm" else r["via"]
        rec["output"] = {k: r[k] for k in ("route", "conf", "via", "said") if k in r}
        rec["tokens_in"], rec["tokens_out"] = r["tokens_in"], r["tokens_out"]
        if r["via"] == "llm":   # 실제로 돈 모델(응답이 밝힌 이름). 규칙 라우터 줄에는 넣지 않는다
            rec["model"] = r.get("model")
    st.route_pred, st.route_conf, st.abstain_detail = r["route"], r["conf"], r["why"]

    if st.route_pred == "ABSTAIN":
        # 라우터가 어느 경로도 못 고른 것은 '검색해봤으나 근거가 없음'이 아니다.
        # 두 상황을 같은 코드로 찍으면 오류 분석에서 검색 리콜 문제로 오독된다.
        if "LOW_ROUTER_CONFIDENCE" in on:
            return finish(verdict="ABSTAIN", abstain_reason="LOW_ROUTER_CONFIDENCE",
                          answer_confidence=r["conf"])
        st.route_pred = "DOCUMENT"   # 트리거 꺼짐: 문서 경로로 보낸다(뒤의 관문은 그대로 적용된다)
    if "LOW_ROUTER_CONFIDENCE" in on and st.route_conf < threshold:
        return finish(verdict="ABSTAIN", abstain_reason="LOW_ROUTER_CONFIDENCE",
                      answer_confidence=st.route_conf)

    # 2) 계획
    st.plan = COMPOSITE_PLAN.get(st.route_pred, [st.route_pred])

    # 3) 실행 (예산 관리 + 실패 매핑)
    for leg in st.plan:
        tool = {"SQL": "query_structured_data", "DOCUMENT": "retrieve_documents",
                "GRAPH": "query_knowledge_graph"}[leg]
        elapsed = int((time.perf_counter() - t0) * 1000)
        if st.budget.exhausted(st.steps, elapsed, next_tool=tool):
            if "BUDGET_EXCEEDED" in on:
                return finish(verdict="ABSTAIN", abstain_reason="BUDGET_EXCEEDED",
                              answer_confidence=0.1)
            break   # 트리거 꺼짐: 남은 경로를 건너뛰고, 모은 근거를 들고 근거 게이트로 간다
        reason = _leg(st, tr, agents, leg)
        if reason and reason in on:
            return finish(verdict="ABSTAIN", abstain_reason=reason, answer_confidence=0.1)

    # 4) 근거 게이트 + 답변. 계획한 경로마다 근거가 있어야 한다: 꺼진 장치의 사유로 한 경로가 빠졌을 때 나머지만으로 답하지 않는다
    if not {leg.lower() for leg in st.plan} <= {e["source_type"] for e in st.evidence} and "INSUFFICIENT_EVIDENCE" in on:
        return finish(verdict="ABSTAIN", abstain_reason="INSUFFICIENT_EVIDENCE",
                      answer_confidence=0.1)
    if not generate:
        # 답변 텍스트 없이 verdict·confidence만. confidence = 근거 수 기반(AURC용 연속점수).
        conf = min(0.9, 0.5 + 0.1 * len(st.evidence))
        return finish(verdict="ANSWER", answer_confidence=conf)
    answer, conf = _generate(st, tr)
    if conf <= 0.1 and "INSUFFICIENT_EVIDENCE" in on:   # 근거로는 답할 수 없다(_generate)
        return finish(verdict="ABSTAIN", abstain_reason="INSUFFICIENT_EVIDENCE", answer_confidence=0.1)
    return finish(verdict="ANSWER", answer=answer, answer_confidence=conf)


ENGINES = ("graph", "loop")


def get_engine(name: str):
    """평가 러너·데모 서버가 쓸 실행판. 'graph' = LangGraph StateGraph 판(rca.workflow.run_query_graph, 평가 러너의 기본),
    'loop' = 이 파일의 run_query(반복문 판, 기준). 둘은 같은 서명이고 같은 결과·trace 를 낸다(rca.workflow 의 자체 검사,
    docs/IMPLEMENTATION.md §4). 'graph' 는 langgraph 가 설치돼 있어야 한다.
    'multi' 와 'single' 은 LLM 이 도구를 부르는 판이다(rca.multi). 다른 결과를 내고 LLM 서버가 있어야 하므로 ENGINES 에 없다:
    LLM 없이 도는 평가 러너는 고를 수 없고, 데모 서버(RCA_ENGINE)와 eval/run_multi.py 가 쓴다. 'auto'(데모 서버의 기본)는 graph 가
    먼저 답하고, graph 가 거절한 질문만 multi 에 넘긴다."""
    if name == "loop":
        return run_query
    if name in ("auto", "multi", "single"):
        from . import multi
        return getattr(multi, f"run_{name}")
    if name != "graph":
        raise ValueError(f"모르는 실행판: {name} (auto·graph·loop·multi·single)")
    from .workflow import run_query_graph
    return run_query_graph


if __name__ == "__main__":   # PYTHONPATH=src python -m rca.orchestrator — 저장소·모델 없이(Kiwi 만) 돈다
    names = {   # 한 줄에 병 이름 하나(평가 세트의 누출 감사가 한 줄의 병 이름 쌍을 '본 쌍'으로 센다)
        "수두",
        "홍역",
        "성홍열",
        "쯔쯔가무시증",
        "@엠폭스",
        "중동호흡기증후군(MERS)",
        "중증급성호흡기증후군(SARS)",
        "풍진(선천성)",
        "풍진(후천성)",
        "중증열성혈소판감소증후군(SFTS)",
        "카바페넴내성장내세균목(CRE) 감염증",
    }
    aliases, kw = graph_tool.disease_aliases(names), _kiwi()
    Y = sql_tool.YEAR_MAX
    C = [  # (질문, 읽지 못한 조건이 있어야 하나, (병, 시작 연도, 끝 연도, 시도, 집계) 또는 None)
        ("2023년 수두 발생 건수", False, ("수두", 2023, 2023, [], "sum")),
        ("2023년 서울의 수두 발생 건수", False, ("수두", 2023, 2023, ["서울"], "sum")),
        ("2023년 부산에서 발생한 수두 건수", False, ("수두", 2023, 2023, ["부산"], "sum")),
        ("2023년 경기도의 수두 발생 건수", False, ("수두", 2023, 2023, ["경기"], "sum")),
        ("2023년 강원특별자치도 수두 발생 건수", False, ("수두", 2023, 2023, ["강원"], "sum")),
        ("2023년 경상북도 수두 발생 건수", False, ("수두", 2023, 2023, ["경북"], "sum")),
        ("2023년 서울과 부산의 수두 발생 건수", False, ("수두", 2023, 2023, ["서울", "부산"], "sum")),
        ("2023년 시ㆍ도별 수두 발생 건수", False, ("수두", 2023, 2023, [], "by_region")),
        ("2023년 수두 발생 건수를 시도 단위로 보여줘", False, ("수두", 2023, 2023, [], "by_region")),
        ("2021년부터 2023년까지 수두 발생 추이", False, ("수두", 2021, 2023, [], "by_year")),
        ("최근 3년 성홍열 발생 추이", False, ("성홍열", Y - 2, Y, [], "by_year")),
        ("최근 5년 성홍열 발생 추이", False, ("성홍열", Y - 4, Y, [], "by_year")),
        ("2024년 전국 엠폭스 발생 건수", False, ("@엠폭스", 2024, 2024, [], "sum")),
        ("2016년 메르스 발생 건수", False, ("중동호흡기증후군(MERS)", 2016, 2016, [], "sum")),
        ("1999년부터 2023년까지 수두 발생 건수", False, ("수두", 1999, 2023, [], "sum")),   # 1999 는 검증이 거절한다
        ("2023년 COVID-19 발생 건수", True, None), ("2023년 제2급감염병 발생 건수", True, None),
        ("2023년 수두와 홍역 발생 건수", True, None), ("2016년 풍진 발생 건수", True, None),
        ("2016년 풍진과 수두 발생 건수", True, None),   # 모호한 이름 + 아는 이름: 아는 병 하나로 답하면 안 된다
        ("2021년 김포시 쯔쯔가무시증 발생 건수", True, None), ("2023년 부산 기장군 수두 발생 건수", True, None),
        ("2023년 서울 은평 수두 발생 건수", True, None), ("2023년 서귀포시 수두 발생 건수", True, None),
        ("2023년 경기 광명시 수두 발생 건수", True, None), ("2023년 해운대구 수두 발생 건수", True, None),
        ("2023년 수두 발생 건수를 연령별로 보여줘", True, None),
        ("2023년 수두 월별 발생 건수", True, None), ("작년 수두 발생 건수", True, None),
        ("2023년 초에 수두 발생 건수", True, None), ("2023년 말까지 수두 발생 건수", True, None), ("2023년 수두에 걸린 개는 몇 마리 발생했나", True, None),
        ("'23년 수두 발생 건수", True, None), ("2023년 상반기 수두 발생 건수", True, None),
        # 시도: 이어 붙은 조사, 구분 기호, 붙여 쓴 시도, 조사 없는 목록 — 읽지 못한 시도 낱말은 버리지 않고 거절한다
        ("2022년 부산에서도 수두 발생 건수", False, ("수두", 2022, 2022, ["부산"], "sum")),
        ("2022년 대구엔 홍역이 몇 건 발생했나", False, ("홍역", 2022, 2022, ["대구"], "sum")),
        ("2022년 대구경북 수두 발생 건수", False, ("수두", 2022, 2022, ["대구", "경북"], "sum")),
        ("2022년 부산·울산 수두 발생 건수", False, ("수두", 2022, 2022, ["부산", "울산"], "sum")),
        ("2022년 인천/경기 홍역 발생 건수", False, ("홍역", 2022, 2022, ["인천", "경기"], "sum")),
        ("2022년 서울 부산 수두 발생 건수", False, ("수두", 2022, 2022, ["서울", "부산"], "sum")),
        ("2022년 서울, 부산의 홍역 발생 건수", False, ("홍역", 2022, 2022, ["서울", "부산"], "sum")),
        ("2022년 부산이랑 대구 수두 발생 건수", False, ("수두", 2022, 2022, ["부산", "대구"], "sum")),
        ("2022년 서울시민 수두 발생 건수", False, ("수두", 2022, 2022, ["서울"], "sum")),
        ("2022년 부산서 홍역 발생 건수", False, ("홍역", 2022, 2022, ["부산"], "sum")),   # 말투의 '서'(=에서)
        ("2022년 경기, 광주 수두 발생 건수", False, ("수두", 2022, 2022, ["경기", "광주"], "sum")),
        ("2022년 경기 광주 수두 발생 건수", True, None), ("2022년 서울대병원 수두 발생 건수", True, None),
        ("2022년 경기 북부 수두 발생 건수", True, None), ("2022년 강원영서 홍역 발생 건수", True, None),
        ("2022년 서울 제외 수두 발생 건수", True, None), ("2022년 수도권 수두 발생 건수", True, None),
        # 광주·전남은 함께 물으면 전남광주 칸까지 더하고, 하나만 물으며 기간이 2026년에 닿으면 거절한다
        ("2022년 전남광주 수두 발생 건수", False, ("수두", 2022, 2022, ["광주", "전남", "전남광주"], "sum")),
        ("2022년 광주와 전남의 홍역 발생 건수", False, ("홍역", 2022, 2022, ["광주", "전남", "전남광주"], "sum")),
        ("2025년 광주 수두 발생 건수", False, ("수두", 2025, 2025, ["광주"], "sum")),
        ("2026년 전남 수두 발생 건수", True, None), ("광주 수두 발생 건수", True, None),
        # 병 이름은 원문에서 낱말 경계를 지켜 찾는다
        ("2022년 원숭이두창 발생 건수", False, ("@엠폭스", 2022, 2022, [], "sum")),
        ("2022년 sfts 발생 건수", False, ("중증열성혈소판감소증후군(SFTS)", 2022, 2022, [], "sum")),
        ("2022년 선천성 풍진 발생 건수", False, ("풍진(선천성)", 2022, 2022, [], "sum")),
        ("2022년 쯔쯔가무시 발생 건수", False, ("쯔쯔가무시증", 2022, 2022, [], "sum")),
        ("2022년수두 발생 건수", False, ("수두", 2022, 2022, [], "sum")),
        ("2022년 발생 건수 두 배 늘어난 병", True, None), ("2022년 홍콩사스 발생 건수", True, None),
        ("2022년 수두와홍역 발생 건수", True, None),
        ("2022년 홍역 환자 수 두 배로 늘었나", False, ("홍역", 2022, 2022, [], "sum")),   # 짧은 이름은 띄어 쓴 글자를 잇지 않는다
        ("2022년 수두증 발생 건수", True, None),   # 수두증(다른 병)의 '수두'는 수두가 아니다
        ("2022년서울 홍역 발생 건수", False, ("홍역", 2022, 2022, ["서울"], "sum")),   # 연도에 붙은 시도
        ("2022 세종 수두 발생 건수", False, ("수두", 2022, 2022, ["세종"], "sum")),   # '2022 세'는 나이가 아니다
        ("2022년 수두 20대 발생 건수", True, None), ("2022년 수두 발생 건수 충청도", True, None),
        # 2차 점검: '년' 없는 연도 뒤의 '건수', '전 지역', 붙은 축 이름, 오른쪽 경계, 시·도 표기, 묶음·제외·방위·시간·측정값
        ("수두 2022 건수", False, ("수두", 2022, 2022, [], "sum")),
        ("2022년 전 지역 홍역 발생 건수", False, ("홍역", 2022, 2022, [], "sum")), ("2020년 전에 수두 발생 건수", True, None),
        ("2022년 각시도별 수두 발생 건수", False, ("수두", 2022, 2022, [], "by_region")),
        ("2022년 사스코로나바이러스2 감염 발생 건수", True, None), ("2022년 감염병 발생 건수가 수두룩한 시도", True, None),
        ("2022년 SARS-CoV-2 감염 발생 건수", True, None),
        ("2022년 각 시·도의 수두 발생 건수", False, ("수두", 2022, 2022, [], "by_region")),
        ("2022년 수두 발생 건수는 2021년의 몇 배", False, ("수두", 2021, 2022, [], "by_year")),
        ("2022년 전라도 수두 발생 건수", True, None), ("2022년 서울이 아닌 지역의 수두 발생 건수", True, None),
        ("2022년 충청 지역 수두 발생 건수", True, None), ("2022년 6대 광역시 수두 발생 건수", True, None),
        ("2022년 경기도의 북부 지역 수두 발생 건수", True, None), ("2022년 경기도의 광주시 수두 발생 건수", True, None),
        ("2022년 북부 경기 지역 수두 발생 건수", True, None),
        ("2022년 서울의 강남 지역 수두 발생 건수", True, None), ("2022년 하절기 수두 발생 건수", True, None),
        ("2020년대 수두 발생 추이", True, None), ("2022년 제10주 수두 발생 건수", True, None),
        ("2022년 수두 예방접종 건수", True, None), ("2022년 아동 수두 발생 건수", True, None),
        ("2022년 경기 침체기 수두 발생 건수", False, ("수두", 2022, 2022, [], "sum")),
        ("2022년 수두 발생 건수 increase", False, ("수두", 2022, 2022, [], "sum")),
        ("２０２２년 서울 수두 발생 건수", False, ("수두", 2022, 2022, ["서울"], "sum")),
        ("2022년 광역시도별 수두 발생 건수", False, ("수두", 2022, 2022, [], "by_region")),
        # 집계: 축은 정확히 맞는 말만, 축 둘은 거절, 매년·각 시도·비교 같은 말도 읽는다
        ("2022년 수두 발생 건수를 별도로 알려줘", False, ("수두", 2022, 2022, [], "sum")),
        ("2022년 전국 단위 수두 발생 건수", False, ("수두", 2022, 2022, [], "sum")),
        ("2022년 시/도별 수두 발생 건수", False, ("수두", 2022, 2022, [], "by_region")),
        ("2022년 학년별 수두 발생 건수", True, None), ("2020년부터 2022년까지 시도별 연도별 수두 발생 건수", True, None),
        ("2019년부터 2022년까지 매년 수두 발생 건수", False, ("수두", 2019, 2022, [], "by_year")),
        ("2022년 각 시도의 수두 발생 건수", False, ("수두", 2022, 2022, [], "by_region")),
        ("2022년 수두가 가장 많이 발생한 시도", False, ("수두", 2022, 2022, [], "by_region")),
        ("2021년 대비 2022년 수두 발생 증감", False, ("수두", 2021, 2022, [], "by_year")),
        ("2022년 서울과 부산의 수두 발생 비교", False, ("수두", 2022, 2022, ["서울", "부산"], "by_region")),
        # 연도: 떨어진 연도·열린 기간은 거절, 'YYYY년 기준 최근 N년', 계절·주차는 시간 표현
        ("2019년과 2022년 수두 발생 건수", True, None),
        ("2021년, 2022년 수두 발생 건수", False, ("수두", 2021, 2022, [], "sum")),
        ("2019년과 2022년 사이 수두 발생 건수", False, ("수두", 2019, 2022, [], "sum")),
        ("2020년 이후 수두 발생 건수", True, None), ("2022년까지 수두 누적 발생 건수", True, None),
        ("2020년 기준 최근 3년 수두 발생 추이", False, ("수두", 2018, 2020, [], "by_year")),
        ("최근 3개년 수두 발생 추이", False, ("수두", Y - 2, Y, [], "by_year")),
        ("2023년 최근 3년 수두 발생 추이", True, None),   # '기준' 없이 연도와 '최근 N년'이 함께: 어느 쪽인지 모른다
        ("2022년 여름철 수두 발생 건수", True, None), ("2022년 3주차 수두 발생 건수", True, None),
        ("2022년 전국 수두 발생 건수", False, ("수두", 2022, 2022, [], "sum")),
        # 조건처럼 보일 뿐인 말. 정말 조건이면 거절한다
        ("동생이 수두래요. 2022년 수두 환자는 몇 명인가요", False, ("수두", 2022, 2022, [], "sum")),
        ("병이 성홍열이래요. 2022년 성홍열 환자는 몇 명인가요", False, ("성홍열", 2022, 2022, [], "sum")),
        ("조별 과제예요. 2022년 수두 환자는 몇 명인가요", False, ("수두", 2022, 2022, [], "sum")), ("2022년 국내 감염병 가운데 수두 환자 수", False, ("수두", 2022, 2022, [], "sum")),
        ("지역별로 나누지 말고 2022년 전국 수두 환자 수", False, ("수두", 2022, 2022, [], "sum")), ("2022년 이래 수두 발생 건수", True, None), ("2022년 서울 말고 수두 발생 건수", True, None),
        ("서울만 따지지 말고 2022년 전국 수두 환자 수", True, None), ("서울 지역은 따지지 말고 2022년 수두 환자 수", True, None), ("2021년은 따지지 말고 2022년 수두 환자 수", True, None),
        ("저는 부산인데요, 2022년 서울 수두 환자는 몇 명인가요", True, None),   # 사는 곳인지 묻는 곳인지 모른다
        # 저장소에 없는 측정값(비율·사망·평균)은 건수로 답하지 않는다
        ("2022년 수두 발생률", True, None), ("2015년 메르스 사망자 수", True, None),
        ("2022년 인구 10만 명당 수두 발생 건수", True, None), ("2022년 인구 1인당 수두 발생 건수", True, None),
        ("2022년 인구 1000명당 수두 발생 건수", True, None), ("인구수 대비 수두 발생 건수", True, None),
        # 일부 집단의 건수는 저장소에 없다. '2000명'은 연도가 아니다. 떨어진 연도는 연도별로 보일 때만 그 사이를 다 보인다
        ("2022년 남성 수두 발생 건수", True, None), ("2022년 해외 유입 홍역 발생 건수", True, None),
        ("2022년 70세 이상 수두 발생 건수", True, None),
        ("2022년 국내 수두 발생 건수", False, ("수두", 2022, 2022, [], "sum")),
        ("2022년 수두 발생 건수가 2000명 넘는 시도", False, ("수두", 2022, 2022, [], "by_region")),
        ("2019년과 2022년 수두 발생 건수 비교", False, ("수두", 2019, 2022, [], "by_year")),
        ("최근 0년 수두 발생 건수", True, None),
    ]
    for q, want_u, want in C:
        p = parse_question(q, aliases, kw)
        got = (p.spec.disease, p.spec.year_from, p.spec.year_to, p.spec.regions, p.spec.agg)
        assert bool(p.unresolved) == want_u and (want is None or got == want), (q, got, p.unresolved)
    assert _sido_seq("서울" * 30) == (None, False) and _sido_seq("전남광주" * 6 + "X") == (None, False)

    tried = []

    def each(want_u: bool, form: str, words: str) -> None:   # 낱말을 하나씩 넣어 본다
        for w in words.split("|"):
            tried.append(form.format(w))
            assert bool(parse_question(tried[-1], aliases, kw).unresolved) == want_u, tried[-1]
    # 사망·입원·유입 경로·나이로 나눈 수는 저장소에 없다. 어떤 말로 물어도 거절한다
    each(True, "2022년 홍역 {}", "치명률|유병률|발병률|감염률|이환율|비율|비중|점유율|증가율|감소율|평균|중앙값|백분율|퍼센트|%|중증 환자 수|인구 비례 건수|입원율|회복률|입원 횟수|검사 인원|격리자 수요|격리자 수래요|접종 건수 알려 주세요. 환자가 많아서요|입원 현황 알려 주세요. 환자가 걱정돼서요|입원 수|입원 수는 얼마인가요|접종 수가 얼마인가요|입원은 몇 건|격리는 몇 명|격리자는 몇 분|격리 몇 분")
    each(True, "2022년 홍역 {}", "입원 통계|입원 건수|접종 현황|검사 추이|격리 규모|집단 발생 현황|입원은?|접종은요?|입원 환자 추이|돌아가신 분 현황|걸린 아이 건수|아이들 현황|어르신 추이|아이 환자 현황|접촉자 수|접촉한 사람 수|의심 신고는 몇 건|의심 사례 수|중환자 수")
    each(True, "2022년 홍역으로 {}의 수를 알려 줘", "돌아가신 분|돌아가셨던 분|숨진 사람|숨졌던 사람|죽은 사람|죽었던 사람|희생된 분|희생자|목숨을 잃은 분|숨을 거둔 분|세상을 떠난 환자|세상을 뜬 분|나은 사람|"
         "입원한 이들|입원했던 사람|입원하신 분|입원하셨던 분|입원 환자|격리된 사람|격리됐던 분|격리되셨던 분|격리 중인 환자|격리자|완치된 경우|회복한 아이|퇴원한 아기|재감염된 사람|입원한 어른|의심 환자|집단 발생 환자|"
         "백신 맞은 애|주사를 맞았던 어르신|입원하신분|백신 맞고 온 사람|백신 맞으신 분|검사를 받아 본 사람|예방 접종을 한 사람")
    each(True, "2022년 홍역으로 입원한 사람{}", " 수|들 숫자| 수만 알려 줘| 수요| 수랑 환자 수| 수하고 환자 수| 수예요| 수인가요| 수일까요| 수입니다| 수의 합|의 인원|은 몇 명인가요|은 몇 분인가요|은 몇 사람인가요|은 몇인가요|이 몇이나 있나요|은 몇일까요|은 몇 되나요|은 몇 돼요|은 몇?|은 몇|은 얼마나요?|은 얼마나 되나요|은 얼마나 돼요|"
         "은 얼마나 됐나요|은 얼마나 된대요|은 얼마나 있나요|이 얼마나 많나요|이 얼마나 나왔나요|은 얼마인가요|은 얼마예요|은 얼마였나요|은 얼마입니까|은 얼마쯤 되나요|은 얼마 정도 되나요|은 얼마|은?|은 걸린 사람 중 몇 명인가요|은 걸린 분 가운데 몇 명인가요|"
         "은 다 해서 몇 명인가요|은 다 합쳐서 몇 명인가요|은 병원에서 신고 기준으로 몇 명인가요|은 보고 기준으로 몇 명인가요|은 앓고 있는 사람까지 몇 명인가요|은 앓고 계신 분까지 몇 명인가요|은 전국 가운데 몇 명인가요|은 어른과 아이 더해 몇 명인가요|은 2022년에요, 몇 명인가요|은 전국에서요, 몇 명인가요|은 2022년 기준, 몇 명인가요|은 2022년기준, 몇 명인가요")
    each(True, "홍역으로 입원한 사람이 {} 있었나요? 2022년이요", "혹시|정말|진짜|많이|더|또|그 해|그때|2022년에|전국에서|전국에|전국으로|제주로는|하나라도|한 명이라도|한 분도|한 사람이라도")
    each(True, "2022년에 홍역으로 입원한 사람{}", "이 계시나요|도 있었을까요|은 있었나요|이 있어요?| 수 있으면 알려 주세요|들 수 있으면 알려 주세요")
    each(True, "입원한 사람만 {}. 2022년 홍역은 몇 명인가요", "알려 주세요|알고 싶어요|보여 주세요|보려고요|따로요|골라 줘|추려 줘|뽑아 줘|세면요|세려고요|쳐서요|한정해서요|궁금해요|부탁해요|필요해요|주세요")
    each(True, "2022년 홍역은 몇 명인가요? {}", "입원한 사람이요|돌아가신 분만요|입원한 사람으로요|입원한 사람 통계요|입원한 사람 얘기예요|입원한 사람 이야기요|입원한 사람 이야기입니다|입원한 사람 얘기인데|입원한 사람 가운데서요|입원한 사람 중에서는요|65살 이상요")
    each(True, "입원한 사람 {} 홍역은 2022년에 몇 명인가요", "중|중에|중에서|중에서는|가운데|가운데서")
    each(True, "2022년 홍역에 걸려 입원한 사람 중 {}. 부탁해요", "확진자는 몇 명인가요|이웃 통계 주세요|이웃도 알려 주세요")
    each(True, "2022년 홍역으로 몇 명이 {}", "돌아가셨나요|숨졌나요|죽었나요|목숨을 잃었나요|세상을 떠났나요|희생됐나요|입원했나요|격리됐나요|격리되었나요|회복하였나요|백신을 맞았나요|검사를 받았나요")
    each(True, "2022년 홍역으로 {} 입원했나요", "몇 분이|몇 사람이|몇 건이나|얼마나")
    each(True, "2022년 {} 사람은 몇 명인가요", "외국에서 홍역에 걸린|해외에서 홍역에 감염된|국외에서 홍역이 옮은|해외여행 중에 홍역에 걸린|외국에서 홍역이 유입된|홍역 때 해외에서 입국한|외국에서 홍역으로 들어온|해외여행 다녀온 홍역|외국에서 온 홍역|홍역에 걸려서 돌아오신|"
         "홍역에 걸려 들어온|홍역에 걸려서 돌아온|홍역이 옮아서 귀국한|홍역이 옮아 입국한|홍역을 얻어 온|홍역을 달고 온|홍역에 걸린 채로 비행기 타고 온|국내에서 걸린 홍역|국내에서 감염된 홍역|국내에서 홍역이 옮은|나라 안에서 홍역이 옮은|"
         "한국 땅에서 홍역이 옮은|나라 안에서 물려 홍역에 걸린|나라 안에서 먹은 음식으로 홍역에 걸린|여기서 홍역이 옮은|여기서 물려 홍역에 걸린")
    each(True, "2022년 외국에서 걸려 들어온 홍역은 {}", "몇 건|몇 명|모두 몇 건|2022년에 몇 건|발생 건수가 얼마")
    each(True, "2022년 {} 홍역 환자 수", "외국인|내국인|남성|여성|남자|여자|어린이|어린이집|소아과|영유아|유아|아동|신생아|영아|청소년|노인|고령자|고령층|성인|학생|유치원생|군인|장병|임신부|임산부|남녀|20대|65세 이상|65살 이상|5살 이하|"
         "5살 미만|60살 넘은|3살 안 된|해외 유입|국외 유입|국내 발생|국외 감염|국내 감염|아이|아이들|어린아이|아기|애|어르신|어른")
    each(True, "2022년 홍역 해외 감염{}", "자 수| 건수| 현황| 추이| 통계|만 알려 줘|은 몇 건인가요")
    for form in ("2022년 홍역에 걸린 {} 수", "2022년 홍역은 {}는 몇 명인가요", "2022년 홍역은 {}가 몇 명인가요", "2022년 홍역 {} 확진자 수"):
        each(True, form, "아이|아기|애|어르신|어른")
    each(True, "2022년 홍역 {}", "앓은 아이 수|감염된 아이 수|확진된 아이 수|어르신은 몇 분|어르신이 몇 분")
    each(True, "2022년 65살 이상 홍역 {}", "환자는 모두 몇 명인가요|발생 건수를 알려 주세요|발생 현황을 보여 주세요|발생 추이를 보여 주세요|환자 통계를 보여 주세요")
    each(True, "2022년 쯔쯔가무시증 진드기 {}당 건수", "몇 마리|3마리")
    each(True, "입원한 사람이 {} 많은 시도는 2022년 홍역 몇 명인가요", "가장|제일")
    each(True, "2022년 홍역 {}", "환자 중 65세신 분은 몇 분인가요|환자 중 70대신 분은 몇 분인가요|환자 중 입원한 사람 가운데 확진된 사람은 몇 명인가요|입원한 사람 통계랑 환자 수 알려 줘|접종률이 높은 시도는 어디인가요")
    # 같은 말이 배경 이야기이거나 환자를 따로 세면 답한다
    each(False, "이웃에 입원한 분이 {} 2022년 홍역은 몇 명인가요", "계신데|계셔서|계시고|계시니까|계시지만|계시길래|계셔서요|계셔요|계시죠|계십니다")
    each(False, "입원한 분이 늘어난 2022년 홍역 {}", "환자는 몇 명인가요|환자 수|환자 몇 명|환자들이 몇 명|확진자 수|감염자 수|걸린 사람은 몇 명인가요|감염된 분은 몇 분인가요|확진된 사람 수|발생은 몇 명인가요|건수는 얼마 정도")
    each(False, "희생자가 나온 2022년 홍역은 {}나요", "몇 명이나 걸렸|모두 몇 명 걸렸|몇 명 감염됐|몇 명 확진됐|몇 명에게 번졌")
    each(False, "홍역으로 입원한 사람의 {} 2022년에 몇 명인지 알려 줘", "신고 절차,|생활 수칙,|관리 지침,|신고 기준,|신고 방법과")
    each(False, "입원한 사람이 {} 홍역은 2022년에 몇 명인가요", "많은|많다는|많던|대부분이라는|아니라")
    each(False, "홍역으로 입원한 사람은 {} 2022년 홍역은 몇 명인가요", "몇 주나 쉬나요?|몇 번 검사하나요?|얼마나 쉬어야 하나요?|얼마나 있다가 나오나요?|얼마나 있어야 하나요?")
    each(False, "입원한 분{} 2022년 홍역은 몇 명인가요", "이 계신 2021년과|이 수의사인데|께 알려 드리게|이 수만 명이라는데|들 이야기를 듣고")
    each(False, "입원한 사람 통계를 찾다가 2022년 홍역{} 궁금해요", " 환자 수가| 감염자 수가| 걸린 사람 수가| 건수가|은 몇 명이나 걸렸는지")
    each(False, "2022년 홍역 환자 수요. 입원한 사람 수{}", "는 필요 없어요|는 없어도 돼요|가 아니라요")
    each(False, "{} 2022년 홍역 환자는 몇 명인가요", "홍역 희생자 유족입니다.|돌아가신 분 이야기를 들었어요.|돌아가신 분 이야기예요.|입원한 사람 얘기입니다만|입원한 사람 통계를 찾다가|입원한 사람 통계는 필요 없고|입원한 사람 통계는 없나 봐요.|입원 환자 통계가 없으면|백신 맞은 사람만 안심이라네요.|"
         "입원한 사람 중에 이웃이 있는데|할머니가 돌아가신 뒤 환자가 몇 명인지|할머니가 돌아가신 후 환자가 몇 명인지|할머니가 돌아가신 다음 환자가 몇 명인지|할머니가 돌아가실 때는 몰랐어요. 돌아가신 때 환자가 몇 명인지|검사한 결과 환자가 몇 명인지|입원한 환자가 다수 있어요.|접종할 수 있는지 궁금해요.|입원 현황이 궁금한데|격리 수칙이 궁금해요.|입원한 사람이 수요일에 나왔대요.|입원 수속을 밟다가|"
         "걸린 아이가 등교할 수 있는지|맞은 백신이 다 떨어질 수도 있대요.|더 나은 환자 관리를 하려고요.|얼마나 심했으면 격리했을까요.|얼마나 아프면 입원했을까요.|해외 감염병 소식을 봤어요.|해외에서 온 친구가 걱정하던데|해외에서 입국했는데|60살 넘은 부모님이 걱정돼요.|"
         "5살 이하 아이를 키우는데|3살 안 된 아기의 접종 기준과")
    each(False, "2022년 홍역 {}", "환자 수는 몇 명으로 회복됐나요|환자는 몇 명이고 언제 격리했나요|검사 받은 사람 중에 확진된 사람은 몇 명인가요|검사한 분 가운데 양성 나온 사람은 몇 명인가요|의심 환자 중 확진된 사람은 몇 명인가요|"
         "의심 환자 가운데 실제 걸린 사람은 몇 명인가요|의심 환자 중 양성 나온 사람은 몇 명인가요|걸리신 분은 몇 분인가요|해외 감염 포함 몇 명인가요|해외 감염이라던데 환자는 몇 명인가요|걸린 아이 어른 다 해서 몇 명인가요|걸린 아이 어른 모두 몇 명인가요|걸린 아이 어른 합쳐 몇 명인가요")
    each(False, "{} 홍역에 걸린 사람은 2022년에 몇 명인가요", "우리나라 안에서|한국 땅에서|국내에서|외국에서 유행하는|외국에서 유명한|외국에서 시작된|외국에서 번진|외국에서 퍼진|외국에서 흔한|해외 감염병인|경기도 사는데 여기서")
    each(False, "2022년 홍역에 걸려 {} 온 사람은 몇 명인가요", "병원에|보건소에|응급실에|신고가 들어|진료를 받으러")
    each(False, "외국에서 걸린 친구{} 2022년에 몇 명이나 홍역에 걸렸나요", "인데|가 있어요.")
    each(False, "{} 환자 수", "2020 대구 홍역|소아마비가 걱정돼요. "
         "2022년 홍역")
    each(False, "우리 반 아이들이 몇 명{} 2022년 홍역 환자는 몇 명인가요", "이 결석했어요.|이나 결석했어요.|이나 아파요.|이나 빠졌어요.|이나 쉬어요.|인 반인데")
    each(False, "{} 따지지 말고 2022년 홍역 환자 수", "나이는|연령은|연령대는|성별은|남녀|지역은|시도별로|국적은|어디서 옮았는지는|어디서 물렸든|나이, 성별, 지역")
    each(False, "2022년{} 지역은 나누지 말고 홍역 환자 수", ",|에|도")
    each(False, "안녕하세요. 지역은 {}지 말고 2022년 홍역 환자 수", "따지|가리|나누")
    assert not parse_question("2022년 발생 건수도 알려줘", aliases, kw, "나이는 따지지 말고 홍역의 신고 기준을 설명하고 2022년 발생 건수도 알려줘").unresolved
    # 복합 질문: 통계 절에 병·연도·시도가 없으면 질문 전체에서 채운다
    p = parse_question("최근 3년 발생 추이를 함께 보여줘", aliases, kw, "수두의 신고 기준을 설명하고 최근 3년 발생 추이를 함께 보여줘")
    assert (p.spec.disease, p.spec.agg, p.unresolved) == ("수두", "by_year", None), p
    assert not parse_question("2022년 발생 건수도 알려줘", aliases, kw, "홍역으로 격리된 환자의 신고 기준을 설명하고 2022년 발생 건수도 알려줘").unresolved
    assert parse_question("2022년 발생 건수도 알려줘", aliases, kw, "어린이 홍역 환자의 신고 기준을 설명하고 2022년 발생 건수도 알려줘").unresolved
    p = parse_question("2022년 발생 건수도 알려줘", aliases, kw, "서울시 수두 신고 기준과 2022년 발생 건수도 알려줘")
    assert (p.spec.disease, p.spec.regions, p.unresolved) == ("수두", ["서울"], None), p
    p = parse_question("2022년 전국 발생 건수도 알려줘", aliases, kw, "서울 수두 신고 기준과 2022년 전국 발생 건수도 알려줘")
    assert (p.spec.disease, p.spec.regions, p.unresolved) == ("수두", [], None), p   # '전국'은 문서 절의 시도를 물려받지 않는다
    p = parse_question("2022년 시도별 발생 건수도 알려줘", aliases, kw, "서울시의 수두 신고 기준을 설명하고 2022년 시도별 발생 건수도 알려줘")
    assert (p.spec.regions, p.spec.agg, p.unresolved) == ([], "by_region", None), p   # 시도별도 물려받지 않는다
    assert parse_question("2022년 수두 발생 건수 " + "가" * 1000, aliases, kw).unresolved   # 너무 긴 질문은 읽지 않는다
    assert parse_question("2022년 발생 건수도 알려줘", aliases, kw, "강남구 수두 신고 기준과 2022년 발생 건수도 알려줘").unresolved
    assert split_composite("수두의 신고 기준을 설명하고 2023년 발생 건수도 알려줘") == \
        ("수두의 신고 기준을 설명해줘", "2023년 발생 건수도 알려줘")
    assert split_composite("2023년 수두 발생 건수를 알려주고 수두의 신고 기준도 설명해줘") == \
        ("수두의 신고 기준도 설명해줘", "2023년 수두 발생 건수를 알려")
    assert split_composite("2023년 수두 발생 건수") is None
    assert split_composite("2022년 수두 발생 건수를 서울과 부산으로 나눠 보여주고 신고 기준도 설명해줘")[1] == \
        "2022년 수두 발생 건수를 서울과 부산으로 나눠 보여", "시도 목록 한가운데서 잘랐다"
    p = parse_question("2022년 몇 명이었는지 알려줘", aliases, kw, "수두 사망자의 감염병 급을 설명하고 2022년 몇 명이었는지 알려줘")
    assert p.unresolved, "질문 전체의 측정값(사망)을 버리고 빌려 온 병의 건수로 답했다"
    assert not _OTHER_TIME.search("2023년 말라리아"), "'말라리아'의 말은 연말이 아니다"
    p = parse_question("발생 건수도 알려줘", aliases, kw, "2022년 상반기 수두 신고 기준을 설명하고 발생 건수도 알려줘")
    assert p.unresolved, "빌려 온 연도에 붙은 시간 표현(상반기)을 버렸다"

    # SQL 다리의 근거 판정: 수치 없음 표식(-1)이 든 칸이 있으면 근거 부족, 실제 0건은 답. 근거 문장은 '무엇: 값'
    import json
    import math
    import tempfile
    from pathlib import Path
    from unittest import mock

    class _Agents:
        graph = type("G", (), {"aliases": aliases, "safe_terms": ()})()
        parse = Agents.parse

    for rows, want in (([{"cases": 0, "no_figure": 0}], None), ([{"cases": 5, "no_figure": 1}], "INSUFFICIENT_EVIDENCE"),
                       ([{"cases": None, "no_figure": 1}], "INSUFFICIENT_EVIDENCE"), ([], "INSUFFICIENT_EVIDENCE"),
                       ([{"cases": 12, "no_figure": 0}], None)):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sql_tool, "answer", lambda q, spec, **kw: {
                "rows": rows, "row_count": len(rows), "source_id": "t", "sql": "", "params": []}):
            st = RunState(run_id="t", qid="q", question="2023년 수두 발생 건수", system="proposed")
            tr = Tracer(Path(d) / "t.jsonl")
            with tr.query("q"):
                got = _leg(st, tr, _Agents(), "SQL")
            assert got == want, (rows, got)
            assert st.abstain_detail.endswith("칸이 있다" if any(r["no_figure"] for r in rows) else "통계가 없다") if want else st.abstain_detail is None, (rows, st.abstain_detail)
            assert want or st.evidence[0]["text"] == f"수두, 2023~2023년, 전국 — 합계: {rows[0]['cases']}", st.evidence
    for reason, want in (("OUT_OF_SCHEMA", "연도 2010 범위 밖"), ("SQL_EXECUTION_FAILURE", None)):   # 실행 실패의 글은 까닭으로 내보내지 않는다(파일 경로가 들 수 있다)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sql_tool, "answer", side_effect=sql_tool.SqlError(reason, "연도 2010 범위 밖")):
            st, tr = RunState(run_id="t", qid="q", question="2023년 수두 발생 건수", system="proposed"), Tracer(Path(d) / "t.jsonl")
            with tr.query("q"):
                assert (_leg(st, tr, _Agents(), "SQL"), st.abstain_detail) == (reason, want), st.abstain_detail
    # 해석기가 거절하면 도구 줄 대신 parse_question 줄에 그 이유가 남는다(SQL 도구는 부르지 않는다)
    with tempfile.TemporaryDirectory() as d, mock.patch.object(sql_tool, "answer", lambda *a, **kw: 1 / 0):
        st = RunState(run_id="t", qid="q", question="2023년 해운대구 수두 발생 건수", system="proposed")
        tr = Tracer(Path(d) / "t.jsonl")
        with tr.query("q"):
            assert _leg(st, tr, _Agents(), "SQL") == "OUT_OF_SCHEMA"
        lines = [json.loads(x) for x in (Path(d) / "t.jsonl").read_text(encoding="utf-8").split("\n") if x]
        assert [x["tool"] for x in lines] == ["parse_question", "_run"], lines
        assert not lines[0]["ok"] and lines[0]["error"].startswith("OUT_OF_SCHEMA: ") and "해운대구" in lines[0]["error"], lines
    assert _rows_text(sql_tool.QuerySpec(disease="수두", year_from=2025, year_to=2026, agg="by_year"),
                      [{"year": 2025, "cases": 5, "no_figure": 0}, {"year": 2026, "cases": 3, "no_figure": 0}]) == \
        f"수두, 2025~2026년, 전국 — 2025: 5, 2026: 3 (2026년 수치는 {sql_tool.AS_OF}까지의 부분 집계)"

    # 복합 질문의 문서 다리는 문서 절을 그대로 찾는다(통계 절의 병 이름을 붙이지 않는다)
    seen = []
    _Agents.docs = type("D", (), {"search": lambda self, query, **kw: seen.append(query) or []})()
    with tempfile.TemporaryDirectory() as d:
        st = RunState(run_id="t", qid="q", question="2022년 수두 발생 건수와 신고 기준을 알려줘", system="proposed")
        st.route_pred = "COMPOSITE"
        tr = Tracer(Path(d) / "t.jsonl")
        with tr.query("q"):
            assert _leg(st, tr, _Agents(), "DOCUMENT") == "INSUFFICIENT_EVIDENCE"
    assert seen == ["신고 기준을 알려줘"], seen

    # 조문의 내용을 번호로만 물은 질문은 라우터가 무엇이라 했든 문서로 보낸다. 다른 말이 섞인 질문은 규칙 라우터가 거절하려던 것만 보내고, 다른 것도 함께 물었으면 그대로 둔다
    law = type("D", (), {"look": lambda self, q: Look(exact=q == "제23조는?", lead=((3,),) if "제23조" in q else (), mixed="의료법" in q)})()
    for q, said, via, want in (("제23조는?", "ABSTAIN", "rules", "DOCUMENT"), ("제23조는?", "ABSTAIN", "llm", "DOCUMENT"), ("제23조는?", "DOCUMENT", "llm", "DOCUMENT"), ("제23조는?", "GRAPH", "rules", "DOCUMENT"),
                               ("제23조에서 누가 내나?", "ABSTAIN", "rules", "DOCUMENT"), ("제23조에서 누가 내나?", "ABSTAIN", "llm", "ABSTAIN"), ("제23조에서 누가 내나?", "GRAPH", "rules", "GRAPH"), ("제23조와 의료법 제3조?", "ABSTAIN", "rules", "ABSTAIN"), ("누가 내나?", "ABSTAIN", "rules", "ABSTAIN")):
        with mock.patch.object(router, "route", lambda q, use_llm=True: {"route": said, "conf": 0.25, "via": via, "tokens_in": 0, "tokens_out": 0}):
            r = route(q, type("A", (), {"docs": law})(), True)
            assert (r["route"], r["conf"], r.get("said")) == ((want, 0.55, [said, 0.25]) if want == "DOCUMENT" else (want, 0.25, None)), (q, said, via, r)
    assert route("제23조는?", None, False)["route"] == "ABSTAIN"   # 문서 도구가 없는 시험용 agents

    # 두 부분 질문에서 통계 쪽이 저장소 밖(결핵)이면 조문만으로 답하지 않는다. 이 저장소로 답할 수 없는 조문을 물었으면 그 까닭이 trace 에 남는다.
    # 근거로 쓰는 것: 번호로 댄 조문의 조각은 다, 점수로 찾은 것은 위의 셋
    class _Docs:
        look = lambda self, q: Look("이 법에 없는 조문: 제112조") if "제112조" in q else Look()
        def search(self, query, **kw):
            assert kw == {"k": 5, "min_score": _RERANK_MIN}, kw   # 하한을 주지 않으면 없는 조문도 답이 된다
            return [] if "제112조" in query else [{"source_id": f"idc:2#{i}", "text": "t", "article_no": "제2조", "score": s, "via": via} for i, (s, via) in enumerate(ROWS)]
    five = [(0.9 - i / 10, "search") for i in range(5)]
    _Agents.docs, only_e = _Docs(), ALL_TRIGGERS - {"OUT_OF_SCHEMA", "PRIVACY_RESTRICTED", "LOW_ROUTER_CONFIDENCE", "GRAPH_PATH_NOT_FOUND"}
    for q, on, ROWS, want, used in (("결핵의 신고 기준을 설명하고 2023년 발생 건수도 알려줘", ALL_TRIGGERS, five, ("ABSTAIN", "OUT_OF_SCHEMA"), 3), ("결핵의 신고 기준을 설명하고 2023년 발생 건수도 알려줘", only_e, five, ("ABSTAIN", "INSUFFICIENT_EVIDENCE"), 3),
                                    ("결핵의 신고 기준을 설명하고 2023년 발생 건수도 알려줘", frozenset(), five, ("ANSWER", None), 3), ("제112조의 절차를 설명해줘", ALL_TRIGGERS, five, ("ABSTAIN", "INSUFFICIENT_EVIDENCE"), 0),
                                    ("신고 절차를 설명해줘", ALL_TRIGGERS, five, ("ANSWER", None), 3), ("신고 절차를 설명해줘", ALL_TRIGGERS, five[:2], ("ANSWER", None), 2), ("제2조를 설명해줘", ALL_TRIGGERS, [(None, "exact")] * 5, ("ANSWER", None), 5),
                                    ("제2조의 신고 절차를 설명해줘", ALL_TRIGGERS, [(0.001, "exact"), (None, "exact")] + five[:4], ("ANSWER", None), 5), ("제2조의 신고 절차를 설명해줘", ALL_TRIGGERS, [(five[2][0], "exact")] + five[:4], ("ANSWER", None), 4), ("제2조의 신고 절차를 설명해줘", ALL_TRIGGERS, [(0.95, "exact")] + five[:4], ("ANSWER", None), 3)):
        with tempfile.TemporaryDirectory() as d:
            tr = Tracer(Path(d) / "t.jsonl")
            with tr.query("q"):
                st = run_query(q, "q", tr, _Agents(), abstain_on=on, use_llm=False, generate=False)
            assert (st.verdict, st.abstain_reason, len(st.cited)) == (*want, used) and st.cited == [e["source_id"] for e in st.evidence if e["source_type"] == "document"] == [f"idc:2#{i}" for i in range(used)], (q, sorted(on), st)
            assert st.abstain_detail == ("병 이름을 찾지 못했다" if "결핵" in q else "이 법에 없는 조문: 제112조" if "제112조" in q else None), (q, st.abstain_detail)
            found = [json.loads(x) for x in tr.path.read_text(encoding="utf-8").split("\n") if '"retrieve_documents"' in x][0]["output"]
            assert found == ({"hits": 0, "chunks": [], "why": "이 법에 없는 조문: 제112조"} if "제112조" in q else {"hits": len(ROWS), "chunks": [[f"idc:2#{i}", s, via] for i, (s, via) in enumerate(ROWS)]}), found
    with tempfile.TemporaryDirectory() as d:   # 아는 낱말이 없어 라우터가 거절해도 없는 조문이면 그 까닭을 낸다
        tr = Tracer(Path(d) / "t.jsonl")
        with tr.query("q"):
            st = run_query("제112조는 무엇을 규정하나", "q", tr, _Agents(), use_llm=False, generate=False)
        assert (st.abstain_reason, st.abstain_detail) == ("LOW_ROUTER_CONFIDENCE", "이 법에 없는 조문: 제112조"), st
    with mock.patch.object(sql_tool, "DB", Path(tempfile.gettempdir()) / "rca_no_such_dir" / "kdca.db"):
        try:   # SQL 저장소가 없으면 모델을 올리기 전에 멈춘다(질의마다 SQL_EXECUTION_FAILURE 로 거절하지 않게)
            Agents(); assert False, "SQL 저장소가 없는데 시작했다"
        except FileNotFoundError:
            pass
    with tempfile.TemporaryDirectory() as d:
        empty = Path(d) / "kdca.db"
        empty.write_bytes(b"")
        with mock.patch.object(sql_tool, "DB", empty):
            try:   # 빈 파일·표 없는 파일도 시작할 때 멈춘다
                Agents(); assert False, "읽지 못하는 SQL 저장소로 시작했다"
            except RuntimeError:
                pass

    # 답변 생성: 형식이 틀린 응답(빠진 키, 불리언·문자열 confidence, 아주 큰 정수, NaN)은 근거 나열로 대신한다
    replies = [({"answer": "a", "supported": True, "confidence": 0.9}, ("a", 0.9, False)),
               ({"answer": "a", "supported": "false", "confidence": 0.9}, ("a", 0.1, False)),
               ({"answer": "a"}, None), ({"answer": "a", "supported": True}, None),
               ({"answer": "a", "confidence": 0.9}, None), ({"answer": "a", "supported": True, "confidence": True}, None),
               ({"answer": "a", "supported": True, "confidence": "0.9"}, None),
               ({"answer": "a", "supported": True, "confidence": 10 ** 400}, None),
               ({"answer": "a", "supported": True, "confidence": math.nan}, None),
               ({"answer": "a", "supported": False, "confidence": "x"}, None), ({"answer": "", "supported": True,
                                                                                  "confidence": 0.5}, None),
               ({"answer": "\ud800", "supported": True, "confidence": 0.9}, None),
               ({"answer": "a", "supported": "\ud800", "confidence": 0.9}, None)]
    asked: list = []
    for reply, want in replies:
        with tempfile.TemporaryDirectory() as d, mock.patch.object(llm, "ping", lambda timeout=5: True), \
                mock.patch.object(llm, "chat_json", lambda m, **kw: asked.append(m[1]["content"]) or {"json": reply, "tokens_in": 1, "tokens_out": 1}):
            st = RunState(run_id="t", qid="q", question="제60조의2의 2항, 제18조의3항, 제42조의2 3항, 제2조의 뜻", system="proposed")
            st.evidence.append({"source_type": "sql", "source_id": "t", "text": "x" * 400})
            st.evidence.append({"source_type": "graph", "source_id": "g", "text": "y" * 400})
            st.evidence.append({"source_type": "document", "source_id": "d", "text": "z" * 1200})
            tr = Tracer(Path(d) / "t.jsonl")
            with tr.query("q"):
                a, c = _generate(st, tr)
            got = (a, c, st.degraded)
            assert got == want if want else (st.degraded and a == f"근거:\n[sql] {_COUNTS}: " + "x" * 400 + "\n[graph] g: " + "y" * 400
                                             + "\n[document] d: " + "z" * 1200), (reply, got)
            steps = [json.loads(x) for x in tr.path.read_text(encoding="utf-8").split("\n") if x]   # LLM 줄이 남는다
            assert any(x["tool"] == "generate_answer" and x.get("kind") == "llm" for x in steps), (reply, steps)
    # 근거로는 답할 수 없다는 답(supported=false, 통계뿐인데 환자 아닌 사람을 센 답)은 신뢰도 0.1 이고, 까닭은 LLM 의 글이 아니다
    for text, sup, stores, ok in (("수두로 돌아가신 분은 없습니다.", False, "graph", False), ("수두 주사를 맞은 사람은 30명입니다.", True, "sql", False),
                                  ("수두로 돌아가신 분은 없었습니다.", True, "sql", False), ("사망자는 보고되지 않았습니다.", True, "sql", False), ("재감염자는 30명입니다.", True, "sql", False),
                                  ("수두 주사를 맞은 사람은 30명입니다.", True, "sql document", True), ("수두 환자는 30명입니다.", True, "sql", True),
                                  ("수두에 걸린 사람은 없었습니다.", True, "sql", True), ("수두 환자는 보고되지 않았습니다.", True, "sql", True), ("수두를 진단받은 분은 30명입니다.", True, "sql", True),
                                  ("수두에 걸리신 분은 30분입니다.", True, "sql", True), ("신고된 숫자는 30명입니다.", True, "sql", True), ("대부분이 경기(30명)입니다.", True, "sql", True),
                                  ("수두로 집계된 사람은 30명입니다.", True, "sql", True), ("수두 신고자는 30명입니다.", True, "sql", True), ("수두로 확진된 사람은 30명입니다.", True, "sql", True),
                                  ("수두 주사를 맞은 분은 30분입니다.", True, "sql", False), ("수두 환자는 30명입니다.", 0.05, "sql", False)):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(llm, "ping", lambda timeout=5: True), \
                mock.patch.object(llm, "chat_json", lambda m, **kw: {"json": {"answer": text, "supported": bool(sup), "confidence": 0.05 if sup == 0.05 else 0.9}, "tokens_in": 1, "tokens_out": 1}):
            st = RunState(run_id="t", qid="q", question="q", system="proposed")
            st.evidence.extend({"source_type": t, "source_id": "s", "text": "t"} for t in stores.split())
            tr = Tracer(Path(d) / "t.jsonl")
            with tr.query("q"):
                got = _generate(st, tr)[1], st.abstain_detail
        assert got == ((0.9, None) if ok else (0.05 if sup == 0.05 else 0.1, "찾은 근거에 물은 것이 없다")), (text, stores, got)
    other = lambda a: bool(_PEOPLE.search(a) and not _PATIENTS.search(_plain(a)))   # 통계만 보고 쓴 답이 환자 아닌 사람을 세나
    for w in "주사를 맞은 분이|재감염자가|재감염된 사람은|입원한 사람의 수는|입원한 사람 수는".split("|"):
        assert other(f"수두 {w} 30명입니다."), w
    for w in "가 발생한 사람은|가 발병한 사람은| 감염자는|에 감염된 사람은|에 걸렸던 사람은|를 앓은 사람은|를 앓았던 사람은|를 겪은 분은|로 신고된 사람은|로 보고된 분은".split("|"):
        assert not other(f"수두{w} 30명입니다."), w
    assert not other("사람 수로는 알 수 없고 건수로만 압니다.") and not other("사람 수는 따로 없고 30건입니다.")
    assert {x.split("\n")[0] for x in asked} == {"질문: 제60조의2 2항, 제18조 3항, 제42조의2 3항, 제2조의 뜻"}, asked[0]
    for n, want in ((3, 2000), (4, 4000)):   # 문서 근거가 셋을 넘으면(조문 전체) 답이 길 수 있다
        limits: list = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(llm, "ping", lambda timeout=5: True), \
                mock.patch.object(llm, "chat_json", lambda m, **kw: limits.append(kw["max_tokens"]) or {"json": replies[0][0], "tokens_in": 1, "tokens_out": 1}):
            st = RunState(run_id="t", qid="q", question="q", system="proposed")
            st.evidence.extend({"source_type": t, "source_id": "s", "text": "t"} for t in ["sql"] + ["document"] * n)
            tr = Tracer(Path(d) / "t.jsonl")
            with tr.query("q"):
                _generate(st, tr)
        assert limits == [want], (n, limits)
    print(f"orchestrator.py self-check OK — 파서 탐침 {len(C) + len(tried)}개, 복합 질문 11개, SQL 근거 7개, 답변 형식 {len(replies)}개")
