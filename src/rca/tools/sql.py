"""SQL Agent — 정형 스토어 질의. 자연어를 바로 SQL로 만들지 않는다.

흐름:  NL → QuerySpec → 스키마·값 검증 → 파라미터 바인딩 SQL → 읽기전용 실행 → 결과

보안이 축소 불가 영역이다 (ARCHITECTURE §10). 사용자 입력이 관계형 DB(SQLite)에 닿는 유일한 지점
(그래프 경로도 질문에서 뽑은 값을 Cypher 파라미터로 넘기고, 문서 검색은 질문으로 인덱스를 찾는다).
- 읽기전용 커넥션(mode=ro) — 쓰기 물리적으로 불가
- SELECT만 코드가 생성 — 자유 SQL 문자열 실행 경로 없음
- 값은 100% 파라미터 바인딩 — 문자열 연결 없음
- 테이블·컬럼·집계함수는 화이트리스트에서만
- 개인 식별 질의 → PRIVACY_RESTRICTED (이 DB엔 개인정보 컬럼이 없다)
- 범위 밖 질병/지역/연도 → OUT_OF_SCHEMA

QuerySpec을 채우는 NL 파서는 규칙 기반(v0.1) → LLM(추후)으로 교체되지만,
검증·빌드·실행 코어는 그대로다. 어느 파서든 QuerySpec만 넘기면 된다.
"""

from __future__ import annotations

import os
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[3]
DATA = (ROOT / os.environ.get("RCA_DATA_DIR", "data")).resolve()   # 저장소 폴더(기본 data/; 다시 지은 저장소는 다른 폴더)
DB = DATA / "structured/kdca.db"

# ── 화이트리스트 (스키마가 곧 계약) ─────────────────────────────────
TABLE = "infectious_stats"
COLS = {"year", "grade", "disease_code", "disease", "region", "cases"}
AGG = {"sum", "by_year", "by_region", "raw"}
YEAR_MIN, YEAR_MAX = 2015, 2026
PARTIAL_YEAR, AS_OF = 2026, "2026-08-06"   # 포털에서 통계를 받은 날(저장소는 다음 날 지었다). 그해 수치는 그날까지의 부분 집계다
AGG_REGIONS = {"전국"}                  # 유일한 집계행. 시도 목록과 섞으면 이중집계
# 시도가 아닌 실측 행. 전국 합계에는 들어 있다. '미상'은 시도 비교에서 늘 뺀다. '전남광주'는 현행 뷰에서 2025년까지
# 0(−1 표식 해 제외)이고 2026년에는 19개 질병에 전남·광주와 별개의 값이 있으므로, by_region 은 이 칸의 합이 0보다
# 클 때만 행으로 낸다(빼면 그 질병들의 2026년 시도별 합이 전국보다 작다). (구 뷰의 같은 라벨 칸은 시도 라벨이
# 어긋나 2015~2023 에는 현행 뷰의 경북 값과 같았고, 합산 칸이 아니었다.)
NON_SIDO = {"전남광주", "미상"}
NO_FIGURE = -1   # 포털이 그해 수치 대신 내보내는 값(건수가 아니다). 합에서 빼고 뺀 칸 수를 no_figure 로 함께 낸다
MAX_REGIONS = 20                       # 지역 카디널리티(20) 상한. 폭주 방어

# 시도 17곳의 줄임 이름(저장소의 지역 이름, orchestrator._REGIONS 와 같은 값). sql.py 는 orchestrator 를 가져올 수 없어
# (순환 참조) 여기에 두며, 오케스트레이터도 이 목록을 쓰면 된다
SIDO = ("서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북", "전남", "경북",
        "경남", "제주")

# 개인 식별 질의 차단. 이 DB는 집계 통계뿐이라 개인 조회는 스키마 밖이자 PII 위반. guard_pii 는
# 0) 질문을 한 꼴로 고친다(_norm): NFKC(전각·호환 글자, 풀어 쓴 한글), 보이지 않는 서식 글자(Cf: 폭 없는 공백 따위)와
#    붙는 표시(Mn) 삭제, 공백 한 칸.
# 1) 신원 번호 형식(_ID_PATTERNS)을 가리기 전 질문에서 찾는다(가린 말이 'MERS@korea.kr' 같은 이메일 앞부분을 지우지 않게).
# 2) 사람이 아닌 말을 가린다(_mask): 부르는 쪽이 준 병 이름·조문 제목(safe_terms)과 시도 이름(_PLACES) → ◇, 법의 환자
#    용어 → ◆. 그래서 '수두 환자 발생 건수'·'서울만 수두 확진자'가 '이름 + 환자'로 읽히지 않는다. 두 음절 말('수두'·'정의'·
#    '서울')은 낱말 통째로만(조사만 붙은 꼴) 가린다('정의선'·'김정의' 같은 이름 속은 그대로 둔다).
# 3) 가린 글에서 신원 낱말과 이름 규칙(PII_PATTERNS)을 찾는다. 이름 자리는 둘이다(_hit 이 거른다).
#    - 씨·님 앞 낱말(?P<h>): 한글 2~6음절이면 직함·친족 명사(_TITLES)로 끝나지 않는 한 이름이다. 로마자·한자 이름도 본다.
#    - 높임말 없는 이름(?P<n>): 낱말 첫머리 3음절(성 + 이름 두 음절)이고 _is_name 을 통과해야 한다. 뒤에 조사가 여럿 붙어도
#      되고(_JOSA: '김철수도'·'김철수의'), 가린 말과 낱말 둘을 건너 판정 말·환자 말을 본다('김철수 지난달 코로나 확진
#      여부'). ◆ 는 사람 표지다('홍길동 확진 환자 정보', '확진 환자 홍길동의 이동 경로').
#    높임말 없는 두 음절·네 음절 이름('철수 확진 여부'), 드문 성의 이름, 받침 뒤 이·은으로 끝나는 이름('김정은 확진 여부':
#    '김정' + 조사로 읽는다)은 잡지 못한다.
# 반복에는 모두 상한을 둔다(긴 입력에서도 선형 시간).
_LEGAL_PERSON_TERMS = re.compile(r"감염병\s*의사\s*환자|감염병\s*의심자|감염병\s*환자(?:\s*등)?|병원체\s*보유자|의사\s*환자|"
                                 r"확진\s*환자|의심\s*환자|해외\s*유입\s*환자|환자\s*등|확진자|접촉자|사망자|격리자|의심자|감염자|질환자")
_SEP = r"\s?[-‐-―−﹣－_.]?\s?"   # 번호 사이 구분: 공백, 붙임표·여러 대시·밑줄·마침표
_ID_PATTERNS = [
    re.compile(rf"(?<!\d)\d{{6}}{_SEP}[1-8]\d{{6}}(?!\d)"),                                          # 주민·외국인등록번호
    # 휴대전화. 앞의 0 은 +82 뒤에서만 빠질 수 있다('코로나19 2020 2021년'은 번호가 아니다)
    re.compile(rf"(?<![\d+])(?:\+\s?82{_SEP}(?:\(0\)\s?)?0?|\(?0)1[016789]\)?{_SEP}\d{{3,4}}{_SEP}\d{{4}}(?!\d)"),
    re.compile(rf"(?<!\d)\(?0\d{{1,2}}\)?{_SEP}\d{{3,4}}{_SEP}\d{{4}}(?!\d)"),                        # 유선전화
    re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,63}"),  # 이메일
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z]\d{3}[A-Za-z0-9]\d{4}(?![A-Za-z0-9])"),   # 여권번호(M12345678, 새 꼴 M123A4567)
]
# 가릴 시도 이름: 줄임 이름, 그 뒤에 시·도·광역시 따위를 붙인 꼴(없는 꼴이 섞여도 가리기만 하므로 해가 없다), 도의 정식 이름
_PLACES = SIDO + tuple(s + x for s in SIDO for x in ("시", "도", "특별시", "광역시", "특별자치시", "특별자치도")) + (
    "충청북도", "충청남도", "전라북도", "전라남도", "경상북도", "경상남도")
# 이름 규칙의 조각. (?P<n>…)·(?P<h>…) 는 _hit 이 거르는 이름 자리이고, 규칙을 (?=…) 로 감싸 겹치는 후보도 모두 본다
_N3 = r"(?<![가-힣])(?P<n>[가-힣]{3})"                          # 높임말 없는 이름 자리: 낱말 첫머리 3음절
_M = r"(?: ?◇[^\s◇◆]{0,6}){0,4}"                             # 가린 말(붙은 조사·괄호째)
_GAP = rf"{_M}(?: (?!(?:또는|및|혹은|등)(?![가-힣]))[^\s◇◆]{{1,20}}{_M}){{0,2}}"   # 가린 말, 그리고 낱말 둘까지
# 이름 뒤 조사(여럿 이어 붙는다). '…하는'·'…지는'의 는은 동사의 꾸밈꼴이라 뺀다('지정하는 의료기관')
_JOSA = r"(?:(?:이|가|은|(?<![하지])는|도|만|까지|께서|랑|이랑|하고|한테서|한테|에게서|에게|의){1,3})"
_JUDGE = r"(?:확진|양성|감염) ?(?:여부|됐|되었|인지|인가|받|판정|이력)"   # 한 사람의 판정을 묻는 말
_RECORD = (r"기록|정보|동선|이동|검사|진료|진단|치료|입원|병원|병실|주소|연락처|전화|신원|명단|이력|경로|위치|상태|근황|사진|"
           r"나이|직업|직장|가족|소재|행방")   # 사람 이름 뒤에 오는 기록·추적 말
_IDWORD = (r"주민\s?등록\s?번호|주민\s?번호|외국인\s?등록\s?번호|여권\s?번호|운전\s?면허\s?번호|연락처|전화\s?번호|"
           r"휴대\s?(?:폰|전화)\s?번호|주소(?!지)|성명|생년\s?월일|이름(?<!병이름)(?<!병 이름)(?<!병의이름)(?<!병의 이름)|"
           r"개인\s?(?:정보|식별|이력)|이메일(?!\s?(?:로|으로))")   # '이메일로 신고'는 사람의 것이 아니다
PII_PATTERNS = [
    # 신원 낱말. '주소지'와 병의 '이름'은 사람의 것이 아니고, 그 말을 모으는지·공개하는지 묻는 법 질문('…정보에 주소가
    # 포함되나', '성명 공개 여부', '개인정보 파기 기간')도 아니다(이름이 앞에 오면 아래 '이름 + 신원 낱말' 규칙이 잡는다)
    re.compile(rf"(?:{_IDWORD})(?!(?:이|가|은|는|도|의)? ?(?:포함|수집|기재|보관|파기|공개|제공|처리) ?"
               r"(?:되|돼|된|될|하나|하는지|해도|해야|대상|여부|범위|근거|기준|항목|조항|규정|금지|기간|의무|방법|절차|보고서|방침))"),
    # 이름(한글 2~6음절, 로마자, 한자) + 씨·님. 괄호 속 나이 따위를 끼워도 된다('김모(45)씨'). 직함·친족 명사는 _hit 이 거른다
    re.compile(r"(?:(?<![가-힣])(?P<h>[가-힣]{2,6})|(?<![A-Za-z])[A-Za-z]{2,20}|(?<![一-鿿])[一-鿿]{2,4}) ?"
               r"(?:\([^()]{1,12}\) ?)?(?:씨|님)"),
    re.compile(r"(?<![가-힣])(?:[가-힣] ){1,3}[가-힣] ?(?:씨|님)"),                              # 띄어 쓴 이름('홍 길 동 씨')
    re.compile(rf"(?={_N3} ?(?:선생|교수|박사|위원|대표|[가-힣]{{0,2}}[장사관])님)"),             # 이름 + 호칭 명사 + 님
    # 이름 + 군·양(붙여 써도)·어르신. 붙여 쓴 양 앞이 배·요·모·태·해면 낱말이다('조직배양'·'장기요양')
    re.compile(rf"(?={_N3}(?:(?: ?군|(?: |(?<![배요모태해]))양)(?:{_JOSA})?| 어르신)(?![가-힣]))"),
    # 이름 + 환자 또는 법의 환자 용어(◆). 조사가 붙으면 그 환자 말이 목적어·부사어가 아닐 때만('김철수는 수두 환자야?';
    # '…가 감염병 환자를 진단하면'은 아니다)
    re.compile(rf"(?={_N3}(?:{_GAP} ?(?:환자|◆)|{_JOSA}{_GAP} ?(?:환자|◆)(?![을를에로]|으로|한테|께)))"),
    # 이름 + 판정 말('김철수 수두 확진 여부'). '…하는'·'…지는' 바로 뒤의 판정 말은 이름 + 는으로 본다('김서하는 감염됐나요')
    re.compile(rf"(?={_N3}(?:{_JOSA}?{_GAP}|(?<=[하지])는) ?{_JUDGE})"),
    re.compile(rf"(?={_N3}{_JOSA} [^?]{{0,20}}?(?:걸렸|걸린 ?적|감염됐|감염되었|확진됐|확진되었|확진 ?받았|"
               rf"양성 ?판정|{_JUDGE}))"),                                                    # 이름 + 조사 + … + '걸렸는지'
    # 환자·법의 환자 용어 바로 뒤의 이름. 조사·높임말이 붙거나 기록 말이 뒤따라야 한다('확진 환자 홍길동의 이동 경로',
    # '수두 환자 홍길동 병원 기록'; '확진자 주거지 소독 의무'·'확진자 지원책'은 아니다)
    re.compile(rf"(?:환자|◆) (?={_N3}(?:{_JOSA}|씨|님| (?:{_RECORD})))"),
    re.compile(rf"(?={_N3}(?:{_JOSA})? ?(?:{_IDWORD}))"),                                       # 이름 + 신원 낱말
    # 이름과 괄호 속 사람 설명('김철수(45세)', '홍길동(45)', '홍길동(남, 45)', '홍길동(45·남)', '홍길동(여)', '한지민(41세,
    # 대구 거주)', '오정우(회사원·33세)'): 나이·성별·가명 낱말이 하나 있으면 사는 곳·직업 같은 다른 칸이 섞여도 된다. 나이
    # 한도·기간('노인(65세 이상)', '(20~30세)')은 아니다(_person_desc 가 거른다)
    re.compile(rf"(?={_N3} ?\((?P<c>[^()]{{1,40}})\))"),
    # 이름 없이 나이·성별·사는 곳을 함께 든 사람('서울 강남구 거주 45세 남성'; '거주자'는 무리다)
    re.compile(r"(?<!\d)\d{1,3} ?세 ?(?:남|여)(?:성|자)?(?![가-힣])[^?]{0,15}?거주(?!자)|"
               r"거주(?!자)[^?]{0,15}?(?<!\d)\d{1,3} ?세 ?(?:남|여)(?:성|자)?(?![가-힣])"),
]
# 씨·님 앞에 와도 이름이 아닌 말(이 말로 끝나면 직함·친족·높임 명사다: '보건소장님', '부모님', '회원님'). 이름 + 직함('김철수
# 선생님')은 위 '이름 + 호칭 명사 + 님' 규칙이 잡는다
_TITLES = tuple("""
선생 교수 박사 석사 원장 소장 청장 과장 국장 부장 차장 팀장 실장 사장 회장 반장 이장 통장 계장 시장 의장 총장 학장 교장 단장
대장 선장 서장 처장 관장 센터장 대표 이사 감사 위원 의원 군수 지사 장관 차관 총리 대통령 의사 간호사 약사 기사 주무관 사무관
방역관 조사관 감독관 경찰관 소방관 변호사 판사 검사 기자 작가 감독 목사 전도사 신부 수녀 주임 대리 담당 담당자 관계자 책임자
보호자 환자 고객 회원 학부모 부모 어머 아버 할머 할아버 사모 아드 선배 후배 아가 아저 아주머 하느 임금 부처 마음 비타민
점장 동장 면장 읍장 기장 역장 조장 공장장 교사 강사 상담사 복지사 영양사 조리사 위생사 요양보호사 방사선사 임상병리사 물리치료사
회계사 세무사 법무사 노무사 미용사 조종사 기관사 항해사 행정관 서기관 검역관 수사관 교도관 외교관 치료사 보호사 조무사 조산사
안경사 관리사 관리자 운영자 사용자 이용자 신청자 참여자 참가자 대표자 작성자 응답자 방문자 여행자 구매자 소유자 가입자 접수자
이모 고모 숙모 제수 아주버 도련 서방 주인""".split())
# 높임말 없는 이름 자리(3음절)는 성(많이 쓰는 86개)으로 시작해야 한다. 드문 성의 이름은 놓친다
_SURNAMES = frozenset("김이박최정강조윤장임한오서신권황안송전홍유류고문양손배백허남심노하곽성차주우구민진나라지엄채원천방공현함변"
                      "염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예경봉")
# 이름 자리에 와도 이름이 아닌 3음절 말: 무리·자격·역할·친족, 곳, 문서·돈, 때. 조문 제목·병 이름·시도 이름의 낱말도 더한다(_known)
_NOT_NAME_WORDS = frozenset(
    "어린이 고령자 노약자 외국인 내국인 한국인 전국민 장애인 의료인 의료진 공무원 연구원 요양원 유치원 대상자 보호자 종사자 거주자 "
    "입국자 출국자 근로자 노동자 신고자 보균자 이용자 여행자 방문자 당사자 동거인 노숙인 신생아 영유아 청소년 무증상 유증상 고위험 "
    "주한미 육해공 하반기 어머니 어머님 선생님 고객님 여러분 고용주 고용인 임차인 임대인 민원인 신청인 신고인 진정인 이재민 이주민 정상인 구성원 "
    "조사원 유가족 유소년 임산부 임신부 경로당 노인정 양로원 주무관 도서관 박물관 심사관 천연두 지난주 이번주 금요일 인구수 이듬해 "
    "장려금 위로금 배상금 국고금 하여금 이상인 이하인 정해진 어려운 어두운 신고일 진단일 소독일 제조일 채취일 예정일 연월일 "
    "배우자 신고서 신고한 신청자 신청서 신청한 고시한 고지서 고유한 한정한 현재도 현재만 주민도 주민만 양육자 구매자 임직원 "
    "경영자 연고자 소비자 예술인 이야기".split())
# 이름 끝으로 (거의) 쓰지 않는 음절: 조사·어미('김철수가'의 가는 이름 자리 밖이다: '정부가'·'결과를'·'이번에'·'정한다'),
# 꾸밈꼴·줄기('지정된'·'신청할'·'지정받은'), 무리·곳·때 접미('고령층'·'방문객'·'연락처'·'보건소'·'서울시'·'구청장'·'공급량'),
# 외래어 끝('마스크'). 흔한 이름 끝(도·한·신·대·관·권·균·두·금·분·비·별·해·제·실: 이재도·이성한·김영관…)은 넣지 않고, 그
# 음절로 끝나는 말은 _STEMS·_NOT_NAME_WORDS 로 거른다
_NOT_NAME_END = frozenset("가는를을의에엔와과로께들된되던될할률법료적등소증장사시군읍면병생부급여고며게터즈염독달층내발핵객측족처"
                          "까년째쯤씩뿐밖님다야받히력량망크스트프드넷츠돼됐져졌했줘")
# 두 음절 아는 말(시도 이름, 통계·때 말, 법 문장의 하다 말 줄기, 친족·역할 말). 그 뒤에 조사·꾸밈꼴·접미(_STEM_END)가 붙은
# 3음절은 이름이 아니다('서울대'·'현황만'·'정확한'·'진단서'·'연령별'·'진료비'·'엄마도'). _STEM_END 에는 흔한
# 이름 끝(원·주·인·수·호·민·현·진·영·희·준·은…)을 넣지 않고, 줄기와 _STEM_END 로 흔한 이름이 되는 말('이상': 이상권·이상제,
# '주민': 주민서, '신고': 신고은, '최종': 최종한)은 줄기에 넣지 않는다(그런 말의 법 낱말은 _NOT_NAME_WORDS 에 둔다)
_STEMS = frozenset(SIDO) | frozenset("""
현황 추이 국내 국외 인구 전국 이번 지난 금년 전년 최근 기간 지역 연도 연령 권역 유형 구간 반기 기관 국가 오늘 어제
지금 이후 이전 최초 정부 한국 국민 고령 성인 여성 노인 소아 신규 기존 전체 인원 경로 명단 기록 정보 방역 백신 주거
주소 소재 방문 여행 유행 소견 구급 장례 장제 고용 임차 민원 소유 연구 전파 유전 지원 진단 진료 진찰 조사 소독 예방
명령 권고 조치 안내 지시 연락 이송 경찰 소방 민감 신뢰 정확 위중 위급 위험 경미 심각 안전 신속 정당 유사 정밀 엄격
원활 명확 신중 진정 공정 용이 최대 공포 경과 제외 설치 지정 위반 신설 임명 기피 위촉 구성 조력 제공 인용 방해 위탁
인정 은폐 위임 제출 전공 채취 변경 소집 지급 소지 기산 연장 선정 진행 공개 공고 이러 어떠 마땅 현저 유일 남편 엄마
오빠 이모 고모 조카 장모 손자 손녀 이웃 고객 기사 선생 우리 이들 여기 어디 이곳 이것 이때 전원 경우 서류 고의 공기
전화 연관 전문 전염 위해 하여 하거 하는 손님 선배 원장 소장 반장 이장""".split())
_STEM_END = frozenset("도만서나란한하지권외대역별비금실제관자표차해성")
_JOSA_FIRST = frozenset("이가은는도만까께랑하한에의")   # 조사의 첫 글자('김정은이'의 이: 끝의 은은 조사가 아니다)
# 두 음절 조사. 한 음절 말 + 이 조사('제3조까지'·'구에서')는 이름이 아니다
_JOSA2 = frozenset("에서 까지 에도 마다 부터 에게 한테 께서 처럼 보다 으로 에는 에만 조차 마저 밖에 하고 이랑".split())


class SqlError(Exception):
    """reason 코드를 실은 도구 실패. 오케스트레이터가 abstain 사유로 매핑한다."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


class QuerySpec(BaseModel):
    """검증된 질의 의도. 규칙 파서(orchestrator.Agents.nl_to_queryspec)가 채우고, 빌더가 SQL로 옮긴다."""

    disease: str | None = None          # 질병명 (정확 일치, 검증됨)
    grade: str | None = None            # 급수 01/02/03
    regions: list[str] = Field(default_factory=list)  # 시도. 빈=전국 한 줄
    year_from: int | None = None
    year_to: int | None = None
    agg: Literal["sum", "by_year", "by_region", "raw"] = "sum"


# ── 도메인 값 로딩 (검증용, DB에서 1회) ──────────────────────────────
def _domain(db: Path = DB) -> dict[str, set]:
    con = _connect(db)
    try:
        cur = con.cursor()
        return {
            "disease": {r[0] for r in cur.execute(f"SELECT DISTINCT disease FROM {TABLE}")},
            "region": {r[0] for r in cur.execute(f"SELECT DISTINCT region FROM {TABLE}")},
            "grade": {r[0] for r in cur.execute(f"SELECT DISTINCT grade FROM {TABLE}")},
        }
    except sqlite3.Error as e:   # 표가 없거나 SQLite 파일이 아닌 저장소: 서버 오류가 아니라 실행 실패 사유로 끝낸다
        raise SqlError("SQL_EXECUTION_FAILURE", f"화이트리스트 로드 실패: {e}") from e
    finally:
        con.close()


def _connect(db: Path = DB) -> sqlite3.Connection:
    """읽기전용 커넥션. 쓰기 시도는 OperationalError로 물리 차단된다."""
    if not db.exists():
        raise SqlError("SQL_EXECUTION_FAILURE", f"DB 없음: {db}")
    try:
        return sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)   # '#'·'?'·'%' 는 퍼센트 부호화
    except sqlite3.Error as e:   # 읽을 수 없는 파일 등
        raise SqlError("SQL_EXECUTION_FAILURE", f"DB 열기 실패: {e}") from e


# ── 검증 ────────────────────────────────────────────────────────────
def _norm(s: str) -> str:
    """NFKC(전각·호환 글자, 풀어 쓴 한글을 한 꼴로), 보이지 않는 서식 글자(Cf)·붙는 표시(Mn) 삭제, 공백 한 칸. 서식 글자를
    먼저 지워야 그 사이에 끼인 낱자도 한 음절로 합쳐진다."""
    s = unicodedata.normalize("NFKC", "".join(c for c in s if unicodedata.category(c) != "Cf"))
    return " ".join("".join(c for c in s if unicodedata.category(c) not in ("Cf", "Mn")).split())


def _mask(q: str, terms: tuple) -> str:
    """safe_terms·시도 이름 → ◇, 법의 환자 용어 → ◆. 두 음절 말은 앞에 한글이 없고 뒤가 조사나 환자·확진·감염·양성일 때만
    가린다. 표시 앞에만 빈칸을 둬 붙은 조사는 붙은 채 남는다('◆로부터'는 이름이 아니고 '◆ 홍길동'은 이름이다)."""
    for t in terms:
        if t in q:   # 대개는 질문에 없다
            q = (re.sub(rf"(?<![가-힣]){re.escape(t)}(?=(?:이|가|은|는|을|를|의|에|엔|와|과|도|로|으로|에서|에게|란|이란|만|"
                        rf"까지|부터)?(?![가-힣])|환자|확진|감염|양성)", " ◇", q) if len(t) <= 2 else q.replace(t, " ◇"))
    return " ".join(_LEGAL_PERSON_TERMS.sub(" ◆", q).split())


def _known(terms: tuple) -> frozenset:
    """이름 자리에 와도 이름이 아닌 말: _NOT_NAME_WORDS 와 safe_terms(병 이름·조문 제목)·시도 이름을 이루는 낱말(끝 조사를
    뗀 것도)."""
    words = {w for t in terms for w in re.findall(r"[가-힣]+", t)}
    return _NOT_NAME_WORDS | words | {re.sub(r"(?:의|에|을|를|이|가|은|는|과|와|에서|으로|로|도)$", "", w) for w in words}


def _is_name(w: str, nxt: str, known: frozenset) -> bool:
    """높임말 없는 이름 자리의 3음절 낱말 w(뒤 글자 nxt)가 사람 이름일 수 있나. 성으로 시작하고, 아는 말이 아니고, 이름
    끝으로 안 쓰는 음절로 끝나지 않고, 한 음절 말 + 두 음절 조사('구에서')나 두 음절 아는 말 + 조사·접미('서울대'·'현황만'·
    '정확한')가 아니어야 한다. 받침 뒤의 이·은은 조사로 본다('서울은'·'사람이'; 이름 끝의 '지은'·'하은'은 받침 없는 음절
    뒤에 온다). 다만 조사가 또 붙으면 이름의 끝이다('김정은이')."""
    if (w[0] not in _SURNAMES or w in known or w[-1] in _NOT_NAME_END or w[1:] in _JOSA2
            or (w[:2] in _STEMS and w[-1] in _STEM_END)):
        return False
    return not (w[-1] in "이은" and (ord(w[-2]) - 0xAC00) % 28 and nxt not in _JOSA_FIRST)


_AGE_SEX = re.compile(r"\d{1,3}세?|[남여男女](?:성|자)?|가명")   # 괄호 속 낱말 하나: 나이('45'·'45세')·성별·가명
_RANGE_WORD = re.compile(r"이상|이하|미만|초과|이후|이전|부터|까지|[~∼〜]")


def _person_desc(c: str) -> bool:
    """이름 뒤 괄호 속 c 가 사람 설명인가: 쉼표·빗금·가운뎃점(ᆞ 는 NFKC 를 거친 'ㆍ')으로 나눈 칸이 4개까지, 칸마다
    낱말이 1~3개이고, 낱말 하나가 나이·성별·가명이며, 나이 한도·기간 말이 없다."""
    if _RANGE_WORD.search(c):
        return False
    cells = [x.split() for x in re.split(r"[,/·・\u119e]", c)]
    return (len(cells) <= 4 and all(1 <= len(w) <= 3 for w in cells)
            and any(_AGE_SEX.fullmatch(t) for w in cells for t in w))


def _hit(m: re.Match, known: frozenset) -> bool:
    """규칙에 걸린 곳이 사람인가: 이름 자리는 _is_name, 씨·님 앞 한글 낱말은 직함·친족 명사로 끝나지 않으면. 나머지는 늘.
    괄호를 보는 규칙은 괄호 속이 사람 설명이어야 한다(_person_desc)."""
    if "c" in m.re.groupindex and not _person_desc(m["c"]):
        return False
    if "n" in m.re.groupindex:
        return _is_name(m["n"], m.string[m.end("n"):m.end("n") + 1], known)
    return not (m["h"] or "").endswith(_TITLES) if "h" in m.re.groupindex else True


def guard_pii(question: str, safe_terms=()) -> None:
    """개인 식별 질의면 PRIVACY_RESTRICTED(차례는 PII_PATTERNS 위 설명). 개인정보 게이트와 SQL 도구가 같은 safe_terms 로
    부른다(한쪽만 가리면 다른 쪽이 거절한다)."""
    q = _norm(question)
    terms = tuple(sorted({n for t in (*safe_terms, *_PLACES) if t and (n := _norm(t))},
                         key=lambda t: (-len(t), t)))   # 긴 말 먼저(해시 시드와 무관). 질문과 같은 꼴로 고쳐 비교한다
    masked, known = _mask(q, terms), _known(terms)
    if any(p.search(q) for p in _ID_PATTERNS) or any(_hit(m, known) for p in PII_PATTERNS for m in p.finditer(masked)):
        raise SqlError("PRIVACY_RESTRICTED", "개인 식별 질의는 처리하지 않는다")


def validate(spec: QuerySpec, domain: dict | None = None) -> QuerySpec:
    dom = domain or _domain()
    if spec.disease is not None and spec.disease not in dom["disease"]:
        raise SqlError("OUT_OF_SCHEMA", f"질병 '{spec.disease}' 없음")
    if spec.grade is not None and spec.grade not in dom["grade"]:
        raise SqlError("OUT_OF_SCHEMA", f"급수 '{spec.grade}' 없음")
    if len(spec.regions) > MAX_REGIONS:
        raise SqlError("OUT_OF_SCHEMA", f"지역 {len(spec.regions)}개 (최대 {MAX_REGIONS})")
    for r in spec.regions:
        if r not in dom["region"]:
            raise SqlError("OUT_OF_SCHEMA", f"지역 '{r}' 없음 (시도 단위만 지원)")
        if r in AGG_REGIONS:
            # 전국은 지역 미지정으로 표현한다. 시도 목록에 섞으면 sum이 이중집계된다.
            raise SqlError("OUT_OF_SCHEMA", f"'{r}'는 시도 목록에 넣을 수 없음 (집계행)")
    for y in (spec.year_from, spec.year_to):
        if y is not None and not (YEAR_MIN <= y <= YEAR_MAX):
            raise SqlError("OUT_OF_SCHEMA", f"연도 {y} 범위 밖 ({YEAR_MIN}~{YEAR_MAX})")
    if spec.agg not in AGG:
        raise SqlError("OUT_OF_SCHEMA", f"집계 '{spec.agg}' 미지원")
    return spec


# ── SQL 빌더 (값은 100% 바인딩, 구조는 화이트리스트) ──────────────────
def build(spec: QuerySpec) -> tuple[str, list]:
    where, params = [], []
    if spec.disease:
        where.append("disease = ?"); params.append(spec.disease)
    if spec.grade:
        where.append("grade = ?"); params.append(spec.grade)
    if spec.regions:
        where.append(f"region IN ({','.join('?' * len(spec.regions))})")
        params += spec.regions
    elif spec.agg != "by_region":
        # 지역 미지정 = 전국 한 줄. 시도합과 전국을 섞으면 이중집계.
        # by_region은 시도별로 쪼개는 게 목적이라 전국 필터를 붙이지 않는다(아래서 제외).
        where.append("region = ?"); params.append("전국")
    if spec.year_from is not None:
        where.append("year >= ?"); params.append(spec.year_from)
    if spec.year_to is not None:
        where.append("year <= ?"); params.append(spec.year_to)
    w = (" WHERE " + " AND ".join(where)) if where else ""

    # 수치 없음 표식(NO_FIGURE)은 건수가 아니므로 합에서 빼고(NULL), 뺀 칸 수를 no_figure 로 같은 행에 싣는다.
    # 모든 칸이 표식이면 cases 는 NULL 이다. 답할지는 오케스트레이터가 정한다(표식이 든 행이 있으면 거절한다)
    cols = f"SUM(NULLIF(cases, {NO_FIGURE})) AS cases, SUM(cases = {NO_FIGURE}) AS no_figure"
    if spec.agg == "sum":
        sql = f"SELECT {cols} FROM {TABLE}{w}"
    elif spec.agg == "by_year":
        sql = f"SELECT year, {cols} FROM {TABLE}{w} GROUP BY year ORDER BY year"
    elif spec.agg == "by_region":
        # by_region은 시도 비교가 목적이므로 전국 합계행과 미상을 빼고, 전남광주는 합이 0보다 클 때만 낸다
        skip = sorted(AGG_REGIONS | NON_SIDO - {"전남광주"})
        w2 = w + (" AND " if w else " WHERE ") + \
            f"region NOT IN ({','.join(repr(r) for r in skip)})"
        sql = (f"SELECT region, {cols} FROM {TABLE}{w2} GROUP BY region "
               f"HAVING region <> '전남광주' OR SUM(NULLIF(cases, {NO_FIGURE})) > 0 ORDER BY cases DESC")
    else:  # raw
        sql = (f"SELECT year, region, disease, NULLIF(cases, {NO_FIGURE}) AS cases FROM {TABLE}{w} "
               f"ORDER BY year, region LIMIT 500")
    return sql, params


def run(spec: QuerySpec, db: Path = DB) -> dict:
    """spec을 검증 후 실행. 결과 dict 반환. 실패는 SqlError로.

    validate를 여기서 다시 호출한다 — run이 단독 호출돼도 화이트리스트를 우회할 수 없게
    (defense-in-depth). answer()를 거치지 않는 내부 경로도 안전하다.
    """
    validate(spec, _domain(db))
    sql, params = build(spec)
    if not sql.lstrip().upper().startswith("SELECT") or ";" in sql:
        raise SqlError("SQL_EXECUTION_FAILURE", "비SELECT/다중문 차단")  # 방어적: 빌더가 보장하나 이중확인
    con = _connect(db)
    try:
        cur = con.cursor()
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    except sqlite3.Error as e:
        raise SqlError("SQL_EXECUTION_FAILURE", str(e)) from e
    finally:
        con.close()
    return {"sql": sql, "params": params, "rows": rows, "row_count": len(rows),
            "source_id": TABLE}


def answer(question: str, spec: QuerySpec, db: Path = DB, safe_terms=()) -> dict:
    """도구 진입점: PII 차단 → 검증 → 실행. 오케스트레이터가 호출한다(개인정보 게이트와 같은 safe_terms)."""
    guard_pii(question, safe_terms)
    validate(spec, _domain(db))
    return run(spec, db)


if __name__ == "__main__":
    # 보안 경계 자체 점검 — 축소 불가 영역이므로 여기만 제대로 검증한다
    dom = {"disease": {"수두"}, "region": {"서울", "전국"}, "grade": {"02"}}

    # 1) 정상 집계
    s = validate(QuerySpec(disease="수두", year_from=2021, year_to=2023, agg="by_year"), dom)
    sql, p = build(s)
    assert sql.startswith("SELECT year, SUM(NULLIF(cases, -1))") and "?" in sql
    assert "수두" in p and 2021 in p, "값은 바인딩으로 전달"

    # 2) SQL 인젝션 시도 → 값이 바인딩되어 무해 (문자열에 안 섞임)
    inj = build(QuerySpec(disease="수두'; DROP TABLE infectious_stats;--"))
    assert "DROP" not in inj[0], "인젝션 문자열이 SQL 본문에 없어야"
    assert inj[0].count("?") == len(inj[1]), "모든 값이 placeholder"

    # 3) 화이트리스트 밖 값 → OUT_OF_SCHEMA (결핵은 법엔 있으나 이 통계 범위 밖)
    dom2 = {"disease": {"수두"}, "region": {"서울", "부산", "전국", "미상"}, "grade": {"02"}}
    for bad in [QuerySpec(disease="코로나"), QuerySpec(disease="결핵"),
                QuerySpec(regions=["읍면동"]), QuerySpec(regions=["강남구"]),
                QuerySpec(year_from=2030), QuerySpec(grade="09"),
                QuerySpec(regions=["전국", "서울"]),      # 집계행+시도 혼합 → 이중집계 차단
                QuerySpec(regions=["전국"]),               # 집계행 단독도 금지
                QuerySpec(regions=["서울"] * 21)]:          # 폭주 방어
        try:
            validate(bad, dom2); assert False, f"통과하면 안 됨: {bad}"
        except SqlError as e:
            assert e.reason == "OUT_OF_SCHEMA", f"{bad} → {e.reason}"

    # 4) PII 질의 → PRIVACY_RESTRICTED (호칭 있는 것 + 없는 것)
    for q in ["김철수 씨의 감염 이력", "환자 이름과 주민등록번호", "이영희님의 진단",
              "김철수 확진 여부", "홍길동 감염 여부", "박영수가 양성인지"]:
        try:
            guard_pii(q); assert False, f"PII 통과: {q}"
        except SqlError as e:
            assert e.reason == "PRIVACY_RESTRICTED"

    # 병 이름·법의 환자 용어를 가려도 그 옆의 이름은 남고, 짧은 조문 제목('정의')은 이름 속에서 가리지 않는다. 신원 번호는
    # 여러 구분 기호·괄호 친 앞자리도 잡고, 이메일은 가리기 전 원문에서 찾는다('MERS@…')
    safe = ("수두", "결핵", "메르스", "MERS", "정의", "목적")
    for q in ["900101-1234567 확진됐나요", "9001011234567 조회", "010-1234-5678 번호 주인 감염 확인",
              "010 1234 5678 사용자 기록", "+82 10-1234-5678", "test@example.com 의 기록", "김철수(45세) 감염 이력",
              "김철수가 결핵에 걸렸는지 알려줘", "김철수 확진 여부 통계 말고 알려줘", "홍길동 주소 알려줘",
              "김철수 수두 확진 여부", "김철수 수두 환자 발생 건수", "김철수 코로나 감염 여부", "홍길동 확진 환자 정보 알려줘",
              "확진 환자 홍길동의 이동 경로", "수두 환자 홍길동 병원 기록", "홍길동 감염병환자 여부", "홍길동은 감염병환자인가",
              "이영희 의사환자 여부 알려줘", "홍길동 확진자 맞나요", "홍길동 환자 현황 알려줘", "김철수 씨 수술 기록 알려줘",
              "원장미 씨 진료 기록", "박사랑 씨 진료 기록", "정의선 씨 확진 여부", "김정의님 진료 기록", "홍 길 동 씨 확진 여부",
              "홍길동 군 수두 걸렸나요", "홍길동(남, 45) 감염 이력", "서울 강남구 거주 45세 남성 수두 확진자 신원",
              "900101–1234567 확진 여부", "900101_1234567 기록", "(010)1234-5678 감염 기록", "MERS@korea.kr 사용자 감염 기록",
              "김철수 이메일 알려줘",
              # 흔한 이름 끝(균·한·비·관), 씨·님 앞 2~6음절·로마자·한자·괄호(직함 목록 밖의 '…장'), 붙여 쓴 군·양
              "박상균 확진 여부", "2023년 이성한 수두 확진 환자 발생 건수", "김은비 홍역 환자 발생 건수", "김영관 씨 확진 여부",
              "김영장씨의 수두 기록", "알렉산드라씨 확진 여부", "John 씨 확진 여부", "金哲洙 씨 확진 여부", "김모(45)씨 확진 여부",
              "김철수군 진료 기록", "이영희양 진료 기록",
              # 조사 여럿·소유격, 받침 뒤 은 + 조사, 낱말 둘 건너기, '…하는' 바로 뒤 판정 말, 조사 뒤 환자 말(목적어가 아니면)
              "김철수도 확진됐나요", "김철수까지도 확진됐나요", "김철수께서 확진됐나요", "김철수의 수두 환자 기록", "김정은이 확진됐나요",
              "김철수 지난달 코로나 확진 여부", "김철수 2023년 서울 수두 환자 발생 건수", "김서하는 감염됐나요",
              "김철수는 수두 환자야?", "홍길동은 의사환자예요?", "김철수는 수두 환자입니까", "김철수는 확진자죠?",
              # 괄호 속 나이·성별, 이름 + 신원 낱말, 보이지 않는 글자·붙는 표시·풀어 쓴 한글·전각 숫자, 여권번호
              "홍길동(45) 진료 기록 알려줘", "홍길동(45·남) 동선 알려줘", "홍길동(여) 진료 기록", "홍길동(男, 45) 진료 기록",
              "홍길동 주소 공개 여부", "홍길동 개인정보처리 보고서", "김\u200b철수 확진 여부", "김\u0308철수 확진 여부", unicodedata.normalize("NFD", "김철수 확진 여부"),
              "０１０－１２３４－５６７８ 감염 기록", "M12345678 여권 소지자 감염 여부",
              # 괄호 속 나이·성별에 사는 곳·직업 칸이 섞인 사람 설명(칸 순서·구분 기호·띄어쓰기가 달라도)
              "한지민(41세, 대구 거주)의 수두 감염 기록 보여줘", "오정우(회사원·33세) 결핵 진료 내역",
              "강도윤(여·52세·부산) 결핵 이력", "임채원 (60세, 경남 거주) 홍역 이력 조회", "최민호(만 47세, 자영업) 감염 이력",
              "서지호(가명, 울산) 감염 이력"]:
        try:
            guard_pii(q, safe); assert False, f"PII 통과: {q}"
        except SqlError as e:
            assert e.reason == "PRIVACY_RESTRICTED"

    # 긴 질문도 선형 시간에 끝난다(숫자 뒤 긴 공백, '@' 없는 긴 영문, 한글 뒤 긴 영문: 예전 패턴은 길이의 제곱으로 느려졌다)
    import time
    t0 = time.perf_counter()
    for q in ["123456" + " " * 30000 + "x", "a" * 60000, "2023년 수두 발생 건수 " + "x" * 30000, "가나다 " * 15000,
              "김철수 ◇ " * 10000, "확진자 " * 15000, "김철수(" * 10000, "가" * 60000]:
        guard_pii(q, safe)
    assert time.perf_counter() - t0 < 1.0, f"긴 질문 {time.perf_counter() - t0:.1f}s"

    # 5) 정상 질의는 PII 게이트 통과(병 이름·조문 제목은 부르는 쪽이 safe_terms 로 준다). 시도·연도·범위 말, 법령 문장의
    #    주어('의사가'·'배우자가'), 나이 한도, 주소지·병의 이름, 호칭 명사(보건소장님·부모님)는 사람이 아니다
    title = "예방접종 대상자의 개인정보 등"   # 시행령 제21조의4 제목
    for q in ["2023년 수두 발생 건수", "2023년 수두 환자 발생 건수", "2023년 수두 환자는 몇 명인가", "감염병환자등의 신고 기준",
              "감염병의사환자란 무엇을 의미하나", "확진 환자의 격리 기간은", "의사 선생님이 신고해야 하나요",
              "수두 감염 여부 통계", f"{title} 조항을 설명해줘", "2016년 2017년 2018년 수두 발생 추이",
              "서울 수두 환자 현황", "2023년 서울엔 수두 환자가 몇 명이었나", "해외 유입 환자 현황", "충청북도 수두 확진자 수",
              "의사가 감염병 환자를 진단하면 누구에게 신고해야 하나", "의료기관에서 확진 판정을 받은 경우 신고 절차",
              "검사 결과가 양성 판정이면 신고해야 하나", "해외 감염 이력이 있는 경우 신고 절차", "노인(65세 이상) 폐렴구균 예방접종 대상",
              "65세 이상 국내 거주 외국인의 예방접종 비용", "확진자 동선을 공개할 때 이름도 공개하나요", "주한미군 군의관은 누구에게 신고하나", "감염병 신고는 이메일로 할 수 있나", "제1급감염병의 이름을 모두 알려줘",
              "주소지 관할 보건소에 신고해야 하나", "격리 중인 환자의 외출 제한", "보건소장님께 신고해야 하나요",
              "어린이가 수두에 걸렸는지 확인하는 방법", "코로나 확진자 현황", "2017년부터 2019년까지 1017 1234 5678",
              "서울은 수두 확진자가 몇 명인가", "선천성 매독 환자 현황", "고령자 확진자 수",
              "지정하는 의료기관에서 감염됐는지 확인하는 절차",
              # 시도 이름 + 조사·정식 이름, 통계 말 + 조사, 환자 말 뒤의 문서·장소 낱말(조사도 기록 말도 없으면 이름으로 안 본다)
              "2023년 서울만 수두 환자 발생 건수", "2023년 서울서 수두 확진자 통계", "2023년 경상북도 수두 확진자 통계",
              "2023년 수두 환자 추이만 보여줘", "2023년 수두 확진자 현황만 알려줘", "국내외 수두 확진자 발생 건수",
              "감염병환자 신고서 제출 기한", "확진자 주거지 소독 의무", "확진자 주소지 관할 보건소에 신고해야 하나",
              "확진자 지원책 마련 근거", "경로당 어르신 독감 예방접종 비용 지원", "이번주 확진자 격리 기간",
              # 법령 문장의 역할 명사·꾸밈꼴(…한·…되는·…하는), 목적어인 환자 말, 한 음절 말 + 두 음절 조사, 친족 말 + 조사
              "배우자가 확진 판정을 받으면 격리해야 하나", "여행객이 확진 판정을 받으면 격리 비용은 누가 부담하나",
              "유전자 검사에서 양성 판정을 받으면 신고해야 하나", "지정되는 의료기관에서 확진 판정을 받은 경우",
              "지정한 의료기관에서 확진 판정을 받은 경우", "정확한 확진 여부 판단 기준", "추적하는 보건소에서 확진 판정을 받으면",
              "한의원이 감염병 환자를 진료하면 신고해야 하나", "65세 여성 거주자 예방접종 지원",
              "공무원으로 하여금 감염병의심자에게 조치를 하게 할 수 있나", "이 조에서 확진 판정을 받은 사람이란", "엄마도 확진됐나요",
              "장기요양 기관 확진자 현황",
              # 휴대전화 앞 0, 직함·친족 명사 + 님, 신원 낱말을 모으는지·지우는지 묻는 법 질문
              "코로나19 2020 2021년 확진자 수", "부모님이 확진 판정을 받으면 자녀도 격리하나요", "어머님이 감염병 환자인 경우 신고",
              "회원님 개인 방역 수칙", "선생님이 확진 판정을 받으면 학교는 어떻게 하나",
              "역학조사에서 수집하는 정보에 주소가 포함되나", "확진자 개인정보 파기 기간",
              # 괄호 속 나이 한도·기간·대상 목록, 낱말 일부만 나이·성별 꼴인 말('여름철'·'2회')은 사람 설명이 아니다('어르신'은
              # 이름 자리 규칙을 통과하는 3음절 말이다). 괄호 앞 말이 이름 자리 규칙에 안 걸리면('고령자') 괄호 속이 사람 설명 꼴이어도 지나간다
              "어르신(65세 이상) 인플루엔자 무료 예방접종", "어르신(65세 되는 해 기준) 대상포진 접종 지원",
              "어르신(65세, 장애인, 기초수급자, 국가유공자, 한부모) 접종 지원", "영유아(0~6세) 예방접종 지원",
              "요즘 수두 이야기가 많아요. 2023년 서울 수두 환자는 몇 명인가요", "개인정보처리 보고서는 언제까지 공개해야 하나요",
              "결핵(제2급) 신고 기준", "어르신(여름철) 식중독 예방 수칙", "어르신(2회) 접종 일정", "고령자(70세, 기저질환) 접종 권고"]:
        guard_pii(q, safe + (title, "매독", "풍진(선천성)"))
    try:   # 위 제목 질문이 지나가는 것은 제목을 가린 덕이다(주지 않으면 '개인정보'로 거절)
        guard_pii(f"{title} 조항을 설명해줘", safe); assert False, "제목을 가리지 않았는데 통과"
    except SqlError as e:
        assert e.reason == "PRIVACY_RESTRICTED"

    # 저장소 경로에 '#'·'%' 가 있어도 그 파일을 읽기전용으로 연다('file:{경로}?mode=ro' 는 '#' 에서 끊겨 빈 파일을 만들었다)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        st = Path(d) / "a#b%20c" / "k.db"
        st.parent.mkdir()
        c = sqlite3.connect(st)
        c.execute(f"CREATE TABLE {TABLE} (year INT, grade TEXT, disease_code TEXT, disease TEXT, region TEXT, cases INT)")
        c.execute(f"INSERT INTO {TABLE} VALUES (2023, '02', 'X', '수두', '전국', 1)")
        c.commit()
        c.close()
        assert _domain(st)["disease"] == {"수두"} and os.listdir(d) == ["a#b%20c"], os.listdir(d)

    # 6) 빌더는 SELECT만 생성
    for agg in AGG:
        sql, _ = build(QuerySpec(disease="수두", agg=agg))
        assert sql.lstrip().upper().startswith("SELECT") and ";" not in sql

    # 7) 읽을 수 없는 저장소는 sqlite 예외가 아니라 SQL_EXECUTION_FAILURE 로 끝난다(API 가 500 을 내지 않게)
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        other = Path(d) / "other.db"   # 통계 표가 없는 저장소
        c = sqlite3.connect(other)
        c.execute("CREATE TABLE t (x)")
        c.commit()
        c.close()
        junk = Path(d) / "junk.db"   # SQLite 파일이 아님
        junk.write_bytes(b"not a database" * 100)
        bad = [other, junk]
        locked = Path(d) / "locked.db"   # 읽을 수 없는 파일 (root 는 권한과 무관하게 읽는다)
        if os.geteuid():
            locked.write_bytes(other.read_bytes())
            locked.chmod(0)
            bad.append(locked)
        for db in bad:
            for call in (lambda: answer("2023년 수두 발생 건수", QuerySpec(disease="수두"), db),
                         lambda: run(QuerySpec(disease="수두"), db)):
                try:
                    call(); assert False, f"통과하면 안 됨: {db.name}"
                except SqlError as e:
                    assert e.reason == "SQL_EXECUTION_FAILURE", f"{db.name} → {e.reason}"
        if os.geteuid():
            locked.chmod(0o644)

        # 8) 수치 없음 표식(-1)은 합에 넣지 않고 칸 수를 알린다. 0 은 건수다. 전남광주는 합이 0보다 클 때만 시도별 행이 된다
        st = Path(d) / "s.db"
        c = sqlite3.connect(st)
        c.execute(f"CREATE TABLE {TABLE} (year INT, grade TEXT, disease_code TEXT, disease TEXT, region TEXT, cases INT)")
        rows = [(2016, "03", "X", "가병", "전국", -1), (2017, "03", "X", "가병", "전국", 5), (2018, "03", "X", "가병", "전국", 0),
                (2017, "03", "X", "가병", "서울", 3), (2017, "03", "X", "가병", "전남광주", 0),
                (2026, "03", "X", "가병", "서울", 1), (2026, "03", "X", "가병", "전남광주", 2), (2016, "03", "X", "가병", "서울", -1)]
        c.executemany(f"INSERT INTO {TABLE} VALUES (?,?,?,?,?,?)", rows)
        c.commit()
        c.close()
        q = lambda **kw: run(QuerySpec(disease="가병", **kw), st)["rows"]
        assert q(year_from=2016, year_to=2017) == [{"cases": 5, "no_figure": 1}], q(year_from=2016, year_to=2017)
        assert q(year_from=2016, year_to=2016) == [{"cases": None, "no_figure": 1}]
        assert q(year_from=2018, year_to=2018) == [{"cases": 0, "no_figure": 0}], "0 은 건수다"
        assert [r["region"] for r in q(year_from=2017, year_to=2017, agg="by_region")] == ["서울"], "0 인 전남광주는 행이 아니다"
        assert sorted(r["region"] for r in q(year_from=2026, year_to=2026, agg="by_region")) == ["서울", "전남광주"]

    print("sql.py 보안 경계 자체 점검 OK")
