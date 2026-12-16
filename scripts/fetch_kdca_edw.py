"""질병관리청 감염병포털 전수감시 지역별 발생통계 수집 — EDW(현행) 뷰.

fetch_kdca.py 가 쓰던 selectSimpleAreaStats*Ajax.do 는 구 뷰다. 2015~2023 의 전국 값은 EDW 와
완전히 같지만(시도 칸은 라벨이 어긋나 상당수가 다르다: 2023 수두 구 뷰 충북 7505 = EDW 경기 7505),
2024 는 부분집계이고 2025·2026 은 전 질병이 0 이다. 즉 그 0 은
출처의 의미가 아니라 잘린 뷰를 읽은 결과다. 현행 뷰는 rginEDW.do 가 쓰는
selectBassAreaStatsListEDWAjax.do 이고, 한 번 호출로 전국+17시도+전남광주+미상 20행을
모두 준다. 구 뷰의 chart/list 2회 호출과 '기타' 파생이 필요 없다.

'-' 는 신고·보고 대상 아님으로 보존한다. '-1' 은 포털이 직접 내보내는 값이며 한 조합의
20행 전부가 동시에 -1 이다(카운트와 섞이지 않는다).

서버 예의: 요청 간 delay(기본 1.0초), 순차. 재실행 시 이미 받은 (질병,연도)는 건너뛴다.

출력: data/raw/kdca_infectious_region_edw.csv
  컬럼: year, grade, disease_code, disease, region, cases

용례:
  python scripts/fetch_kdca_edw.py                # 2015~2026 전량 (816건, 약 15분)
  python scripts/fetch_kdca_edw.py --years 2025
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/kdca_infectious_region_edw.csv"
CODE_GRADE = ROOT / "data/raw/code_grade.json"

BASE = "https://dportal.kdca.go.kr/pot/is"
LIST_EP = f"{BASE}/selectBassAreaStatsListEDWAjax.do"
RGIN = f"{BASE}/rginEDW.do"
FIELDS = ["year", "grade", "disease_code", "disease", "region", "cases"]


def _opener() -> urllib.request.OpenerDirector:
    from http.cookiejar import CookieJar

    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
    op.addheaders = [
        ("User-Agent", "Mozilla/5.0 (research; contact via repo)"),
        ("X-Requested-With", "XMLHttpRequest"),
        ("Referer", RGIN),
    ]
    op.open(RGIN, timeout=30).read()  # 세션 쿠키
    return op


def _post(op, params: dict, retries: int = 3) -> dict:
    body = urllib.parse.urlencode(params).encode()
    last = None
    for attempt in range(retries):
        try:
            with op.open(urllib.request.Request(LIST_EP, data=body), timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001 - 네트워크는 재시도
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"POST 실패 {params}: {last}")


def _norm(v) -> str:
    """'1,141' -> '1141', '-' 는 보존, 빈 값은 빈 문자열."""
    if v is None:
        return ""
    s = str(v).strip().replace(",", "")
    if s in ("-", ""):
        return "-"
    return str(int(float(s)))


def fetch_one(op, code: str, grade: str, name: str, year: int) -> list[dict]:
    j = _post(op, {"frmNm": "areaYearFrm", "searchType": "1",
                   "icdgrpCd": grade, "icdCd": code,
                   "startDt": str(year), "endDt": str(year)})
    data = (j.get("value") or {}).get("data") or []
    rows = [{"year": year, "grade": grade, "disease_code": code, "disease": name,
             "region": r.get("TITLE", ""), "cases": _norm(r.get("DATAARRTXT"))}
            for r in data if r.get("TITLE")]
    # 정합성: 전국 == 시도합. 센티널(-1) 조합은 합 개념이 없으므로 건너뛴다.
    by = {r["region"]: r["cases"] for r in rows}
    if by.get("전국", "-") not in ("-", "") and int(by["전국"]) >= 0:
        s = sum(int(c) for reg, c in by.items() if reg != "전국" and c not in ("-", ""))
        if s != int(by["전국"]):
            print(f"  ! 합 불일치 {name} {year}: 전국 {by['전국']} != 시도합 {s}", file=sys.stderr)
    return rows


def done_keys() -> set:
    if not OUT.exists():
        return set()
    with OUT.open(encoding="utf-8") as f:
        return {(r["disease_code"], r["year"]) for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2015, 2027)))
    ap.add_argument("--delay", type=float, default=1.0, help="요청 간 초 (서버 예의)")
    args = ap.parse_args()

    codes = json.loads(CODE_GRADE.read_text(encoding="utf-8"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys()
    todo = [(c, v, y) for c, v in codes.items() for y in args.years
            if (c, str(y)) not in done]
    print(f"수집 대상 {len(todo)}건 (질병 {len(codes)} × 연도 {len(args.years)}, 이미 {len(done)}건)")
    if not todo:
        print("모두 수집됨.")
        return

    op = _opener()
    write_header = not OUT.exists()
    ok = 0
    with OUT.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        for i, (code, v, year) in enumerate(todo, 1):
            try:
                rows = fetch_one(op, code, v["grade"], v["name"], year)
                w.writerows(rows)
                f.flush()
                ok += 1
                if i % 50 == 0 or i == len(todo):
                    print(f"  [{i}/{len(todo)}] {v['name']} {year} → {len(rows)}행 (누적 {ok})", flush=True)
            except Exception as e:  # noqa: BLE001 - 한 건 실패가 전체를 막지 않는다
                print(f"  ! 실패 {v['name']} {year}: {e}", file=sys.stderr)
            time.sleep(args.delay)
    print(f"완료: {ok}/{len(todo)}건 → {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
