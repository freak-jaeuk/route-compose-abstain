"""법제처 국가법령정보 API로 감염병예방법 3종(법·시행령·시행규칙)을 받는다.

법령 원문은 재배포 대신 이 스크립트로 재현한다(출처: 법제처, 공공누리).
공개 저장소에서는 OC=test 대신 정식 OC 키를 환경변수로 준다.

MST(법령일련번호)는 lawSearch로 확인한 현행 기준:
  법     280445  |  시행령 285787  |  시행규칙 282387

용례:  LAW_OC=<정식키> python scripts/fetch_law.py [--force]   (미설정 시 test)
       python scripts/fetch_law.py --selftest                 (받지 않고 확인 규칙만 시험)
출력:  data/law/{idc_law,idc_enforce,idc_rule}.json   (받은 날은 각 파일의 "받은 날" 칸)

이 파일들은 git 이 무시해 되살릴 수 없으므로 덮어쓰기 전에 확인한다: 세 법령을 모두 받고, 각각 법령ID·법령명이 맞고 시행일자가
날짜이고 조문단위가 비지 않은 목록이며 조문 수가 지금 파일과 10% 넘게 다르지 않을 때만(--force 면 조문 수는 보지 않는다) 바꾼다.
하나라도 어긋나면 아무것도 바꾸지 않고 멈춘다. 지금 파일은 <이름>_v<N>.json 으로 남기고, 새 파일은 임시 파일에 쓴 뒤 바꿔 넣는다.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import tempfile
import time
import urllib.request
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/law"
OC = os.environ.get("LAW_OC", "test")   # 공개 전 정식 키로 교체
BASE = "https://www.law.go.kr/DRF/lawService.do"

TARGETS = {
    "idc_law": 280445,       # 감염병의 예방 및 관리에 관한 법률
    "idc_enforce": 285787,   # 시행령
    "idc_rule": 282387,      # 시행규칙
}
NAMES = {"idc_law": "감염병의 예방 및 관리에 관한 법률", "idc_enforce": "감염병의 예방 및 관리에 관한 법률 시행령",
         "idc_rule": "감염병의 예방 및 관리에 관한 법률 시행규칙"}   # 응답의 기본정보.법령명_한글
IDS = {"idc_law": "001792", "idc_enforce": "004750", "idc_rule": "008083"}   # 기본정보.법령ID: 개정되어도 바뀌지 않는다


def fetch(mst: int) -> dict:
    url = f"{BASE}?OC={OC}&target=law&MST={mst}&type=JSON"
    req = urllib.request.Request(url, headers={"User-Agent": "research (repo)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def n_articles(d) -> int | None:
    """응답의 조문단위 수. 법령 응답 꼴이 아니면 None."""
    try:
        arts = d["법령"]["조문"]["조문단위"]
    except (KeyError, TypeError):
        return None
    return len(arts) if isinstance(arts, list) else None


def check(name: str, d, force: bool) -> str | None:
    """받은 응답을 쓰면 안 되는 이유. 써도 되면 None."""
    n = n_articles(d)
    if not n:
        return f"조문단위가 없거나 빈 응답이다(오류 응답일 수 있다): {str(d)[:120]}"
    info = d["법령"].get("기본정보") or {}
    for key, want in (("법령ID", IDS[name]), ("법령명_한글", NAMES[name])):
        if info.get(key) != want:
            return f"{key} 가 {info.get(key)!r} 다(기대: {want!r})"
    try:   # 답과 함께 보이는 시행일이 여기서 나온다
        datetime.strptime(info.get("시행일자") or "", "%Y%m%d")
    except (TypeError, ValueError):
        return f"시행일자가 {info.get('시행일자')!r} 다(기대: 20260624 같은 날짜)"
    old = OUT / f"{name}.json"
    if old.exists() and not force:
        old_n = n_articles(json.loads(old.read_text(encoding="utf-8")))
        if old_n and abs(n - old_n) > 0.1 * old_n:
            return f"조문 수가 {old_n} → {n} 로 10% 넘게 바뀌었다(잘린 응답일 수 있다; 맞으면 --force)"
    return None


def main(force: bool = False) -> None:
    got = {}
    for name, mst in TARGETS.items():   # 셋 다 받아 확인한 뒤에 바꾼다: 하나만 바뀌면 시점이 다른 법령이 섞인다
        got[name] = fetch(mst)
        why = check(name, got[name], force)
        if why:
            raise SystemExit(f"{name}: {why} — data/law 의 파일은 하나도 바꾸지 않았다")
        time.sleep(1.0)   # 서버 예의
    OUT.mkdir(parents=True, exist_ok=True)
    for name, d in got.items():
        dst, bak = OUT / f"{name}.json", None
        if dst.exists():
            bak = next(OUT / f"{name}_v{i}.json" for i in itertools.count(1) if not (OUT / f"{name}_v{i}.json").exists())
            shutil.copy2(dst, bak)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_text(json.dumps(d | {"받은 날": date.today().isoformat()}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, dst)
        print(f"{name}: 조문단위 {n_articles(d)} → {dst}" + (f" (이전 파일: {bak.name})" if bak else ""))
    print("출처: 법제처 국가법령정보 (공공누리). 재배포 시 출처 표기 필수.")


def selftest() -> None:
    """망 없이: 맞는 응답만 받아들이고, 하나라도 어긋나면 파일을 하나도 바꾸지 않는다."""
    global OUT, fetch
    def reply(name, n=10, **info):
        return {"법령": {"조문": {"조문단위": [{}] * n}, "기본정보": {"법령ID": IDS[name], "법령명_한글": NAMES[name], "시행일자": "20260624"} | info}}
    with tempfile.TemporaryDirectory() as d:
        OUT = Path(d)
        for info, word in (({}, None), ({"법령ID": "000001"}, "법령ID"), ({"법령명_한글": "검역법"}, "법령명"), ({"시행일자": "2026-6-24"}, "시행일자"), ({"시행일자": None}, "시행일자"), ({"시행일자": "20261340"}, "시행일자")):
            why = check("idc_law", reply("idc_law", **info), False)
            assert (word in why) if word else why is None, (info, why)
        assert check("idc_law", {"법령": {"조문": {"조문단위": []}}}, False) and check("idc_law", {"오류": "인증"}, False)
        time.sleep = lambda s: None
        fetch = lambda mst: reply(next(k for k, v in TARGETS.items() if v == mst))
        main()
        first = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in OUT.iterdir()}
        assert set(first) == {f"{k}.json" for k in TARGETS} and all(x["받은 날"] == date.today().isoformat() for x in first.values()), first
        fetch = lambda mst: reply(next(k for k, v in TARGETS.items() if v == mst), n=5 if mst == TARGETS["idc_rule"] else 10)
        try:
            main(); assert False, "잘린 응답으로 파일을 바꿨다"
        except SystemExit:
            assert {p.name for p in OUT.iterdir()} == set(first)
        main(force=True)
        assert (OUT / "idc_rule_v1.json").exists() and len(list(OUT.iterdir())) == 6
    print("fetch_law.py self-check OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--force", action="store_true", help="조문 수가 10%% 넘게 바뀌어도 바꾼다")
    ap.add_argument("--selftest", action="store_true", help="받지 않고 확인 규칙만 시험한다")
    args = ap.parse_args()
    selftest() if args.selftest else main(args.force)
