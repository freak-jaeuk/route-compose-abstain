"""법제처 국가법령정보 API로 감염병예방법 3종(법·시행령·시행규칙)을 받는다.

법령 원문은 재배포 대신 이 스크립트로 재현한다(출처: 법제처, 공공누리).
공개 저장소에서는 OC=test 대신 정식 OC 키를 환경변수로 준다.

MST(법령일련번호)는 lawSearch로 확인한 현행 기준:
  법     280445  |  시행령 285787  |  시행규칙 282387

용례:  LAW_OC=<정식키> python scripts/fetch_law.py [--force]   (미설정 시 test)
출력:  data/law/{idc_law,idc_enforce,idc_rule}.json

이 파일들은 git 이 무시해 되살릴 수 없으므로 덮어쓰기 전에 확인한다: 세 법령을 모두 받고, 각각 법령명이 맞고 조문단위가
비지 않은 목록이며 조문 수가 지금 파일과 10% 넘게 다르지 않을 때만(--force 면 조문 수는 보지 않는다) 바꾼다. 하나라도
어긋나면 아무것도 바꾸지 않고 멈춘다. 지금 파일은 <이름>_v<N>.json 으로 남기고, 새 파일은 임시 파일에 쓴 뒤 바꿔 넣는다.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import time
import urllib.request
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
    got = (d["법령"].get("기본정보") or {}).get("법령명_한글") if isinstance(d["법령"], dict) else None
    if got != NAMES[name]:
        return f"법령명이 {got!r} 다(기대: {NAMES[name]!r})"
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
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, dst)
        print(f"{name}: 조문단위 {n_articles(d)} → {dst}" + (f" (이전 파일: {bak.name})" if bak else ""))
    print("출처: 법제처 국가법령정보 (공공누리). 재배포 시 출처 표기 필수.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--force", action="store_true", help="조문 수가 10%% 넘게 바뀌어도 바꾼다")
    main(ap.parse_args().force)
