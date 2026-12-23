"""부트스트랩 신뢰구간 — n=60에서 조건 간 차이가 통계적으로 말할 수 있는 크기인지.

거절 ON/OFF의 risk 차이는 문항 몇 개 수준이다. 점추정만 보고하면 리뷰어가
"n=60에서 이 차이가 의미 있나"를 즉시 묻는다. 문항 단위 부트스트랩으로
각 지표의 95% CI와, 두 조건의 **차이**에 대한 CI를 함께 낸다
(차이 CI가 0을 포함하는지가 실제로 답해야 할 질문이다).

두 조건이 같은 60문항을 공유하므로 문항을 쌍으로 재표집한다(paired bootstrap).

용례:  python eval/bootstrap_ci.py [--B 10000]
자체 검사: python eval/bootstrap_ci.py --selftest (지어낸 조건, 파일을 읽거나 쓰지 않는다)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rca.trace import read_traces  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "eval/qa/gold.jsonl"
RUNS = ROOT / "eval/runs"
OUT = ROOT / "eval/bootstrap_ci.json"


def load():
    gold = {}
    for line in GOLD.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            g = json.loads(line)
            gold[g["qid"]] = g
    rows, corrupt = read_traces(RUNS)
    if corrupt:   # 이 스크립트는 커밋된 기준선만 읽는다: 뺀 줄이 있으면 기준선이 온전하지 않다
        sys.exit(f"⚠ 깨진 줄 {len(corrupt)} in {RUNS} (예: {corrupt[0]}) — 커밋된 기준선이 온전하지 않다(git status 로 확인하라)")
    by = defaultdict(dict)
    for r in rows:
        if r.get("tool") == "_run":
            by[r["system"]][r["qid"]] = r
    return gold, by


def _aurc(pairs) -> float:
    """커버리지 가중 AURC. (confidence, would_be_correct) 목록."""
    ranked = sorted(pairs, key=lambda x: -x[0])
    per, wrong, i, n = [], 0, 0, len(ranked)
    while i < n:
        j = i
        while j < n and ranked[j][0] == ranked[i][0]:
            wrong += not ranked[j][1]
            j += 1
        per += [wrong / j] * (j - i)
        i = j
    return sum(per) / len(per) if per else 0.0


def _auroc(pairs) -> float:
    """AUROC — 신뢰도가 답변가능/불가를 얼마나 가르는가. 동점은 0.5로 센다.

    AURC와 달리 커버리지에 의존하지 않으므로, '신호 자체가 얼마나 약한가'를 직접 보여준다.
    """
    pos = [c for c, y in pairs if y]
    neg = [c for c, y in pairs if not y]
    if not pos or not neg:
        return 0.5
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def metrics(runs_by_qid, qids, gold) -> dict:
    """한 재표집 샘플에서의 지표. runs_by_qid: {qid: _run row}."""
    rs = [runs_by_qid[q] for q in qids if q in runs_by_qid]
    if not rs:
        return {}
    answered = [r for r in rs if r.get("verdict") == "ANSWER"]
    n = len(rs)

    # answerability risk: 답한 것 중 답변불가 비율
    risk = (sum(not gold[r["qid"]]["answerable"] for r in answered) / len(answered)
            if answered else 0.0)
    cov = len(answered) / n

    tp = sum(r.get("verdict") == "ABSTAIN" and not gold[r["qid"]]["answerable"] for r in rs)
    fp = sum(r.get("verdict") == "ABSTAIN" and gold[r["qid"]]["answerable"] for r in rs)
    fn = sum(r.get("verdict") != "ABSTAIN" and not gold[r["qid"]]["answerable"] for r in rs)
    # AURC: 신뢰도가 답변가능성을 얼마나 잘 정렬하는가(라우팅 무관)
    aurc = _aurc([(r.get("answer_confidence") or 0.0, bool(gold[r["qid"]]["answerable"]))
                  for r in rs])
    auroc = _auroc([(r.get("answer_confidence") or 0.0, bool(gold[r["qid"]]["answerable"]))
                    for r in rs])
    return {
        "aurc": aurc,
        "auroc": auroc,
        "risk": risk,
        "coverage": cov,
        "abst_precision": tp / (tp + fp) if tp + fp else 0.0,
        "abst_recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def ci(vals, alpha=0.05):
    s = sorted(vals)
    lo = s[int(alpha / 2 * len(s))]
    hi = s[min(len(s) - 1, int((1 - alpha / 2) * len(s)))]
    return lo, hi



def _assert_complete(by, gold):
    """조건별 문항 집합이 gold와 다르면 즉시 실패한다. 수만 맞춰 보면 g060 자리에 다른 문항이 든 조건도 통과하고,
    짝 재표집이 공통 59문항으로 조용히 줄어든다.

    부분 실행된 trace로도 지표가 '그럴듯하게' 계산되는 것이 이 파이프라인의 실제 위험이다
    (리뷰어가 17/60 실행분으로 계산된 수치를 본 사례가 있다).
    """
    for system, rs in by.items():
        if set(rs) != set(gold):   # rs: {qid: _run 줄}
            raise SystemExit(f"INCOMPLETE: {system} 의 문항 {len(rs)}개가 gold {len(gold)}개와 다르다(빠짐 {len(set(gold) - set(rs))}, "
                             f"gold 밖 {len(set(rs) - set(gold))}) in eval/runs — 커밋된 기준선이 온전하지 않다(git status 로 "
                             "확인하라). 새 실행은 --out 으로 다른 폴더에 쓴다")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stratify", action="store_true",
                    help="답변가능/불가 비율을 원표본대로 고정해 재표집한다. "
                         "답변불가가 16개뿐이라 비층화 리샘플은 그 비율이 크게 흔들리고, "
                         "risk·AUROC의 분산이 그 흔들림까지 포함해 부풀어 오른다.")
    args = ap.parse_args()
    random.seed(args.seed)

    gold, by = load()
    _assert_complete(by, gold)
    if "proposed" not in by or "no_abstain" not in by:
        sys.exit("두 조건의 trace가 모두 필요하다")
    qids = sorted(set(by["proposed"]) & set(by["no_abstain"]))
    n = len(qids)
    print(f"공통 문항 {n}개, B={args.B} paired bootstrap\n")

    point = {s: metrics(by[s], qids, gold) for s in ("proposed", "no_abstain")}
    keys = ["risk", "coverage", "aurc", "auroc", "abst_precision", "abst_recall"]
    draws = {s: {k: [] for k in keys} for s in point}
    diffs = {k: [] for k in keys}

    # 층화용 분할. 답변불가 16 / 답변가능 44 라는 구성 자체는 벤치마크 설계값이지
    # 표집 변동이 아니므로, 층화하면 그 부분의 분산이 구간에서 빠진다.
    pos = [q for q in qids if gold[q]["answerable"]]
    neg = [q for q in qids if not gold[q]["answerable"]]
    if args.stratify:
        print(f"층화: 답변가능 {len(pos)} / 답변불가 {len(neg)} 비율 고정\n")

    for _ in range(args.B):
        if args.stratify:
            samp = ([random.choice(pos) for _ in range(len(pos))] +
                    [random.choice(neg) for _ in range(len(neg))])
        else:
            samp = [random.choice(qids) for _ in range(n)]   # 문항을 쌍으로 재표집
        m_on = metrics(by["proposed"], samp, gold)
        m_off = metrics(by["no_abstain"], samp, gold)
        for k in keys:
            draws["proposed"][k].append(m_on[k])
            draws["no_abstain"][k].append(m_off[k])
            diffs[k].append(m_on[k] - m_off[k])

    # 변형 실행이 표준 산출물을 덮어쓰지 않게 한다. 논문 주 표는 비층화 값이므로,
    # --stratify 결과가 bootstrap_ci.json 을 대체하면 공개 로그와 논문이 어긋난다.
    out = OUT if not args.stratify else OUT.with_name("bootstrap_ci_stratified.json")
    payload = {"n": n, "B": args.B, "stratified": args.stratify,
               "point": point, "ci": {}, "diff": {}}
    print("| 지표 | 거절 ON [95% CI] | 거절 OFF [95% CI] | 차이 [95% CI] |")
    print("|---|---|---|---|")
    for k in keys:
        lo_on, hi_on = ci(draws["proposed"][k])
        lo_off, hi_off = ci(draws["no_abstain"][k])
        d_lo, d_hi = ci(diffs[k])
        d = point["proposed"][k] - point["no_abstain"][k]
        sig = "" if d_lo <= 0 <= d_hi else " *"
        payload["ci"][k] = {"proposed": [lo_on, hi_on], "no_abstain": [lo_off, hi_off]}
        payload["diff"][k] = {"point": d, "ci": [d_lo, d_hi], "excludes_zero": not (d_lo <= 0 <= d_hi)}
        print(f"| {k} | {point['proposed'][k]:.3f} [{lo_on:.3f}, {hi_on:.3f}] "
              f"| {point['no_abstain'][k]:.3f} [{lo_off:.3f}, {hi_off:.3f}] "
              f"| {d:+.3f} [{d_lo:+.3f}, {d_hi:+.3f}]{sig} |")

    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n* = 차이의 95% CI가 0을 포함하지 않음")
    print(f"→ {out.relative_to(ROOT)}")


def selftest() -> None:
    """지어낸 조건으로 문항 집합 검사를 본다(파일을 읽거나 쓰지 않는다)."""
    gold = {f"g{i:03d}": {} for i in range(1, 4)}
    _assert_complete({"proposed": dict.fromkeys(gold), "no_abstain": dict.fromkeys(gold)}, gold)
    for rs in ({"g001": 0, "g002": 0}, {"g001": 0, "g002": 0, "x999": 0}):   # 빠진 문항, 수는 같고 다른 문항
        try:
            _assert_complete({"proposed": dict.fromkeys(gold), "no_abstain": rs}, gold)
        except SystemExit as e:
            assert "INCOMPLETE" in str(e), e
        else:
            raise AssertionError(f"문항 집합이 gold 와 다른 조건을 받아들였다: {sorted(rs)}")
    print("bootstrap_ci selftest OK")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["--selftest"] else main()
