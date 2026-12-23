"""Leave-one-trigger-out ablation — 실측. counterfactual 추정을 대체한다.

`trigger_ablation.py`는 "거절된 질의가 그 경로로 답했다면"을 로그에서 가정했다.
여기서는 트리거를 실제로 끄고 60문항을 다시 돌린 결과를 읽는다. 재라우팅·폴백이
실제로 일어나므로, 추정이 낙관적이었는지 아닌지가 드러난다.

기준(proposed, 전 트리거 ON) 대비 각 LOO 조건의 coverage·risk 변화를 보고하고,
추정치와 실측치를 나란히 놓는다.

용례:  python eval/loo_ablation.py
자체 검사: python eval/loo_ablation.py --selftest (지어낸 조건, 파일을 읽거나 쓰지 않는다)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rca.trace import read_traces  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "eval/qa/gold.jsonl"
RUNS = ROOT / "eval/runs"
EST = ROOT / "eval/trigger_ablation.json"
OUT = ROOT / "eval/loo_ablation.json"

TRIGGER_NAME = {
    "INSUFFICIENT_EVIDENCE": "evidence gate",
    "PRIVACY_RESTRICTED": "privacy screen",
    "OUT_OF_SCHEMA": "schema-range check",
    "GRAPH_PATH_NOT_FOUND": "graph path check",
}


def load():
    gold = {}
    for line in GOLD.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            g = json.loads(line)
            gold[g["qid"]] = g
    rows, corrupt = read_traces(RUNS)
    if corrupt:   # 이 스크립트는 커밋된 기준선만 읽는다: 뺀 줄이 있으면 기준선이 온전하지 않다
        sys.exit(f"⚠ 깨진 줄 {len(corrupt)} in {RUNS} (예: {corrupt[0]}) — 커밋된 기준선이 온전하지 않다(git status 로 확인하라)")
    by = defaultdict(list)
    for r in rows:
        if r.get("tool") == "_run":
            by[r["system"]].append(r)
    return gold, by


def _assert_complete(by, gold) -> None:
    """기준(proposed)과 LOO 조건마다 끝난 문항 집합이 gold 와 같지 않으면 멈춘다. 끝난 시도 하나의 줄을 모두 지운 조건은
    깨진 줄이 없어 load 가 잡지 못하고, 그 조건의 지표만 59문항으로 계산되어 커밋된 결과를 덮는다."""
    for key in ["proposed", *(f"loo_{r.lower()}" for r in TRIGGER_NAME)]:
        got = {r["qid"] for r in by.get(key, [])}
        if got != set(gold):
            sys.exit(f"INCOMPLETE: {key} 의 끝난 문항 {len(got)}개가 gold {len(gold)}개와 다르다(빠짐 {len(set(gold) - got)}, "
                     f"gold 밖 {len(got - set(gold))}) in {RUNS} — 커밋된 기준선이 온전하지 않다(git status 로 확인하라)")


def stats(runs, gold) -> dict:
    n = len(runs)
    answered = [r for r in runs if r.get("verdict") == "ANSWER"]
    risk = (sum(not gold[r["qid"]]["answerable"] for r in answered) / len(answered)
            if answered else 0.0)
    return {"n": n, "coverage": len(answered) / n, "risk": risk,
            "answered": len(answered)}


def main() -> None:
    gold, by = load()
    _assert_complete(by, gold)   # 무엇을 계산하거나 쓰기 전에
    base = stats(by["proposed"], gold)
    print(f"기준 proposed: coverage {base['coverage']:.3f}, risk {base['risk']:.3f} "
          f"(답한 것 {base['answered']}/{base['n']})\n")

    est = {}
    if EST.exists():
        payload = json.loads(EST.read_text(encoding="utf-8"))
        # 추정과 실측이 같은 시스템에서 나왔는지 검사한다. 이 표의 의미는 전적으로
        # "같은 시스템을 두 방법으로 재면 다르다"이므로, 추정이 다른 trace(예: 수정 전
        # 시스템)에서 왔다면 표는 두 시스템의 차이를 재는 것이 되어 주장이 무효가 된다.
        # 실제로 그 사고가 한 번 있었고 논문에 실렸다.
        src = payload.get("trace_dir")
        want = str(RUNS.relative_to(ROOT))
        if src != want:
            sys.exit(f"MISMATCH: 추정은 '{src}', 실측은 '{want}' 에서 나왔다.\n"
                     f"  같은 trace로 맞춰라:  python eval/trigger_ablation.py {want}")
        if payload.get("base_answered") != base["answered"]:
            sys.exit(f"MISMATCH: 추정 기준 answered={payload.get('base_answered')} "
                     f"≠ 실측 기준 answered={base['answered']} — trigger_ablation.py를 다시 돌려라")
        for t in payload["triggers"]:
            est[t["reason"]] = t

    print("| 트리거 제거 | coverage | risk | Δrisk 실측 | Δrisk 추정 | 추정 오차 |")
    print("|---|---|---|---|---|---|")
    results = []
    for reason, label in TRIGGER_NAME.items():
        key = f"loo_{reason.lower()}"
        s = stats(by[key], gold)
        d_real = s["risk"] - base["risk"]
        e = est.get(reason)
        d_est = e["risk_delta"] if e else None
        row = {"reason": reason, "trigger": label, **s,
               "delta_risk_measured": d_real, "delta_risk_estimated": d_est,
               "estimate_error": (d_est - d_real) if d_est is not None else None}
        results.append(row)
        est_s = f"{d_est:+.3f}" if d_est is not None else "—"
        err_s = f"{d_est - d_real:+.3f}" if d_est is not None else "—"
        print(f"| {label} | {s['coverage']:.3f} | {s['risk']:.3f} | "
              f"{d_real:+.3f} | {est_s} | {err_s} |")

    OUT.write_text(json.dumps({"base": base, "triggers": results},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nΔrisk > 0 = 트리거를 끄면 위험이 오른다(= 트리거가 도움이 됨).")
    print("'추정'은 trigger_ablation.py의 로그 기반 counterfactual, '실측'은 실제 재실행이다.")
    print(f"→ {OUT.relative_to(ROOT)}")


def selftest() -> None:
    """지어낸 조건으로 문항 집합 검사를 본다(파일을 읽거나 쓰지 않는다)."""
    gold = {f"g{i:03d}": {} for i in range(1, 4)}
    full = {k: [{"qid": q} for q in gold] for k in ["proposed", *(f"loo_{r.lower()}" for r in TRIGGER_NAME)]}
    _assert_complete(full, gold)
    k = "loo_out_of_schema"
    for bad in ({**full, k: full[k][:-1]}, {**full, k: full[k][:-1] + [{"qid": "x999"}]},   # 빠진 문항, 수는 같고 다른 문항
                {c: v for c, v in full.items() if c != k}):   # 조건이 없다
        try:
            _assert_complete(bad, gold)
        except SystemExit as e:
            assert "INCOMPLETE" in str(e), e
        else:
            raise AssertionError(f"문항 집합이 gold 와 다른 조건을 받아들였다: {sorted(r['qid'] for r in bad.get(k, []))}")
    print("loo_ablation selftest OK")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["--selftest"] else main()
