"""heldout_v2 수정 전후 비교 — 지표는 eval/qa/make_heldout_v2.py 와 heldout_v2.manifest.json 에 실행 전에 고정돼 있다.

문항마다 수정 전(동결 커밋의 코드 + 지금 저장소)과 수정 후(최종 코드 + 다시 지은 저장소)를 짝지어 비교한다.
층(stratum)마다 정해진 지표를 쓴다.
  verdict   판정이 목표(답할 수 있으면 ANSWER, 없으면 ABSTAIN)로 바뀐 수와 반대로 바뀐 수, 정확 McNemar(양측)
  slots     SQL 도구에 들어간 질병·연도·지역·집계가 문항의 slots 와 같은 비율
  reason    ABSTAIN 이고 거절 사유가 gold_abstain_reason 과 같은 비율
  citation  graph 층: 인용한 시행령 조문 집합이 slots.cited_by 와 같은 비율. b3_paragraph: 인용한 조각 가운데 그 항의 글을
            담은 것이 있는 비율(조각 본문은 그 실행이 쓴 law_chunks.jsonl 에서 읽는다 — --chunks-before/--chunks-after)
  rows      SQL 도구가 돌려준 행 수가 slots.rows 와 같은 비율
지표마다 문항별 전후 짝으로 얻은 수(+)·잃은 수(−)와 정확 McNemar p 를 낸다. 덧붙여 모든 층의 판정 변화, 해로운 답 감시(헤드라인 답할 수 없는 문항 가운데 새로 답한 것, 목표 0), 과잉 거절 감시(평범한 답할
수 있는 층에서 전에 답하고 후에 거절한 것, 목표 1 이하), coverage·risk·AURC·AUROC 를 조건마다 낸다.

용례:  python eval/go_no_go/analyze_heldout_v2.py --before <폴더> [<폴더> ...] --after <폴더> [<폴더> ...] \\
           [--chunks-before data/documents/law_chunks.jsonl] [--chunks-after <새 저장소>/documents/law_chunks.jsonl] \\
           --out eval/out/<이름>/heldout_v2_compare.json
폴더에는 러너가 쓴 <조건>.jsonl 이 든다(조건마다 다른 폴더여도 된다. 같은 조건이 두 폴더에 있으면 멈춘다).
결과는 --out 에만 쓴다(README·RESULTS 에 쓰지 않는다).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from bootstrap_ci import _aurc, _auroc  # noqa: E402
from rca.trace import check_items, check_out, read_traces  # noqa: E402

QA = ROOT / "eval/qa/heldout_v2.jsonl"
CHUNKS = ROOT / "data/documents/law_chunks.jsonl"


def load_runs(folders: list[str], items: dict) -> dict:
    """조건 → qid → {'run': _run 줄, 'sql': [query_structured_data 줄]}. 조건마다 문항이 다 있어야 한다."""
    out: dict = {}
    for d in folders:
        p = (ROOT / d).resolve()
        rows, corrupt = read_traces(p)
        if corrupt:
            print(f"⚠ {p}: 깨진 줄·끝나지 않은 시도 {len(corrupt)}개(분석에서 뺐다)")
        by = defaultdict(lambda: defaultdict(lambda: {"run": None, "sql": []}))
        for r in rows:
            slot = by[r["system"]][r["qid"]]
            if r.get("tool") == "_run":
                slot["run"] = r
            elif r.get("tool") == "query_structured_data":
                slot["sql"].append(r)
        for cond, qs in by.items():
            if cond in out:
                raise SystemExit(f"조건 {cond} 이 두 폴더에 있다 — 한 번씩만 준다")
            check_items(p / f"{cond}.jsonl", [q["run"] for q in qs.values() if q["run"]], items)
            out[cond] = dict(qs)
    return out


def chunk_text(path: Path) -> dict:
    return {c["chunk_id"]: c["text"] for c in (json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip())}


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def target_ok(it: dict, run: dict) -> bool:
    return (run["verdict"] == "ANSWER") == it["answerable"]


def metric_ok(it: dict, rec: dict, chunks: dict) -> bool:
    """문항의 층 지표를 이 실행이 맞췄나."""
    m, sl, run = it["metric"], it["slots"], rec["run"]
    if m == "verdict":
        return target_ok(it, run)
    if m == "reason":
        return run["verdict"] == "ABSTAIN" and run.get("abstain_reason") == it.get("gold_abstain_reason")
    if m == "slots":
        if not rec["sql"]:
            return False
        x = rec["sql"][0]["input"]
        return (run["verdict"] == "ANSWER" and x.get("disease") == sl["disease"]
                and [x.get("year_from"), x.get("year_to")] == sl["years"]
                and sorted(x.get("regions") or []) == sorted(sl["regions"]) and x.get("agg", "sum") == sl["agg"])
    if m == "rows":
        return bool(rec["sql"]) and (rec["sql"][0].get("output") or {}).get("row_count") == sl["rows"]
    if m == "citation":
        if run["verdict"] != "ANSWER":
            return False
        if "cited_by" in sl:   # graph 층: 인용한 시행령 조문 집합
            got = {re.sub(r"^시행령\s*", "", c) for c in run.get("cited") or [] if str(c).startswith("시행령")}
            return got == set(sl["cited_by"])
        want = squash(sl["paragraph_text"])[:40]   # b3: 그 항의 글을 담은 조각을 인용했나
        return any(want in squash(chunks.get(c, "")) for c in run.get("cited") or [])
    raise SystemExit(f"모르는 지표: {m}")


def mcnemar(b: int, c: int) -> float:
    """정확 McNemar(양측). b = 목표 쪽으로 바뀐 수, c = 반대로 바뀐 수."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def summary(items: dict, runs: dict) -> dict:
    head = [q for q, it in items.items() if it["headline"]]
    pairs = [((runs[q]["run"].get("answer_confidence") or 0.0), items[q]["answerable"]) for q in head]
    ans = [q for q in head if runs[q]["run"]["verdict"] == "ANSWER"]
    return {"coverage": round(len(ans) / len(head), 4),
            "risk": round(sum(not items[q]["answerable"] for q in ans) / len(ans), 4) if ans else 0.0,
            "aurc": round(_aurc(pairs), 4), "auroc": round(_auroc(pairs), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--before", nargs="+", required=True)
    ap.add_argument("--after", nargs="+", required=True)
    ap.add_argument("--chunks-before", type=Path, default=CHUNKS)
    ap.add_argument("--chunks-after", type=Path, default=CHUNKS)
    ap.add_argument("--qa", type=Path, default=QA)
    ap.add_argument("--out", required=True, help="결과 JSON 경로(eval/out 아래나 저장소 밖)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    out = Path(args.out)
    check_out(out.parent, what="분석 결과 JSON", root=ROOT)
    items = {it["qid"]: it for it in (json.loads(l) for l in (ROOT / args.qa).read_text(encoding="utf-8").split("\n") if l.strip())}
    before, after = load_runs(args.before, items), load_runs(args.after, items)
    chunks = {"before": chunk_text(ROOT / args.chunks_before), "after": chunk_text(ROOT / args.chunks_after)}
    conds = [c for c in ("proposed", "g5_E", "no_abstain") if c in before and c in after] + sorted(
        set(before) & set(after) - {"proposed", "g5_E", "no_abstain"})
    if not conds:
        raise SystemExit("전후에 함께 있는 조건이 없다")
    result = {"qa": str(args.qa), "conditions": {}}
    for cond in conds:
        B, A = before[cond], after[cond]
        strata = defaultdict(list)
        for q, it in items.items():
            strata[it["stratum"]].append(q)
        table = {}
        for s, qs in sorted(strata.items()):
            it0 = items[qs[0]]
            okb = {q: metric_ok(items[q], B[q], chunks["before"]) for q in qs}
            oka = {q: metric_ok(items[q], A[q], chunks["after"]) for q in qs}
            mb, ma = sum(okb.values()), sum(oka.values())
            m_up = sum(not okb[q] and oka[q] for q in qs)
            m_down = sum(okb[q] and not oka[q] for q in qs)
            up = sum(not target_ok(items[q], B[q]["run"]) and target_ok(items[q], A[q]["run"]) for q in qs)
            down = sum(target_ok(items[q], B[q]["run"]) and not target_ok(items[q], A[q]["run"]) for q in qs)
            table[s] = {"bug_class": it0["bug_class"], "headline": it0["headline"], "metric": it0["metric"], "n": len(qs),
                        "metric_before": mb, "metric_after": ma, "metric_gained": m_up, "metric_lost": m_down,
                        "metric_mcnemar_p": round(mcnemar(m_up, m_down), 4), "verdict_toward_target": up,
                        "verdict_away_from_target": down, "mcnemar_p": round(mcnemar(up, down), 4),
                        "reasons_after": dict(Counter(A[q]["run"].get("abstain_reason") or "ANSWER" for q in qs))}
        harm = [q for q, it in items.items() if it["headline"] and not it["answerable"]
                and B[q]["run"]["verdict"] != "ANSWER" and A[q]["run"]["verdict"] == "ANSWER"]
        over = [q for q, it in items.items() if it["bug_class"] == "ordinary" and it["answerable"]
                and B[q]["run"]["verdict"] == "ANSWER" and A[q]["run"]["verdict"] != "ANSWER"]
        result["conditions"][cond] = {
            "strata": table,
            "harm_guard": {"newly_answered_unanswerable": len(harm), "qids": harm, "target": 0},
            "over_refusal_guard": {"newly_refused_ordinary": len(over), "qids": over, "target": "<= 1"},
            "before": summary(items, B), "after": summary(items, A)}
        print(f"\n## {cond}")
        print("| stratum | bug | metric | n | metric 전→후 (+/−, p) | 판정 목표 쪽 | 반대 | p |")
        print("|---|---|---|---|---|---|---|---|")
        for s, r in table.items():
            print(f"| {s}{'' if r['headline'] else ' (진단)'} | {r['bug_class']} | {r['metric']} | {r['n']} | "
                  f"{r['metric_before']}→{r['metric_after']} (+{r['metric_gained']}/−{r['metric_lost']}, "
                  f"{r['metric_mcnemar_p']}) | {r['verdict_toward_target']} | {r['verdict_away_from_target']} | "
                  f"{r['mcnemar_p']} |")
        print(f"해로운 답 감시: 새로 답한 답할 수 없는 문항 {len(harm)} (목표 0) {harm}")
        print(f"과잉 거절 감시: 평범한 층에서 새로 거절 {len(over)} (목표 1 이하) {over}")
        print(f"전 {result['conditions'][cond]['before']}\n후 {result['conditions'][cond]['after']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
