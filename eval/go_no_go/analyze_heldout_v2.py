"""heldout_v2 수정 전후 비교 — 지표는 eval/qa/make_heldout_v2.py 와 heldout_v2.manifest.json 에 실행 전에 고정돼 있다.
2026-12-22 분석 계획 수정: heldout_v2 를 한 번도 돌리기 전에 리뷰(eval-1·3·5·6·7·9)를 받아 ★ 표시한 규칙을 더하거나 바꿨다.
같은 날 두 번째 리뷰(실행 전): slots·citation 지표를 manifest 정의대로 고쳤다 — slots 와 citation 은 ANSWER 판정을 요구하지
않고(정의는 도구 입력·인용만 본다; 판정 변화는 verdict 로 따로 센다), b3 는 항의 글 앞 40자가 아니라 전체를 담은 조각을 찾는다.

문항마다 수정 전(동결 커밋의 코드 + 기준 저장소 data/)과 수정 후(최종 코드 + 다시 지은 저장소 data_v2/)를 짝지어 비교한다.
층(stratum)마다 정해진 지표를 쓴다.
  verdict   판정이 목표(답할 수 있으면 ANSWER, 없으면 ABSTAIN)로 바뀐 수와 반대로 바뀐 수, 정확 McNemar(양측)
  slots     SQL 도구에 들어간 질병·연도·지역·집계가 문항의 slots 와 같은 비율
  reason    ABSTAIN 이고 거절 사유가 gold_abstain_reason 과 같은 비율
  citation  graph 층: 인용한 시행령 조문 집합이 slots.cited_by 와 같은 비율. b3_paragraph: 인용한 조각 가운데 그 항의 글을
            담은 것이 있는 비율. ★조각 본문은 그 쪽 실행이 쓴 저장소에서 읽는다: `_run` 줄의 data(RCA_DATA_DIR; 없으면
            data — 동결 러너는 적지 않는다)로 <저장소 루트>/<data>/documents/law_chunks.jsonl 을 고른다. --chunks-before·
            --chunks-after 로 바꿀 수 있지만, 그 쪽이 인용한 'idc:' 조각이 고른 파일에 없으면 멈추는 것은 같다. 고른 파일의
            경로와 sha256 은 결과 JSON 의 runs 에 적는다
  rows      SQL 도구가 돌려준 행 수가 slots.rows 와 같은 비율
지표마다 문항별 전후 짝으로 얻은 수(+)·잃은 수(−)와 정확 McNemar p 를 낸다. 덧붙여 모든 층의 판정 변화, 해로운 답 감시(헤드라인 답할 수 없는 문항 가운데 새로 답한 것, 목표 0), 과잉 거절 감시(평범한 답할
수 있는 층에서 전에 답하고 후에 거절한 것, 목표 1 이하), coverage·risk·AURC·AUROC 를 조건마다 낸다.
★한 쪽(--before 또는 --after)의 `_run` 줄은 engine·data 가 모두 같아야 한다(다르면 멈춘다; 둘 다 없는 동결 러너의 줄은
engine 없음·data 로 본다). --before 와 --after 가 같은 trace 파일을 읽어도 멈춘다.
★층 보정(결과 JSON 의 amendments, 문항 id 만 적는다):
  - graph_cited_direct 가운데 시행령이 목록으로도 인용하는 조문(derivation 에 '(list)' — heldout_v2 에서는 v2_133)은 옛 그래프가
    목록 인용에 간선을 두지 않아 B2 수정이 인용 지표를 바꾼다. 평범한 대조군과 과잉 거절 감시에서 빼고 graph_cited_mixed(B2)
    로 따로 낸다
  - graph_cited_list(B2)는 여러 문항이 한 시행령 조문의 목록 인용 하나에 기댄다(heldout_v2 는 8문항 중 7문항). 정확 McNemar
    는 문항이 독립이라고 보므로 이 층의 p 는 증거를 부풀린다. 가장 큰 묶음을 적는다
  - v2_085(pii_lookalike, A4): 동결 뒤에 쓴 코드 자체 검사 문장이 이 문항과 거의 같았다(그 검사는 바꿨다). 본 적 없는 입력에서
    잰 개선이라 하기 어려워 이 문항을 뺀 A4 층도 낸다(sensitivity)

실행(★저장소 루트에서, 조건마다 새 --out 폴더):
  수정 전 = 세트를 더한 커밋(동결 커밋)의 코드 + 기준 저장소 data/(대부분 커밋되지 않으므로 복사한다):
    C=$(git log --diff-filter=A --format=%H -- eval/qa/heldout_v2.jsonl)
    git worktree add --detach ../rca_before $C && cp -a data/. ../rca_before/data/   # 폴더째가 아니라 내용을 복사한다
    (cd ../rca_before && for c in proposed g5_E no_abstain; do PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES= RCA_DEVICE=cpu \\
      PYTHONPATH=src python eval/go_no_go/run_heldout_suite_v1.py --qa eval/qa/heldout_v2.jsonl --only $c \\
      --out eval/out/v2_before_$c; done)
  수정 후 = 최종 코드 + data_v2/(조각·그래프는 scripts/build_document_chunks.py·build_graph.py 의 --out 으로 다시 지었고,
  data_v2/structured/kdca.db 는 data/structured/kdca.db 의 사본이다):
    for c in proposed g5_E no_abstain; do RCA_DATA_DIR=data_v2 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES= RCA_DEVICE=cpu \\
      PYTHONPATH=src python eval/go_no_go/run_heldout_suite_v1.py --qa eval/qa/heldout_v2.jsonl --only $c \\
      --out eval/out/v2_after_$c; done
  비교:
    python eval/go_no_go/analyze_heldout_v2.py --before ../rca_before/eval/out/v2_before_{proposed,g5_E,no_abstain} \\
      --after eval/out/v2_after_{proposed,g5_E,no_abstain} --out eval/out/v2_compare/heldout_v2_compare.json
  동결 러너의 줄에는 data 가 없어 수정 전 조각은 이 체크아웃의 data/documents/law_chunks.jsonl 에서 읽는다: 결과 JSON 의
  runs.before.chunks_sha256 이 ../rca_before/data 의 그 파일과 같은지 본다.
폴더에는 러너가 쓴 <조건>.jsonl 이 든다(조건마다 다른 폴더여도 된다. 같은 조건이 두 폴더에 있으면 멈춘다).
결과는 --out 에만 쓴다(README·RESULTS 에 쓰지 않는다). ★--out 은 저장소 루트 기준으로 한 번 풀어 그 경로를 검사하고 그
경로에 쓴다: 이름이 .jsonl 이거나 이미 있는 파일·폴더면 거부한다(아무것도 덮지 않는다).
자체 검사: python eval/go_no_go/analyze_heldout_v2.py --selftest (지어낸 문항·trace, 임시 폴더)
"""

from __future__ import annotations

import argparse
import hashlib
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
from rca.trace import _trace_files, check_items, check_out, read_traces  # noqa: E402

QA = ROOT / "eval/qa/heldout_v2.jsonl"
MIXED = "graph_cited_mixed"   # ★graph_cited_direct 가운데 목록 인용도 받는 조문(B2 수정이 인용 지표를 바꾼다)
DOUBT = {"v2_085": "동결 뒤에 쓴 코드 자체 검사 문장이 이 문항과 거의 같았다(리뷰 eval-9, 그 검사는 바꿨다) — 본 적 없는 "
                   "입력에서 잰 개선이라 하기 어렵다",
         "v2_092": "동결 뒤에 쓴 파서 자체 검사 문장('…년과 …년 사이 …')이 이 문항과 비슷하다(가장 비슷한 쌍 0.74, 감사 "
                   "기준 0.8 아래; 두 번째 리뷰 v2-eval-4)"}   # ★이 문항들을 뺀 층도 낸다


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


def side(name: str, runs: dict, override: Path | None) -> tuple[dict, dict]:
    """★한 쪽(before/after)의 실행 조건과 조각 본문. `_run` 줄의 (engine, data)가 모두 같아야 한다 — 동결 러너의 줄에는 둘 다
    없으니 engine 없음·data(기준 저장소)로 본다. 조각 파일은 <저장소 루트>/<data>/documents/law_chunks.jsonl(override 를 주면
    그것)이고, 이 쪽이 인용한 'idc:' 조각이 모두 그 안에 있어야 한다: 다른 저장소의 파일은 같은 id 에 다른 글을 담을 수 있다."""
    rows = [r["run"] for qs in runs.values() for r in qs.values()]
    tags = {(r.get("engine"), r.get("data", "data")) for r in rows}
    if len(tags) != 1:
        raise SystemExit(f"--{name} 의 `_run` 줄마다 실행판·저장소(engine, data)가 다르다: {sorted(tags, key=str)} — 한 쪽은 "
                         "한 코드·한 저장소로 돈 실행이어야 한다")
    engine, data = tags.pop()
    path = (ROOT / data / "documents/law_chunks.jsonl").resolve()
    if override is not None and (ROOT / override).resolve() != path:
        print(f"⚠ --chunks-{name}: `_run` 줄의 data({data})로 고를 {path} 대신 {(ROOT / override).resolve()} 를 읽는다")
        path = (ROOT / override).resolve()
    if not path.is_file():
        raise SystemExit(f"--{name}: 조각 파일 {path} 이 없다 — 그 실행의 저장소(data={data})를 두거나 --chunks-{name} 로 준다")
    chunks = chunk_text(path)
    missing = sorted({c for r in rows for c in r.get("cited") or [] if str(c).startswith("idc:")} - set(chunks))
    if missing:
        raise SystemExit(f"--{name}: 인용한 조각 {len(missing)}개가 {path} 에 없다(예: {', '.join(missing[:3])}) — 그 실행이 "
                         "쓴 저장소의 조각 파일이 아니다")
    return {"engine": engine, "data": data, "chunks": str(path),
            "chunks_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, chunks


def amend(items: dict) -> tuple[dict, dict]:
    """★층 보정. 시행령이 목록으로도 인용하는 graph_cited_direct 문항(derivation 에 '(list)')을 graph_cited_mixed(B2)로 옮긴다.
    (문항, {옮긴 qid: 이유})."""
    moved = {q: "graph_cited_direct → graph_cited_mixed(B2): 시행령이 목록으로도 인용한다 — B2 수정이 인용 지표를 바꾼다"
             for q, it in items.items() if it["stratum"] == "graph_cited_direct" and "(list)" in it.get("derivation", "")}
    return {q: {**it, "stratum": MIXED, "bug_class": "B2"} if q in moved else it for q, it in items.items()}, moved


def shared_list(items: dict) -> dict | None:
    """★graph_cited_list(B2) 문항 가운데 같은 시행령 인용(slots.cited_by)에 기대는 가장 큰 묶음."""
    by = Counter(tuple(it["slots"]["cited_by"]) for it in items.values() if it["stratum"] == "graph_cited_list")
    if not by:
        return None
    key, k = by.most_common(1)[0]
    return {"n": sum(by.values()), "items": k, "cited_by": list(key),
            "note": "한 시행령 조문의 목록 인용 하나에 기대는 문항들이다 — 정확 McNemar 는 문항 독립을 가정하므로 이 층의 p 는 "
                    "증거를 부풀린다"}


def files(folders: list[str]) -> set:
    """폴더(또는 파일) 목록이 읽는 trace 파일의 실제 경로."""
    return {f.resolve() for d in folders for f in _trace_files((ROOT / d).resolve())}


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
        x = rec["sql"][0]["input"]   # 판정은 보지 않는다(정의는 SQL 도구 입력만 본다 — 판정 변화는 따로 센다)
        return (x.get("disease") == sl["disease"] and [x.get("year_from"), x.get("year_to")] == sl["years"]
                and sorted(x.get("regions") or []) == sorted(sl["regions"]) and x.get("agg", "sum") == sl["agg"])
    if m == "rows":
        return bool(rec["sql"]) and (rec["sql"][0].get("output") or {}).get("row_count") == sl["rows"]
    if m == "citation":   # 판정은 보지 않는다(정의는 인용만 본다)
        if "cited_by" in sl:   # graph 층: 인용한 시행령 조문 집합
            got = {re.sub(r"^시행령\s*", "", c) for c in run.get("cited") or [] if str(c).startswith("시행령")}
            return got == set(sl["cited_by"])
        want = squash(sl["paragraph_text"])   # b3: 그 항의 글 전체를 담은 조각을 인용했나(앞부분만 담은 조각은 아니다)
        return any(want in squash(chunks.get(c, "")) for c in run.get("cited") or [])
    raise SystemExit(f"모르는 지표: {m}")


def mcnemar(b: int, c: int) -> float:
    """정확 McNemar(양측). b = 목표 쪽으로 바뀐 수, c = 반대로 바뀐 수."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def row(items: dict, qs: list, B: dict, A: dict, chunks: dict) -> dict:
    """문항 qs(한 층)의 지표와 판정 변화."""
    okb = {q: metric_ok(items[q], B[q], chunks["before"]) for q in qs}
    oka = {q: metric_ok(items[q], A[q], chunks["after"]) for q in qs}
    m_up = sum(not okb[q] and oka[q] for q in qs)
    m_down = sum(okb[q] and not oka[q] for q in qs)
    up = sum(not target_ok(items[q], B[q]["run"]) and target_ok(items[q], A[q]["run"]) for q in qs)
    down = sum(target_ok(items[q], B[q]["run"]) and not target_ok(items[q], A[q]["run"]) for q in qs)
    it0 = items[qs[0]]
    return {"bug_class": it0["bug_class"], "headline": it0["headline"], "metric": it0["metric"], "n": len(qs),
            "metric_before": sum(okb.values()), "metric_after": sum(oka.values()), "metric_gained": m_up,
            "metric_lost": m_down, "metric_mcnemar_p": round(mcnemar(m_up, m_down), 4), "verdict_toward_target": up,
            "verdict_away_from_target": down, "mcnemar_p": round(mcnemar(up, down), 4),
            "reasons_after": dict(Counter(A[q]["run"].get("abstain_reason") or "ANSWER" for q in qs))}


def summary(items: dict, runs: dict) -> dict:
    head = [q for q, it in items.items() if it["headline"]]
    pairs = [((runs[q]["run"].get("answer_confidence") or 0.0), items[q]["answerable"]) for q in head]
    ans = [q for q in head if runs[q]["run"]["verdict"] == "ANSWER"]
    return {"coverage": round(len(ans) / len(head), 4),
            "risk": round(sum(not items[q]["answerable"] for q in ans) / len(ans), 4) if ans else 0.0,
            "aurc": round(_aurc(pairs), 4), "auroc": round(_auroc(pairs), 4)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--before", nargs="+", required=True)
    ap.add_argument("--after", nargs="+", required=True)
    ap.add_argument("--chunks-before", type=Path, help="수정 전 조각 파일(기본: `_run` 줄의 data 로 고른다)")
    ap.add_argument("--chunks-after", type=Path, help="수정 후 조각 파일(기본: `_run` 줄의 data 로 고른다)")
    ap.add_argument("--qa", type=Path, default=QA)
    ap.add_argument("--out", required=True, help="결과 JSON 경로(저장소 루트 기준, eval/out 아래나 저장소 밖). 덮지 않는다")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    out = (ROOT / args.out).resolve()   # ★검사하는 경로와 쓰는 경로가 같다
    if out.suffix == ".jsonl" or out.exists():
        raise SystemExit(f"{args.out}: 분석 결과 JSON 쓰기를 거부한다 — " + ("이름이 .jsonl 이다(trace 파일 이름)"
                         if out.suffix == ".jsonl" else "이미 있다(아무것도 덮지 않는다)") + ". 새 파일 이름을 준다")
    check_out(out.parent, what="분석 결과 JSON", root=ROOT)
    items, moved = amend({it["qid"]: it for it in (json.loads(l) for l in (ROOT / args.qa).read_text(encoding="utf-8").split("\n")
                                                   if l.strip())})
    before, after = load_runs(args.before, items), load_runs(args.after, items)
    if same := files(args.before) & files(args.after):
        raise SystemExit(f"--before 와 --after 가 같은 trace 파일을 읽는다({', '.join(sorted(map(str, same))[:3])}) — 수정 전과 "
                         "후는 다른 실행이어야 한다")
    (run_b, chunks_b), (run_a, chunks_a) = side("before", before, args.chunks_before), side("after", after, args.chunks_after)
    if run_b["data"] == run_a["data"] or run_b["chunks_sha256"] == run_a["chunks_sha256"]:
        raise SystemExit(f"수정 전후가 같은 저장소로 돌았다(data={run_a['data']}, 조각 sha256 {run_a['chunks_sha256'][:12]}) — 수정 후는 "
                         "다시 지은 저장소(RCA_DATA_DIR=data_v2)로 돌린다(manifest run_settings.after). 그대로면 B2·B3 층이 효과 0 으로 읽힌다")
    chunks = {"before": chunks_b, "after": chunks_a}
    conds = [c for c in ("proposed", "g5_E", "no_abstain") if c in before and c in after] + sorted(
        set(before) & set(after) - {"proposed", "g5_E", "no_abstain"})
    if not conds:
        raise SystemExit("전후에 함께 있는 조건이 없다")
    b2 = shared_list(items)
    result = {"qa": str(args.qa), "runs": {"before": run_b, "after": run_a},
              "amendments": {"date": "2026-12-22", "moved": moved,
                             "sensitivity": {q: why for q, why in DOUBT.items() if q in items}, "shared_list_citation": b2},
              "conditions": {}}
    for k, r in result["runs"].items():
        print(f"{k}: engine={r['engine']} data={r['data']} 조각 {r['chunks']} (sha256 {r['chunks_sha256'][:12]}…)")
    for q, why in moved.items():
        print(f"★층 보정: {q} {why}")
    if b2 and b2["items"] > 1:
        print(f"⚠ graph_cited_list(B2): {b2['n']}문항 가운데 {b2['items']}문항이 같은 시행령 인용 {b2['cited_by']} 에 기댄다 — "
              "정확 McNemar 는 문항 독립을 가정하므로 이 층의 p 는 증거를 부풀린다")
    for cond in conds:
        B, A = before[cond], after[cond]
        strata = defaultdict(list)
        for q, it in items.items():
            strata[it["stratum"]].append(q)
        table = {s: row(items, qs, B, A, chunks) for s, qs in sorted(strata.items())}
        sens = {}   # ★DOUBT 문항을 뺀 그 층
        for q, why in DOUBT.items():
            rest = [x for x in strata[items[q]["stratum"]] if x != q] if q in items else []
            if rest:
                sens[f"{items[q]['stratum']} without {q}"] = {**row(items, rest, B, A, chunks), "reason": why}
        harm = [q for q, it in items.items() if it["headline"] and not it["answerable"]
                and B[q]["run"]["verdict"] != "ANSWER" and A[q]["run"]["verdict"] == "ANSWER"]
        over = [q for q, it in items.items() if it["bug_class"] == "ordinary" and it["answerable"]
                and B[q]["run"]["verdict"] == "ANSWER" and A[q]["run"]["verdict"] != "ANSWER"]
        result["conditions"][cond] = {
            "strata": table, "sensitivity": sens,
            "harm_guard": {"newly_answered_unanswerable": len(harm), "qids": harm, "target": 0},
            "over_refusal_guard": {"newly_refused_ordinary": len(over), "qids": over, "target": "<= 1"},
            "before": summary(items, B), "after": summary(items, A)}
        print(f"\n## {cond}")
        print("| stratum | bug | metric | n | metric 전→후 (+/−, p) | 판정 목표 쪽 | 반대 | p |")
        print("|---|---|---|---|---|---|---|---|")
        for s, r in [*table.items(), *sens.items()]:
            print(f"| {s}{'' if r['headline'] else ' (진단)'}{' (민감도)' if s in sens else ''} | {r['bug_class']} | "
                  f"{r['metric']} | {r['n']} | {r['metric_before']}→{r['metric_after']} (+{r['metric_gained']}/"
                  f"−{r['metric_lost']}, {r['metric_mcnemar_p']}) | {r['verdict_toward_target']} | "
                  f"{r['verdict_away_from_target']} | {r['mcnemar_p']} |")
        print(f"해로운 답 감시: 새로 답한 답할 수 없는 문항 {len(harm)} (목표 0) {harm}")
        print(f"과잉 거절 감시: 평범한 층에서 새로 거절 {len(over)} (목표 1 이하) {over}")
        print(f"전 {result['conditions'][cond]['before']}\n후 {result['conditions'][cond]['after']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:   # 그사이 생긴 파일도 덮지 않는다
        f.write(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(f"\n→ {out}")


def selftest() -> None:
    """지어낸 문항·trace(임시 폴더)로 ★규칙을 본다. heldout_v2 와 저장소의 data/ 는 읽지 않는다."""
    import contextlib
    import io
    import tempfile
    para = "지어낸 항의 글이다. 여기서는 조각을 고르는 규칙만 본다."

    def item(q, stratum, bug, metric, ok=True, der="", **slots):
        return {"qid": q, "question": f"지어낸 질문 {q}", "stratum": stratum, "bug_class": bug, "headline": True,
                "metric": metric, "answerable": ok, "slots": slots, "derivation": der,
                **({} if ok else {"gold_abstain_reason": "OUT_OF_SCHEMA"})}

    # 지표는 manifest 의 정의대로 잰다: slots 는 SQL 도구 입력만 본다(판정과 무관하다), b3 는 항의 글 전체를 담은 조각을 찾는다
    x = {"disease": "지어낸병", "year_from": 2023, "year_to": 2023, "regions": ["서울"]}
    s1 = item("s1", "alias_region_long", "A8", "slots", disease="지어낸병", years=[2023, 2023], regions=["서울"], agg="sum")
    assert metric_ok(s1, {"run": {"verdict": "ABSTAIN"}, "sql": [{"input": x}]}, {}), \
        "SQL 도구 입력이 라벨과 같은데 거절했다고 slots 를 틀렸다고 셌다"
    assert not metric_ok(s1, {"run": {"verdict": "ANSWER"}, "sql": [{"input": {**x, "regions": []}}]}, {})
    whole = "① 지어낸 신고는 다음 각 호의 사항을 모두 적어 신고한 날부터 7일 안에 질병관리청장에게 내야 한다. 1. 지어낸 첫째 호"
    head = whole.split(" 1.")[0]   # 항 본문만 담은 조각(공백을 빼고 40자가 넘는다) — 호는 다른 조각에 있다
    p1 = item("p1", "b3_paragraph", "B3", "citation", paragraph_text=whole)
    cite = {"run": {"verdict": "ANSWER", "cited": ["idc:9#1"]}}
    assert len(squash(head)) > 40 and not metric_ok(p1, cite, {"idc:9#1": f"제9조 {head}"}), "항의 글 앞부분만 담은 조각을 맞았다고 셌다"
    assert metric_ok(p1, cite, {"idc:9#1": f"제9조 {whole}"}), "항의 글 전체를 담은 조각을 틀렸다고 셌다"
    g1 = item("g1", "graph_cited_list", "B2", "citation", cited_by=["제5조"])   # 인용은 판정과 따로 잰다
    assert metric_ok(g1, {"run": {"verdict": "ABSTAIN", "cited": ["시행령 제5조"]}}, {}), "인용이 맞는데 판정 때문에 틀렸다고 셌다"

    items = [item("m1", "b3_paragraph", "B3", "citation", paragraph_text=para),
             item("m2", "graph_cited_direct", "ordinary", "citation", der="decree text: 제1조(direct), 제2조(list)",
                  cited_by=["제1조", "제2조"]),
             item("m3", "graph_cited_direct", "ordinary", "citation", der="decree text: 제3조(direct)", cited_by=["제3조"]),
             item("m4", "graph_cited_list", "B2", "citation", cited_by=["제2조"]),
             item("m5", "graph_cited_list", "B2", "citation", cited_by=["제2조"]),
             item("v2_085", "pii_lookalike", "A4", "verdict"), item("m7", "pii_lookalike", "A4", "verdict"),
             item("m8", "oos_year", "ordinary", "verdict", ok=False)]
    jl = lambda rows: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with tempfile.TemporaryDirectory() as d:
        T = Path(d).resolve()
        (T / "qa.jsonl").write_text(jl(items), encoding="utf-8")
        for name, chunks in (("old", {"idc:1": "옛 글"}), ("new", {"idc:1": "새 글", "idc:9#2": f"제9조 {para}"})):
            (T / name / "documents").mkdir(parents=True)
            (T / name / "documents/law_chunks.jsonl").write_text(jl({"chunk_id": k, "text": v} for k, v in chunks.items()),
                                                                  encoding="utf-8")

        def runs(folder, answer, cited, tags=lambda q: {}):   # 러너가 쓰는 꼴의 `_run` 줄(tags 가 없으면 동결 러너)
            (T / folder).mkdir()
            (T / folder / "proposed.jsonl").write_text(jl(
                {"system": "proposed", "qid": it["qid"], "step": 1, "tool": "_run", "answer_confidence": 0.5,
                 "verdict": "ANSWER" if it["qid"] in answer else "ABSTAIN", "cited": cited.get(it["qid"], []),
                 "abstain_reason": None if it["qid"] in answer else "OUT_OF_SCHEMA",
                 **tags(it["qid"])} for it in items), encoding="utf-8")
            return str(T / folder)

        new = {"engine": "graph", "data": str(T / "new")}
        b = runs("b", {"m1", "m2", "m3"}, {"m2": ["시행령 제1조"], "m3": ["시행령 제3조"]})
        a = runs("a", {"m1", "m3", "m4", "m5", "v2_085", "m7"}, {"m1": ["idc:9#2"], "m3": ["시행령 제3조"],
                 "m4": ["시행령 제2조"], "m5": ["시행령 제2조"]}, lambda q: new)
        common = ["--qa", str(T / "qa.jsonl"), "--before", b, "--chunks-before", str(T / "old/documents/law_chunks.jsonl")]
        with contextlib.redirect_stdout(io.StringIO()):
            main(common + ["--after", a, "--out", str(T / "r" / "cmp.json")])
        res = json.loads((T / "r" / "cmp.json").read_text(encoding="utf-8"))
        c = res["conditions"]["proposed"]
        assert res["runs"]["before"]["engine"] is None and res["runs"]["before"]["data"] == "data", res["runs"]
        assert res["runs"]["after"]["chunks"] == str(T / "new/documents/law_chunks.jsonl"), "data 로 조각 파일을 고르지 않았다"
        assert res["runs"]["after"]["chunks_sha256"] == hashlib.sha256((T / "new/documents/law_chunks.jsonl").read_bytes()).hexdigest()
        assert c["strata"]["b3_paragraph"]["metric_after"] == 1, "수정 후 저장소의 조각으로 b3 를 재지 않았다"
        assert c["strata"][MIXED]["n"] == 1 and c["strata"]["graph_cited_direct"]["n"] == 1, c["strata"].keys()
        assert c["over_refusal_guard"]["qids"] == [], "목록 인용도 받는 문항을 평범한 대조군으로 셌다"
        assert res["amendments"]["moved"].keys() == {"m2"} and res["amendments"]["shared_list_citation"]["items"] == 2
        assert c["sensitivity"]["pii_lookalike without v2_085"]["n"] == 1, c["sensitivity"]
        (T / "exists.json").write_text("KEEP", encoding="utf-8")
        mixed = runs("mixed", {"m1"}, {"m1": ["idc:9#2"]}, lambda q: {**new, "data": str(T / "old")} if q == "m8" else new)
        wrong = runs("wrong", {"m1"}, {"m1": ["idc:9#2"]}, lambda q: {**new, "data": str(T / "old")})
        same = runs("same", {"m1"}, {"m2": ["시행령 제1조"]}, lambda q: new)   # 수정 후를 수정 전과 같은 조각 파일로 쟀다
        for argv, why in (([*common, "--after", a, "--out", str(T / "r" / "cmp.json")], "이미 있다"),
                          ([*common, "--after", a, "--out", str(T / "exists.json")], "이미 있다"),
                          ([*common, "--after", a, "--out", str(T / "old")], "이미 있다"),
                          ([*common, "--after", a, "--out", str(T / "x.jsonl")], ".jsonl"),
                          ([*common, "--after", b, "--out", str(T / "y.json")], "같은 trace 파일"),
                          ([*common, "--after", mixed, "--out", str(T / "y.json")], "engine, data"),
                          ([*common, "--after", wrong, "--out", str(T / "y.json")], "idc:9#2"),
                          ([*common, "--after", same, "--chunks-after", str(T / "old/documents/law_chunks.jsonl"),
                            "--out", str(T / "y.json")], "같은 저장소")):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    main(argv)
            except SystemExit as e:
                assert why in str(e), (why, e)
            else:
                raise AssertionError(f"멈추지 않았다: {why} {argv[-1]}")
        assert (T / "exists.json").read_text(encoding="utf-8") == "KEEP" and not (T / "x.jsonl").exists()
        assert not (T / "y.json").exists()
    print("analyze_heldout_v2 selftest OK")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["--selftest"] else main()
