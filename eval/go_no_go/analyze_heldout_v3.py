"""heldout_v3 전후 비교: 등록한 검정 두 개(H1, H2)와 감시(M1~M8, M11)를 계산한다.

  python eval/go_no_go/analyze_heldout_v3.py --before DIR... --after DIR... --out OUT.json [--drop v3_001,...]
  python eval/go_no_go/analyze_heldout_v3.py --selftest

- 검정에 드는 문항은 세트의 test 칸으로, 검정의 조건과 저장소 해시는 세트와 함께 동결한 manifest 에서 읽는다. 감시의 한도는 이 파일의
  monitors() 에 있고, manifest 에는 그 글과 이 파일의 해시가 있다(다르면 알린다). 결과를 보고 고치지 않는다.
- 세트 파일이나 전·후 실행이 읽은 저장소 파일이 manifest 의 해시와 다르거나, 조건·문항이 빠졌거나, 시간 한도·SQL 실패로 거절한 행이
  있으면 멈춘다.
- 문장은 찍지 않는다. 문항 id 와 수만 찍는다.
- --drop: make_heldout_v3.py --check 가 "나중에 닮은 문장이 나왔다"고 알린 문항. 뺀 결과를 한 줄 더 낸다.

맞음(metric)을 재는 법은 문항마다 정해져 있다.
  verdict   답할 수 있으면 ANSWER, 없으면 ABSTAIN
  article   ANSWER 이고 첫 법령 인용이 물은 조문
  slots     통계 도구에 넣은 병·연도·지역·집계가 맞음
  citation  시행령 인용 집합이 맞음
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_heldout_v2 as v2   # noqa: E402  (실행 기록 읽기, 저장소 확인, McNemar)
from rca.trace import check_out, read_traces  # noqa: E402

QA = ROOT / "eval/qa/heldout_v3.jsonl"
STORE = "data_v2/"                                    # manifest 의 stores 가운데 실행이 읽는 파일
E_ON = ("proposed", "g5_E", "g5_EPGR", "g5_ESGR")     # 근거 부족 장치(E)가 켜진 조건
STOP = ("BUDGET_EXCEEDED", "SQL_EXECUTION_FAILURE")   # 이 사유로 거절한 행이 있으면 그 조건을 다시 돌린다


def sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def load_items(qa: Path) -> tuple[dict, dict]:
    man = json.loads(qa.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    raw = qa.read_bytes()
    if hashlib.sha256(raw).hexdigest() != man["set_sha256"]:
        raise SystemExit("세트가 manifest 와 다르다(동결 뒤 바뀜)")
    return {it["qid"]: it for it in map(json.loads, filter(str.strip, raw.decode("utf-8").split("\n")))}, man


def statutes(run: dict, art_of: dict) -> list[str]:
    """인용한 법령 조각의 조문 번호, 인용 순서대로."""
    return [art_of[c] for c in run.get("cited") or [] if str(c).startswith("idc:")]


def answered(rec: dict) -> bool:
    return rec["run"]["verdict"] == "ANSWER"


def ok(it: dict, rec: dict, art_of: dict) -> bool:
    if it["metric"] == "article":
        return answered(rec) and statutes(rec["run"], art_of)[:1] == [it["gold_article"]]
    return v2.metric_ok(it, rec, {})


def paired(items: dict, qs: list, good_b: dict, good_a: dict) -> dict:
    """짝지은 전후. up = 나빴다가 좋아진 문항. by_template = 문형마다 up − down."""
    up, down = [q for q in qs if not good_b[q] and good_a[q]], [q for q in qs if good_b[q] and not good_a[q]]
    net = Counter(items[q]["template"] for q in up)
    net.subtract(items[q]["template"] for q in down)
    return {"n": len(qs), "good_before": sum(good_b[q] for q in qs), "good_after": sum(good_a[q] for q in qs),
            "up": len(up), "down": len(down), "down_qids": down, "p": v2.mcnemar(len(up), len(down)),
            "templates": len({items[q]["template"] for q in qs}), "templates_up": sum(v > 0 for v in net.values()),
            "templates_down": sum(v < 0 for v in net.values()), "by_template": {t: net[t] for t in sorted({items[q]["template"] for q in qs})}}


def registered(items: dict, man: dict, before: dict, after: dict, art_of: dict) -> dict:
    """H1, H2 와 Holm 보정(m=2), 주장 규칙."""
    out = {}
    for h, t in man["tests"].items():
        if not isinstance(t, dict):
            continue
        B, A = before[t["condition"]], after[t["condition"]]
        qs = [q for q, it in items.items() if it["test"] == h]
        good = (lambda R: {q: not answered(R[q]) for q in qs}) if h == "H1" else (lambda R: {q: ok(items[q], R[q], art_of) for q in qs})
        out[h] = {"condition": t["condition"], **paired(items, qs, good(B), good(A))}
        if h == "H2":      # 조문의 tier 마다 [좋음 전, 후, 문항 수]
            out[h]["by_tier"] = {k: [sum(g[q] for q in qs if items[q]["tier"] == k) for g in (good(B), good(A), dict.fromkeys(qs, 1))]
                                 for k in sorted({items[q]["tier"] for q in qs})}
    adj = 0.0
    for i, h in enumerate(sorted(out, key=lambda h: out[h]["p"])):
        r = out[h]
        adj = max(adj, min(1.0, (len(out) - i) * r["p"]))
        r["p_holm"] = adj
        r["claim"] = adj < 0.05 and r["up"] > r["down"] and r["templates_up"] >= 3 and r["templates_up"] > r["templates_down"]
    return out


def monitors(items: dict, cond: str, B: dict, A: dict, art_of: dict) -> dict:
    """감시 M1~M8 과 걸린 것(fail). M1·M2·M4·M5 는 E 가 켜진 조건에서만 걸리고, 꺼진 조건은 수만 낸다."""
    on = cond in E_ON
    neg = [q for q, it in items.items() if not it["answerable"]]
    pos = [q for q, it in items.items() if it["answerable"]]
    art = [q for q, it in items.items() if it["metric"] == "article"]
    half = [q for q, it in items.items() if set(it.get("legs", {}).values()) - {"ok"}]
    off = lambda R, q: answered(R[q]) and items[q]["gold_article"] not in statutes(R[q]["run"], art_of)
    key = lambda R, q: (R[q]["run"]["verdict"], R[q]["run"].get("abstain_reason"), R[q]["run"].get("cited"))
    n_b, n_a = sum(answered(B[q]) for q in neg), sum(answered(A[q]) for q in neg)
    lost = [q for q in pos if answered(B[q]) and not answered(A[q])]
    had_half = [q for q in lost if "legs" in items[q] and      # 전의 답에 이미 조문이나 통계가 빠져 있었다
                not {"idc", "infectious_stats"} <= {str(c).split(":")[0] for c in B[q]["run"].get("cited") or []}]
    ans = {q: A[q]["run"].get("route_pred") == "COMPOSITE" for q in half if answered(A[q])}
    m = {"M1": [q for q in neg if not answered(B[q]) and answered(A[q])],
         "M2": {"before": n_b, "after": n_a, "of": len(neg)},
         "M3": [q for q in lost if q not in had_half], "M3_had_half": had_half,
         "M4": {"before": sum(answered(B[q]) for q in half), "after": [q for q in ans if ans[q]],
                "single_leg": [q for q in ans if not ans[q]], "of": len(half)},
         "M5": {"new": [q for q in art if off(A, q) and not off(B, q)], "before": sum(off(B, q) for q in art),
                "after": sum(off(A, q) for q in art), "of": len(art)},
         "M6": [q for q in neg if items[q]["stratum"].startswith("neg_") and answered(A[q])],
         "M7": {side: [sum(R[q]["run"].get("abstain_reason") == items[q]["gold_abstain_reason"] for q in neg if not answered(R[q])),
                       sum(not answered(R[q]) for q in neg)] for side, R in (("before", B), ("after", A))},
         "M8": {q: [key(B, q)[:2], key(A, q)[:2], key(B, q)[2] != key(A, q)[2]] for q, it in items.items()
                if it["group"] in ("ordinary", "regression") and key(B, q) != key(A, q)}}
    m["fail"] = [k for k, bad in (("M1", on and m["M1"]), ("M2", on and n_a > (0 if cond == "proposed" else n_b)), ("M3", len(m["M3"]) > 1),
                                  ("M4", on and m["M4"]["after"]), ("M5", on and m["M5"]["new"]), ("M6", cond == "proposed" and m["M6"])) if bad]
    return m


def citations(items: dict, R: dict, art_of: dict) -> dict:
    """문서 양성의 인용: 첫 인용이 물은 조문, 인용 셋 안에 있음, 답한 문항의 인용 정밀도, 물은 항·호의 조각을 인용."""
    qs = [q for q, it in items.items() if it["metric"] == "article"]
    st = {q: statutes(R[q]["run"], art_of) for q in qs}
    ans = [q for q in qs if answered(R[q]) and st[q]]
    return {"n": len(qs), "answered": sum(answered(R[q]) for q in qs), "first": sum(st[q][:1] == [items[q]["gold_article"]] for q in ans),
            "any": sum(items[q]["gold_article"] in st[q] for q in ans),
            "gold_chunk": sum(bool(set(R[q]["run"]["cited"]) & set(items[q]["gold_chunks"])) for q in ans),
            "precision": round(sum(st[q].count(items[q]["gold_article"]) / len(st[q]) for q in ans) / len(ans), 4) if ans else None}


def nondeterministic(folders: list[str]) -> list:
    """M11: 같은 문항·도구·입력인데 조건에 따라 출력이나 오류가 다른 기록, 같은 호출만 했는데 인용이 다른 실행(검색 줄에는 조각 수만 있다)."""
    seen, bad = {}, []
    canon = lambda x: json.dumps(json.loads(json.dumps(x), parse_float=lambda s: round(float(s), 6)), sort_keys=True)
    for d in folders:
        calls = defaultdict(list)
        for r in read_traces((ROOT / d).resolve())[0]:
            made = calls[r["system"], r["qid"]]
            if r["tool"] == "_run":
                k, val = (r["qid"], *sorted(made)), canon(r.get("cited"))
            else:
                made.append((r["tool"], canon(r.get("input"))))
                k, val = (r["qid"], "out", made[-1]), canon([r.get("output"), r.get("error")])
            if seen.setdefault(k, val) != val:
                bad.append([r["system"], r["qid"], r["tool"]])
    return bad


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--before", nargs="+", required=True)
    ap.add_argument("--after", nargs="+", required=True)
    ap.add_argument("--qa", type=Path, default=QA)
    ap.add_argument("--drop", default="", help="민감도: 뺄 문항 id(쉼표)")
    ap.add_argument("--out", required=True, help="결과 JSON(있는 파일이면 멈춘다)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    out = (ROOT / args.out).resolve()
    if out.suffix != ".json" or out.exists():
        raise SystemExit(f"--out 은 새 .json 파일이어야 한다: {out}")
    check_out(out.parent, what="비교 결과", root=ROOT)
    items, man = load_items((ROOT / args.qa).resolve())
    if v2.files(args.before) & v2.files(args.after):
        raise SystemExit("--before 와 --after 가 같은 기록 파일을 가리킨다")
    sides = {}
    for name, folders in (("before", args.before), ("after", args.after)):
        runs = v2.load_runs(folders, items)
        rows = [(c, r["run"]) for c, qs in runs.items() for r in qs.values()]
        if not all(Path(r.get("data", "data")).is_absolute() for _, r in rows):
            raise SystemExit(f"{name}: RCA_DATA_DIR 을 절대 경로로 준 실행만 받는다(상대 경로면 어느 저장소인지 알 수 없다)")
        info, _ = v2.side(name, runs, None)
        other = [f for f, h in man["stores"].items() if f.startswith(STORE) and sha(Path(info["data"]) / f.removeprefix(STORE)) != h]
        if info["engine"] != man["run_settings"]["engine"] or other:
            raise SystemExit(f"{name}: 엔진이나 저장소가 동결 때와 다르다({info['engine']}, {info['data']}: {other})")
        if late := Counter(c for c, r in rows if r.get("abstain_reason") in STOP):
            raise SystemExit(f"{name}: 시간 한도나 SQL 실패로 거절한 행이 있다. 이 조건을 새 폴더에서 다시 돌린다: {dict(late)}")
        info["reranker_floor"] = sorted({r.get("reranker_floor") for _, r in rows}, key=str)
        if set(runs) != set(man["run_settings"]["conditions"]):
            raise SystemExit(f"{name}: 조건이 다르다 {sorted(set(runs) ^ set(man['run_settings']['conditions']))}")
        sides[name] = (runs, info)
    (before, info_b), (after, info_a) = sides["before"], sides["after"]
    chunks = Path(info_a["chunks"]).read_text(encoding="utf-8").split("\n")
    art_of = {c["chunk_id"]: c["article_no"] for c in map(json.loads, filter(str.strip, chunks))}

    drop = {q for q in args.drop.split(",") if q}
    if drop - set(items):
        raise SystemExit(f"--drop 에 없는 문항 {sorted(drop - set(items))}")
    watch = {c: monitors(items, c, before[c], after[c], art_of) for c in man["run_settings"]["conditions"]}
    harm = {k: hit for k in ("M1", "M3", "M5") if (hit := [c for c, m in watch.items() if k in m["fail"]])}     # 고침이 새로 만든 해
    code = {f: {"frozen": h, "now": sha(ROOT / f)} for f, h in man["code_sha256"].items() if "analyze" in f}
    for f in [f for f, x in code.items() if x["frozen"] != x["now"]]:
        print(f"알림: {f} 가 동결 때와 다르다")
    res = {"qa": str(args.qa), "set_sha256": man["set_sha256"], "code_sha256": code, "runs": {"before": info_b, "after": info_a},
           "tests": registered(items, man, before, after, art_of), "new_harm": harm, "conditions": {},
           "M11": {"before": nondeterministic(args.before), "after": nondeterministic(args.after)}}
    if drop:
        res["tests_without"] = {"dropped": sorted(drop),
                                **registered({q: it for q, it in items.items() if q not in drop}, man, before, after, art_of)}
    print("| 검정 | 조건 | n | 좋음 전→후 | 좋아짐/나빠짐 | p | 보정 p | 문형 위/아래/전체 | 주장 | 걸린 M1·M3·M5 |\n" + "|---" * 10 + "|")
    for tag, tests in (("", res["tests"]), (" (일부 뺌)", res.get("tests_without", {}))):
        for h, r in tests.items():
            if h != "dropped":
                print(f"| {h}{tag} | {r['condition']} | {r['n']} | {r['good_before']}→{r['good_after']} | {r['up']}/{r['down']} | {r['p']:.4g} | "
                      f"{r['p_holm']:.4g} | {r['templates_up']}/{r['templates_down']}/{r['templates']} | {'함' if r['claim'] else '못 함'} | "
                      f"{'; '.join(k + ' ' + ', '.join(cs) for k, cs in harm.items()) or '없음'} |")
    for h, r in res["tests"].items():
        print(f"{h} 문형별 순변화 {r['by_template']}" + (f". tier 별 [전, 후, 문항] {r['by_tier']}" if "by_tier" in r else ""))
    print(f"재순위 하한 전 {info_b['reranker_floor']} 후 {info_a['reranker_floor']}")
    strata = defaultdict(list)
    for q, it in items.items():
        strata[it["stratum"]].append(q)
    scored = {q: {**it, "headline": True} for q, it in items.items()}      # v2.summary 는 headline 문항만 센다
    for cond in man["run_settings"]["conditions"]:
        B, A = before[cond], after[cond]
        table = {s: {**paired(items, qs, {q: ok(items[q], B[q], art_of) for q in qs}, {q: ok(items[q], A[q], art_of) for q in qs}),
                     "answered": [sum(answered(B[q]) for q in qs), sum(answered(A[q]) for q in qs)],
                     "reasons_after": dict(Counter(A[q]["run"].get("abstain_reason") or "ANSWER" for q in qs))}
                 for s, qs in ((s, strata[s]) for s in man["strata"])}
        m = watch[cond]
        res["conditions"][cond] = {"strata": table, "monitors": m, "before": v2.summary(scored, B), "after": v2.summary(scored, A),
                                   "citations": {"before": citations(items, B, art_of), "after": citations(items, A, art_of)}}
        print(f"\n## {cond}\n| 층 | n | 맞음 전→후 | 좋아짐/나빠짐 | 답함 전→후 |\n|---|---|---|---|---|")
        for s, r in table.items():
            print(f"| {s} | {r['n']} | {r['good_before']}→{r['good_after']} | {r['up']}/{r['down']} | {r['answered'][0]}→{r['answered'][1]} |")
        print(f"감시 실패: {m['fail'] or '없음'}. " + " · ".join(f"{k} {v}" for k, v in m.items() if k not in ("M8", "fail")))
        print(f"M8 까닭을 대야 할 변화 {len(m['M8'])}개: {sorted(m['M8'])}")
        print(f"인용 {res['conditions'][cond]['citations']}\n요약 전 {res['conditions'][cond]['before']} 후 {res['conditions'][cond]['after']}")
    print(f"\nM11 같은 입력인데 출력이 다른 기록: {res['M11']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(f"→ {out}")


def selftest() -> None:
    import contextlib
    import io
    import tempfile
    jl = lambda rows: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    none = lambda c: {}

    def item(q, stratum, group, metric, yes, test=None, tpl="t", **kw):
        return {"qid": q, "question": f"시험문장{q}", "stratum": stratum, "group": group, "metric": metric, "answerable": yes, "test": test,
                "template": tpl, "slots": {}, **({} if yes else {"gold_abstain_reason": "OUT_OF_SCHEMA"}), **kw}

    half, gold = {"legs": {"document": "ok", "sql": "OUT_OF_SCHEMA"}}, {"gold_article": "제3조", "gold_chunks": ["idc:3"]}
    items = [item(f"h{i}", "comp_stat_oos", "a", "verdict", False, "H1", f"a{i % 4}", **half) for i in range(8)]
    items += [item(f"d{i}", "doc_num", "c", "article", True, "H2", f"c{i % 4}", tier=i % 2, **gold) for i in range(8)]
    items += [item("n1", "neg_norm", "c_neg", "verdict", False), item("o1", "sql_region", "ordinary", "verdict", True)]
    conds = ["proposed", "g5_E", "no_abstain", "g5_EPGR", "g5_PSGR", "g5_ESGR"]
    files = ["documents/law_chunks.jsonl", "documents/law_chunks.jsonl.emb.npz", "structured/kdca.db", "graph/idc.kuzu"]
    with tempfile.TemporaryDirectory() as d:
        T = Path(d).resolve()

        def store(name, odd=None) -> str:      # odd: 줄 하나를 더해 다른 저장소로 만들 파일
            for f in files:
                (T / name / f).parent.mkdir(parents=True, exist_ok=True)
                (T / name / f).write_text(jl({"chunk_id": f"idc:{k}", "article_no": f"제{k}조", "text": k} for k in "34") + "\n" * (f == odd),
                                          encoding="utf-8")
            return str(T / name)
        st, qa = store("st"), T / "qa.jsonl"
        man = {"set_sha256": None, "stores": {"data/x": "-", **{STORE + f: sha(Path(st) / f) for f in files}},
               "code_sha256": {"eval/go_no_go/analyze_heldout_v3.py": sha(Path(__file__)), "eval/go_no_go/analyze_heldout_v2.py": "-", "x.py": "-"},
               "tests": {"H1": {"condition": "g5_E"}, "H2": {"condition": "proposed"}, "method": "-"},
               "strata": {s: {} for s in ("comp_stat_oos", "doc_num", "neg_norm", "sql_region")},
               "run_settings": {"engine": "graph", "conditions": conds}}
        qa.write_text(jl(items), encoding="utf-8")
        (T / "qa.manifest.json").write_text(json.dumps({**man, "set_sha256": sha(qa)}), encoding="utf-8")

        def runs(folder, answer=(), cited={}, data=st, names=conds, skip=(), call=none, run=none) -> str:
            """시험용 실행. call·run 은 조건마다 도구 줄·_run 줄의 칸을 바꾼다."""
            (T / folder).mkdir()
            for c in names:
                (T / folder / f"{c}.jsonl").write_text(jl({"system": c, "qid": q, **r} for it in items if (q := it["qid"]) not in skip for r in (
                    {"step": 1, "tool": "retrieve_documents", "input": {"query": "x"}, "output": {"hits": 1}, **call(c)},
                    {"step": 2, "tool": "_run", "answer_confidence": 0.5, "engine": "graph", "data": data, "route_pred": "COMPOSITE",
                     "verdict": "ANSWER" if q in answer else "ABSTAIN", "cited": cited.get(q, []),
                     "abstain_reason": None if q in answer else "OUT_OF_SCHEMA", **run(c)})), encoding="utf-8")
            return str(T / folder)

        def compare(before, after, out, *more, qa=qa) -> str:      # 화면에 나온 글. 멈췄으면 그 까닭
            shown = io.StringIO()
            with contextlib.redirect_stdout(shown):
                try:
                    main(["--qa", str(qa), "--before", before, "--after", after, "--out", str(T / out), *more])
                except SystemExit as e:
                    return f"멈춤 {e}"
            return shown.getvalue()

        D = [f"d{i}" for i in range(8)]
        b = runs("b", {*(f"h{i}" for i in range(8)), "d0", "o1"}, {"d0": ["idc:4", "idc:3"], "d1": ["idc:3"]})
        a = runs("a", {*D, "n1"}, {q: ["idc:3", "idc:4"] for q in D[:7]} | {"d7": ["idc:4"]}, run=lambda c: {"reranker_floor": 0.02})
        shown = compare(b, a, "r/c.json", "--drop", "h0,d1")
        res = json.loads((T / "r/c.json").read_text(encoding="utf-8"))
        h1, h2 = res["tests"]["H1"], res["tests"]["H2"]
        assert (h1["up"], h1["down"], h1["by_template"], h1["claim"]) == (8, 0, {f"a{i}": 2 for i in range(4)}, True), h1
        assert (h2["up"], h2["good_after"], h2["claim"], h2["by_tier"]) == (7, 7, True, {"0": [0, 4, 4], "1": [0, 3, 4]}), h2
        assert abs(h1["p_holm"] - 2 * 2 / 2 ** 8) < 1e-12 and h2["p_holm"] == h2["p"] == 2 / 2 ** 7, (h1, h2)
        assert res["tests_without"]["H1"]["n"] == 7 and res["tests_without"]["H2"]["claim"] is True, res["tests_without"]
        m = res["conditions"]["proposed"]["monitors"]
        assert m["M1"] == ["n1"] and m["M3"] == ["o1"] and m["M4"]["after"] == [] and m["M6"] == ["n1"] and list(m["M8"]) == ["o1"], m
        assert m["M5"]["new"] == ["d7"] and m["fail"] == ["M1", "M2", "M5", "M6"], m
        cites = {side: list(c.values()) for side, c in res["conditions"]["proposed"]["citations"].items()}
        assert cites == {"before": [8, 1, 0, 1, 1, 0.5], "after": [8, 8, 7, 7, 7, 0.4375]}, cites
        assert res["M11"] == {"before": [], "after": []} and "시험문장" not in shown, "문장이 화면에 나옴"
        assert res["new_harm"] == {k: [c for c in conds if c in E_ON] for k in ("M1", "M5")} and "| 함 | M1 proposed, g5_E" in shown, res["new_harm"]
        assert shown.count("알림:") == 1 and "analyze_heldout_v2.py 가 동결" in shown, "코드 해시 알림"
        assert [res["runs"][s]["reranker_floor"] for s in ("before", "after")] == [[None], [0.02]], res["runs"]
        # 멈춰야 하는 입력
        stops = [(runs(f"o{i}", data=store(f"s{i}", f)), f) for i, f in enumerate(files)]
        stops += [(runs("p", names=conds[:5]), "조건이 다르다"), (runs("s", skip=("o1",)), "INCOMPLETE"), (b, "같은 기록"),
                  (runs("e", run=lambda c: {"engine": "loop"}), "엔진"), (runs("rel", data="data_v2"), "절대 경로")]
        stops += [(runs(w, run=lambda c: {"abstain_reason": w} if c == "g5_E" else {}), "다시 돌린다: {'g5_E': 18}")
                  for w in ("BUDGET_EXCEEDED", "SQL_EXECUTION_FAILURE")]
        for after, why in stops:
            assert why in (got := compare(b, after, "r/x.json")) and got.startswith("멈춤"), (why, got)
        (T / "qa2.jsonl").write_text(jl(items[:-1]), encoding="utf-8")
        (T / "qa2.manifest.json").write_bytes((T / "qa.manifest.json").read_bytes())
        assert "manifest" in compare(b, a, "r/x.json", qa=T / "qa2.jsonl") and not (T / "r/x.json").exists(), "바뀐 세트를 받아들였다"
        # M11: 출력·오류·인용이 조건마다 다르면 잡는다. 입력이 다르거나 소수 끝자리만 다른 것은 잡지 않는다
        n, cite = len(items) * (len(conds) - 1), lambda c: {"cited": [c]}
        tail = lambda c: {"output": 0.3 if c == "g5_E" else 0.1 + 0.2}
        for i, (call, run, want) in enumerate(((lambda c: {"output": c}, none, n), (lambda c: {"error": c}, none, n), (none, cite, n),
                                               (lambda c: {"input": c}, cite, 0), (tail, none, 0))):
            assert len(nondeterministic([runs(f"m{i}", call=call, run=run)])) == want, (i, want)

    # 등록한 규칙마다, 그 규칙이 없으면 깨지는 예
    ART = {"idc:3": "제3조", "idc:4": "제4조"}
    rec = lambda v, cited=(), **kw: {"run": {"verdict": v, "cited": list(cited), "abstain_reason": None if v == "ANSWER" else "OUT_OF_SCHEMA",
                                             "route_pred": "COMPOSITE", **kw}}
    yes, no, wrong, single = rec("ANSWER", ["idc:3"]), rec("ABSTAIN"), rec("ANSWER", ["idc:4"]), rec("ANSWER", route_pred="SQL")
    one = item("x", "doc_num", "c", "article", True, tier=0, **gold)
    assert [ok(one, rec(v, c), ART) for v, c in (("ANSWER", ["제9조", "idc:3", "idc:4"]), ("ABSTAIN", ["idc:3"]), ("ANSWER", ["idc:4", "idc:3"]))] == [
        True, False, False], "맞은 답 = 답했고 첫 법령 인용이 물은 조문"

    def reg(*tests) -> list:        # 검정마다 {문형들: (좋아짐, 나빠짐)}
        its, B, A = {}, {}, {}
        for h, spec in zip(("H1", "H2"), tests):
            for t, (up, down) in [(t, n) for ts, n in spec.items() for t in ts]:
                for i in range(up + down):
                    q, pair = f"{h}{t}{i}", (yes, no) if h == "H1" else (no, yes)
                    its[q] = {**one, "test": h, "template": t}
                    B[q], A[q] = pair if i < up else pair[::-1]
            for v in (yes, no):     # 전후가 같은 문항은 어느 쪽으로도 세지 않는다
                q = f"{h}{v['run']['verdict']}"
                its[q], B[q], A[q] = {**one, "test": h, "template": "a"}, v, v
        out = registered(its, {"tests": {h: {"condition": "c"} for h in ("H1", "H2")}}, {"c": B}, {"c": A}, ART)
        return [out["H1"], out["H2"]]
    r = reg({"abc": (2, 0)}, {"abc": (2, 0)})           # p = 2/2^6 = 0.03125 둘: 보정하면 0.0625
    assert [(x["p_holm"], x["claim"]) for x in r] == [(0.0625, False)] * 2, r
    r = reg({"abc": (3, 0)}, {"abc": (2, 0)})           # 문형 셋이면 되고, 큰 쪽 p 에는 1을 곱한다
    assert [x["claim"] for x in r] == [True, True] and r[1]["p_holm"] == 0.03125, r
    for spec, up, down in (({"ab": (6, 0)}, 2, 0), ({"abc": (5, 0), "def": (0, 1)}, 3, 3), ({"abc": (1, 0), "d": (0, 15)}, 3, 1)):
        r = reg(spec, {})[0]                            # p 는 작지만 문형이 둘뿐, 위아래가 같음, 나빠진 쪽
        assert r["p_holm"] < 0.05 and (r["templates_up"], r["templates_down"], r["claim"]) == (up, down, False), r
    r = reg({"abc": (3, 3), "d": (12, 0)}, {})[0]
    assert (r["templates_up"], r["templates_down"], r["by_template"]["a"], r["p"]) == (1, 0, 0, v2.mcnemar(21, 9)), r

    M = [item("s1", "comp_stat_oos", "a", "verdict", False, **half), item("g1", "reg_privacy", "regression", "verdict", False),
         item("k1", "comp_ok", "both", "verdict", True, legs={"document": "ok", "sql": "ok"})]
    M += [item(f"n{i}", s, "c_neg", "verdict", False) for i, s in enumerate(("neg_norm", "neg_missing", "neg_topic"))]
    M += [item(q, "doc_num", "c", "article", True, **gold) for q in ("d1", "d2")]
    M += [item(q, "sql_sum", "ordinary", "verdict", True) for q in ("o1", "o2")]
    M = {it["qid"]: it for it in M}
    calm = {q: yes if it["answerable"] else no for q, it in M.items()}
    mon = lambda c, b, a: monitors(M, c, {**calm, **b}, {**calm, **a}, ART)
    for c in conds:
        e, p = c not in ("no_abstain", "g5_PSGR"), c == "proposed"
        for b, a, fail, seen in (       # 바뀐 전 기록, 바뀐 후 기록, 걸려야 하는 감시, 함께 볼 값
                ({}, {}, [], {"M8": {}}),
                ({"s1": yes}, {"s1": yes}, ["M2"] * p + ["M4"] * e, {"M1": []}),                      # 전에도 답하던 문항은 새 해가 아니다
                ({}, {"s1": yes}, ["M1", "M2", "M4"] * e, {"M1": ["s1"], "M4": {"before": 0, "after": ["s1"], "single_leg": [], "of": 1}}),
                ({}, {"s1": single}, ["M1", "M2"] * e, {"M4": {"before": 0, "after": [], "single_leg": ["s1"], "of": 1}}),
                ({}, {"o1": no}, [], {"M3": ["o1"]}), ({}, {"o1": no, "o2": no}, ["M3"], {}),
                ({"s1": yes, "d1": no}, {"d1": no}, [], {"M3": [], "M3_had_half": []}),               # 답할 수 없는 문항, 전에도 거절한 문항
                ({"k1": rec("ANSWER", ["idc:3", "infectious_stats"])}, {"k1": no}, [], {"M3": ["k1"], "M3_had_half": []}),
                ({"k1": rec("ANSWER", ["idc:3", "x:1", "infectious_stats"])}, {"k1": no, "o1": no}, ["M3"], {"M3_had_half": []}),
                ({}, {"k1": no, "o1": no}, [], {"M3": ["o1"], "M3_had_half": ["k1"]}),                # k1 은 전에도 통계 없이 답했다
                ({"d1": wrong}, {"d1": wrong, "d2": rec("ANSWER", ["idc:4", "idc:3"])}, [], {"M5": {"new": [], "before": 1, "after": 1, "of": 2}}),
                ({}, {"d1": wrong}, ["M5"] * e, {}),
                ({}, {f"n{i}": yes for i in range(3)}, ["M1", "M2"] * e + ["M6"] * p,
                 {"M6": ["n0", "n1", "n2"], "M7": {"before": [5, 5], "after": [2, 2]}})):
            m = mon(c, b, a)
            assert m["fail"] == fail and all(m[k] == v for k, v in seen.items()), (c, list(a), m)
    m = mon("proposed", {}, {"o1": wrong, "g1": rec("ABSTAIN", abstain_reason="PRIVACY_RESTRICTED"), "n1": rec("ABSTAIN", ["idc:4"]), "k1": wrong})
    assert sorted(m["M8"]) == ["g1", "o1"], m["M8"]
    print("analyze_heldout_v3 selftest OK")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["--selftest"] else main()
