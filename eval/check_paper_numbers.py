"""논문·README 에 인쇄된 수치 중 정해 둔 목록을 커밋된 trace·gold·분석 JSON(있으면 스토어·청크·원자료 CSV)과 대조한다.

스토어나 gold 를 한 번 건드리면 논문의 여러 수치가 조용히 stale 이 된다
(u_T, evidence marginal, Shapley CI, false-refusal 수, LOO 부호). 실제로 두 번 그랬다:
gold 정정 때 한 번, 스토어를 폐기된 포털 뷰에서 현행 뷰로 옮겼을 때 또 한 번.
그 부류를 다시 놓치지 않기 위한 회귀 검사다. 새 실행 없이 커밋된 산출물(eval/runs, eval/qa,
eval/*.json, README·docs)을 읽는다. 스토어·문서 청크·data/raw CSV 는 추적하지 않으므로, 있으면
그것으로 검사하고 없으면 해당 검사를 '건너뜀'으로 보고한다.

    python eval/check_paper_numbers.py
"""
import collections
import json
import sys
from pathlib import Path

E = Path(__file__).resolve().parent
GOLD = {r["qid"]: r["answerable"] for r in map(json.loads, open(E / "qa/gold.jsonl"))}
N_ANS = sum(GOLD.values())
N_UNANS = len(GOLD) - N_ANS


def runs(name):
    """한 실행의 _run 종료 라인만."""
    return [r for r in map(json.loads, open(E / "runs" / f"{name}.jsonl"))
            if r.get("tool") == "_run"]


def answered(name):
    """(응답 수, 그중 gold-unanswerable 수)."""
    a = [r for r in runs(name) if r["verdict"] == "ANSWER"]
    return len(a), sum(1 for r in a if not GOLD[r["qid"]])


def main():
    fails = []
    skips = []

    def eq(label, got, want, nd=None):
        g = round(got, nd) if nd is not None else got
        if g != want:
            fails.append(f"{label}: 계산 {g!r} != 논문 {want!r}")

    eq("gold answerable", N_ANS, 44)
    eq("gold unanswerable", N_UNANS, 16)

    ans_on, harm_on = answered("proposed")
    ans_off, harm_off = answered("no_abstain")
    eq("ON answered", ans_on, 35)
    eq("ON harmful", harm_on, 4)
    eq("ON risk", harm_on / ans_on, 0.114, 3)
    eq("OFF risk", harm_off / ans_off, 0.267, 3)
    eq("risk difference", harm_on / ans_on - harm_off / ans_off, -0.152, 3)

    refused = [r for r in runs("proposed") if r["verdict"] != "ANSWER"]
    tp = [r for r in refused if not GOLD[r["qid"]]]
    eq("refused", len(refused), 25)
    eq("correct unanswerable refusals", len(tp), 12)
    eq("false refusals", len(refused) - len(tp), 13)
    eq("abstention precision", len(tp) / len(refused), 0.480, 3)
    eq("abstention recall", len(tp) / N_UNANS, 0.750, 3)

    # Table 2 의 n_T / u_T. 합이 25 / 12 여야 Table 1 과 어긋나지 않는다.
    n_t = collections.Counter(r["abstain_reason"] for r in refused)
    u_t = collections.Counter(r["abstain_reason"] for r in tp)
    for code, n, u in [("INSUFFICIENT_EVIDENCE", 6, 1), ("LOW_ROUTER_CONFIDENCE", 8, 4),
                       ("OUT_OF_SCHEMA", 3, 3), ("PRIVACY_RESTRICTED", 6, 4),
                       ("GRAPH_PATH_NOT_FOUND", 2, 0)]:
        eq(f"n_T[{code}]", n_t[code], n)
        eq(f"u_T[{code}]", u_t[code], u)
    eq("Σn_T", sum(n_t.values()), 25)
    eq("Σu_T", sum(u_t.values()), 12)

    # log-based estimator. 표에 인쇄된 것과 같은 '켜는' 규약이어야 한다.
    eq("Est[evidence]", 4 / 35 - (4 + u_t["INSUFFICIENT_EVIDENCE"]) / (35 + n_t["INSUFFICIENT_EVIDENCE"]),
       -0.008, 3)

    shap = json.load(open(E / "shapley5.json"))
    eq("Σφ (efficiency)", sum(shap["shapley"].values()), -0.152, 3)
    # LOO 는 v(N)-v(N∖{i}) 이므로 φ 와 같은 부호 규약이다. 예전에 여기서 뒤집혔다.
    eq("ΣLOO", sum(shap["leave_one_out"].values()), 0.026, 3)
    eq("LOO[evidence]", shap["leave_one_out"]["INSUFFICIENT_EVIDENCE"], 0.014, 3)
    eq("LOO[router]", shap["leave_one_out"]["LOW_ROUTER_CONFIDENCE"], 0.012, 3)
    a_loo, _ = answered("loo_insufficient_evidence")
    eq("evidence 제거 시 응답", a_loo, 40)

    # 논문이 인용하는 두 부트스트랩. 서로 다른 재표집이므로 섞이면 안 된다.
    cl = json.load(open(E / "shapley_cluster_bootstrap.json"))["result"]
    lo, hi = cl["INSUFFICIENT_EVIDENCE"]["ci"]
    eq("cluster CI[evidence] lo", lo, -0.131, 3)
    eq("cluster CI[evidence] hi", hi, -0.022, 3)
    it = json.load(open(E / "shapley5_bootstrap.json"))["result"]
    lo, hi = it["OUT_OF_SCHEMA"]["ci"]
    eq("item CI[schema] lo", lo, -0.065, 3)
    eq("item CI[schema] hi", hi, -0.008, 3)

    causes = json.load(open(E / "refusal_causes.json"))["false_refusals"]
    accurate = sum(1 for r in causes if (r["logged_reason"], r["root_cause"]) in {
        ("INSUFFICIENT_EVIDENCE", "retrieval_miss"), ("LOW_ROUTER_CONFIDENCE", "router_no_match")})
    eq("root-cause 분모", len(causes), 13)
    eq("root-cause 일치", accurate, 9)

    # evidence gate 단독이 shipped 를 지배한다는 §5.2 의 주장.
    a_e, h_e = answered("shap5_E")
    eq("evidence 단독 응답", a_e, 41)
    eq("evidence 단독 오답", h_e, 4)

    # Table 2 의 Est. 합. 추정량이 측정치를 1.5배 과대평가한다는 §5.2 주장의 근거.
    eq("ΣEst", sum(4 / 35 - (4 + u_t[c]) / (35 + n_t[c]) for c in n_t), -0.224, 3)

    # §5.2 recapture. LOO 가 정확히 0 인 게이트 ⟺ recapture 가 1 이라는 이분법.
    base = {r["qid"]: (r["verdict"], r["abstain_reason"]) for r in runs("proposed")}
    for code, want in [("OUT_OF_SCHEMA", (3, 3)), ("PRIVACY_RESTRICTED", (6, 6)),
                       ("GRAPH_PATH_NOT_FOUND", (2, 2)), ("INSUFFICIENT_EVIDENCE", (1, 6)),
                       ("LOW_ROUTER_CONFIDENCE", (4, 8))]:
        targets = [q for q, (v, c) in base.items() if v != "ANSWER" and c == code]
        off = {r["qid"]: r["verdict"] for r in runs(f"loo_{code.lower()}")}
        eq(f"recapture[{code}]", (sum(1 for q in targets if off[q] != "ANSWER"), len(targets)), want)

    # §5.1 의 evidence-count 베이스라인. recall 은 정책과 '동일'하다 — 한때 여기서
    # "better on both counts" 라고 썼는데 recall 은 양쪽 다 12/16 이다.
    ez = {r["qid"] for r in runs("no_abstain") if abs(r["answer_confidence"] - 0.5) < 1e-9}
    ez_tp = {q for q in ez if not GOLD[q]}
    eq("evidence-zero 거절 수", len(ez), 15)
    # 12/15 = 0.800 정확히 떨어진다.
    eq("evidence-zero precision", (len(ez_tp), len(ez)), (12, 15))
    if ez_tp != {r["qid"] for r in tp}:
        fails.append("evidence-zero 가 잡는 unanswerable 집합이 정책과 다르다 — §5.1 'same 12' 주장 붕괴")

    # §5.1 의 Holm 결과. AURC 는 통과하지 못하고 AUROC 는 통과한다는 것이 헤드라인 방어다.
    # 논문은 귀무중심 부트스트랩 검정을 인쇄한다. 구간 역산 p 도 같은 판정이어야 한다 —
    # 부록이 "nothing below turns on the choice" 라고 쓴다. (방향까지 주장하면 안 된다:
    # 구간 역산 p 는 작은 다섯 검정에서만 더 작고 큰 두 검정에서는 더 크다.)
    holm = {t["test"]: t for t in json.load(open(E / "holm.json"))["tests"]}
    for name, survives in [("AUROC difference", True), ("risk difference", True),
                           ("AUROC, cited-source count", True), ("AUROC, evidence count", True),
                           ("AURC difference", False), ("AUGRC difference", False),
                           ("AUROC, router confidence", False)]:
        eq(f"Holm[{name}]", holm[name]["survives_holm_nullholm"], survives)
        eq(f"Holm 구간역산[{name}]", holm[name]["survives_holm_holm"], survives)
    for name, p_val in [("AUROC, cited-source count", 0.0009), ("risk difference", 0.0047),
                        ("AUROC difference", 0.0069), ("AUROC, evidence count", 0.011),
                        ("AURC difference", 0.067), ("AUGRC difference", 0.341),
                        ("AUROC, router confidence", 0.540)]:
        eq(f"p[{name}]", holm[name]["null_p"], p_val, len(str(p_val).split(".")[1]))
    # 통과 4개는 실제 family 크기 7 에서만 성립한다. 한때 "m=13 까지 유지" 라고 인쇄했는데
    # 귀무중심 p 로 바꾼 뒤로는 m=8 부터 이미 3개로 준다 — 확대 주장은 다시 넣지 말 것.
    ps = sorted(t["null_p"] for t in holm.values())
    def n_surv(m):
        still, k = True, 0
        for r, pv in enumerate(ps):
            still = still and pv <= 0.05 / (m - r)
            k += still
        return k
    eq("Holm 통과수 (m=7)", n_surv(7), 4)
    eq("Holm 통과수 (m=8)", n_surv(8), 3)

    # Table 2 Rec. 열 (recapture). 완전 recapture 인 게이트가 정확히 LOO=0 인 게이트여야 한다.
    for code, want in [("OUT_OF_SCHEMA", (3, 3)), ("PRIVACY_RESTRICTED", (6, 6)),
                       ("GRAPH_PATH_NOT_FOUND", (2, 2)), ("INSUFFICIENT_EVIDENCE", (1, 6)),
                       ("LOW_ROUTER_CONFIDENCE", (4, 8))]:
        targets = [q for q, (v, c) in base.items() if v != "ANSWER" and c == code]
        off = {r["qid"]: r["verdict"] for r in runs(f"loo_{code.lower()}")}
        rec = (sum(1 for q in targets if off[q] != "ANSWER"), len(targets))
        full = rec[0] == rec[1]
        zero = abs(shap["leave_one_out"][code]) < 1e-12
        if full != zero:
            fails.append(f"App.mask 명제 위반 [{code}]: recapture={rec} 인데 LOO={shap['leave_one_out'][code]}")
    eq("ΣRec.", sum(1 for q, (v, c) in base.items() if v != "ANSWER"
                    and {r["qid"]: r["verdict"] for r in runs(f"loo_{c.lower()}")}[q] != "ANSWER"), 16)

    # App. regold: 규칙 재도출이 60개 중 58개에서 저자 라벨과 일치.
    # gold_rederive.py 는 스토어와 문서 청크를 읽는다. 둘 다 추적하지 않으므로(.gitignore)
    # 하나라도 없으면 건너뛴다. 아래 원자료 검사(data/raw CSV)도 같다. 나머지 검사는 커밋된
    # 산출물만으로 성립한다 -- 신선한 클론에서 이 스크립트가 실패부터 보여주면, 저장소가
    # 스스로 내세우는 검증 습관과 어긋난다.
    import subprocess
    store = E.parent / "data/structured/kdca.db"
    chunks = E.parent / "data/documents/law_chunks.jsonl"
    missing = [p.relative_to(E.parent).as_posix() for p in (store, chunks) if not p.exists()]
    if missing:
        skips.append((1, f"gold 재도출 — {', '.join(missing)} 없음 "
                         "(scripts/build_sqlite.py · scripts/build_document_chunks.py 실행 후 재검사)"))
    else:
        out = subprocess.run([sys.executable, str(E / "gold_rederive.py")],
                             capture_output=True, text=True).stdout
        if "agreement 58/60" not in out:
            fails.append(f"gold 재도출이 58/60 이 아니다: {out.splitlines()[0] if out else '(출력 없음)'}")

    # App. excl: 두 제외 시나리오의 risk/AUROC 차이.
    exc = json.load(open(E / "sensitivity.json"))
    eq("제외[g046] risk diff", exc["drop_corrected"]["on"]["risk"] - exc["drop_corrected"]["off"]["risk"], -0.154, 3)
    eq("제외[privacy] AUROC diff", exc["drop_privacy"]["on"]["auroc"] - exc["drop_privacy"]["off"]["auroc"], -0.163, 3)

    # App. config 의 출처 주장. 현행(EDW) 뷰는 (질병,연도)마다 20행을 빠짐없이 주고,
    # -1 은 그 20행 전부에 동시에 나타나며 카운트와 섞이지 않는다. 파생 잔여 칸이 없다.
    import csv
    raw = E.parent / "data/raw/kdca_infectious_region_edw.csv"
    if raw.is_file():
        cells = collections.defaultdict(dict)
        dashes = 0
        for r in csv.reader(open(raw)):
            if r and r[0].isdigit():
                dashes += r[5] in ("-", "")
                cells[(r[3], r[0])][r[4]] = int(r[5]) if r[5] not in ("-", "") else None
        eq("행 수 (64 x 12 x 20)", sum(len(v) for v in cells.values()), 15360)
        eq("빈칸/대시", dashes, 0)
        eq("모든 조합이 20행", {len(v) for v in cells.values()}, {20})
        neg = {k: v for k, v in cells.items() if any(x == -1 for x in v.values())}
        eq("-1 조합 수", len(neg), 30)
        eq("-1 이 20행 전부인 조합", sum(1 for v in neg.values() if all(x == -1 for x in v.values())), 30)
        eq("-1 이 나오는 마지막 연도", max(k[1] for k in neg), "2023")
        # 구 뷰와의 차이 — 논문 5.3 이 근거로 드는 사실.
        old = E.parent / "data/raw/kdca_infectious_region.csv"
        if old.is_file():
            o = {(r[3], r[0]): int(r[5]) for r in csv.reader(open(old))
                 if r and r[0].isdigit() and r[4] == "전국"}
            n = {k: v.get("전국") for k, v in cells.items()}
            same = [y for y in map(str, range(2015, 2024))
                    if all(o.get(k) == n[k] for k in n if k[1] == y and k in o)]
            eq("구 뷰와 완전 일치하는 연도", same, [str(y) for y in range(2015, 2024)])
            eq("구 뷰 2025 전국이 전부 0", {o[k] for k in o if k[1] == "2025"}, {0})
        else:
            skips.append((2, "구 뷰 대조 — data/raw/kdca_infectious_region.csv 없음 (scripts/fetch_kdca.py 실행 후 재검사)"))
    else:
        skips.append((8, "원자료 검사(구 뷰 대조 2건 포함) — data/raw/kdca_infectious_region_edw.csv 없음 "
                         "(scripts/fetch_kdca_edw.py 실행 후 재검사)"))

    # README 와 IMPLEMENTATION.md — 저장소의 첫 화면이다. 여기가 조용히 낡는 것이
    # 이 저장소에서 실제로 벌어진 일이다: EDW 재구축 뒤 README 만 넉 달 전 수치를
    # 그대로 들고 있었고, 아무 검사도 그걸 잡지 않았다. 이제 잡는다.
    rd = (E.parent / "README.md").read_text(encoding="utf-8")
    for want in ("0.583", "0.114", "0.267", "0.750", "0.759", "0.878", "0.146",
                 "0.480", "0.098", "15,360", "64 diseases", "20 regions",
                 "44 answerable + 16 unanswerable", "13 of 25", "9 of the 13",
                 "\u22120.074", "+0.014", "\u22120.152"):
        if want not in rd:
            fails.append(f"README 에 {want!r} 가 없다 — 산출물이 움직였는데 README 가 안 따라왔다")
    # 낡은 값은 문자열이 아니라 '구조화 스토어 줄' 안에서만 찾는다 -- "68 diseases" 는
    # 그래프 노드 줄에도 나오고 거기서는 맞는 수다.
    store_row = next((l for l in rd.splitlines() if l.startswith("| Structured")), "")
    for stale in ("14,226", "68 diseases", "18 regions"):
        if stale in store_row:
            fails.append(f"README 구조화 스토어 줄에 낡은 값 {stale!r} 이 남아 있다")
    for stale in ("0.600", "0.167", "0.625", "0.175", "14/24"):
        if stale in rd:
            fails.append(f"README 에 낡은 값 {stale!r} 이 남아 있다")
    impl = (E.parent / "docs/IMPLEMENTATION.md").read_text(encoding="utf-8")
    eq("IMPL gold 분할", f"{N_ANS} answerable + {N_UNANS} unanswerable" in impl, True)
    if "2,550 lines" in impl:
        fails.append("IMPLEMENTATION.md 가 아직 2,550 lines 라고 말한다")
    # README 와 같은 등급의 가드. EDW 재구축 때 README 만 고치고 여기를 빠뜨렸는데,
    # 이 검사가 README 의 구조화 스토어 줄만 보고 있어서 잡히지 않았다.
    impl_store = next((l for l in impl.splitlines() if l.startswith("| Data collection")), "")
    if not impl_store:
        fails.append("IMPLEMENTATION.md 에서 'Data collection' 줄을 못 찾았다 — 가드가 무력해진다")
    for stale in ("14,226", "68 diseases", "18 regions"):
        if stale in impl_store:
            fails.append(f"IMPLEMENTATION.md 데이터 수집 줄에 낡은 값 {stale!r} 이 남아 있다")
    for want in ("15,360", "64 diseases", "20 regions"):
        if want not in impl_store:
            fails.append(f"IMPLEMENTATION.md 데이터 수집 줄에 {want!r} 가 없다")

    # MCP 는 구현돼 있지 않다. 문서가 구현된 것처럼 말하면 안 된다.
    if list((E.parent / "src").rglob("*mcp*")):
        fails.append("src 에 mcp 파일이 생겼다 — 문서의 'not shipped' 를 갱신할 것")
    for f in ("ARCHITECTURE_v1.md", "docs/TECHNICAL_OVERVIEW.md"):
        if "MCP Tool Layer" in (E.parent / f).read_text(encoding="utf-8"):
            fails.append(f"{f} 가 MCP 를 구현된 계층으로 표기한다")

    # App. E: stress set 이 6개 stratum 은 설계대로(41/41), 6개는 깨진다(13/63).
    conf = json.load(open(E / "confirmation_summary.json"))
    eq("stress set n", conf["n"], 100)
    eq("stress set 정답", conf["per_stratum_correct"], 45)

    for n_, s_ in skips:
        print(f"건너뜀 {n_}건:", s_)
    if fails:
        print(f"실패 {len(fails)}건:")
        for f in fails:
            print("  -", f)
        return 1
    print("실행한 논문 수치 검사 전부 통과." + (f" (건너뛴 검사 {sum(n for n, _ in skips)}건)" if skips else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
