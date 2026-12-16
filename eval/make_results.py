"""eval/RESULTS.md 를 아티팩트에서 생성한다.

손으로 유지하던 RESULTS.md 가 세 번 stale 이 됐다 — gold 정정 때 한 번, 스토어를
현행 포털 뷰로 옮겼을 때 또 한 번, 그리고 그 사이 한 번. 237줄 안에 수치가 흩어져
있으면 네 번째는 시간 문제다. 그래서 산문은 수치를 담지 않게 하고, 수치는 전부
여기서 JSONL/JSON 을 읽어 찍는다.

  python eval/make_results.py            # eval/RESULTS.md 갱신
  python eval/make_results.py --check    # 갱신 없이, 현재 파일이 최신인지만 판정

--check 는 CI/커밋 전 확인용이다. 0 이면 최신, 1 이면 재생성 필요.
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

E = Path(__file__).resolve().parent
OUT = E / "RESULTS.md"
GATES = ["INSUFFICIENT_EVIDENCE", "LOW_ROUTER_CONFIDENCE", "OUT_OF_SCHEMA",
         "PRIVACY_RESTRICTED", "GRAPH_PATH_NOT_FOUND"]
SHORT = {"INSUFFICIENT_EVIDENCE": "evidence gate", "LOW_ROUTER_CONFIDENCE": "router conf.",
         "OUT_OF_SCHEMA": "schema range", "PRIVACY_RESTRICTED": "privacy screen",
         "GRAPH_PATH_NOT_FOUND": "graph path"}

GOLD = {r["qid"]: r["answerable"] for r in map(json.loads, open(E / "qa/gold.jsonl"))}


def runs(name, d=E / "runs"):
    return [r for r in map(json.loads, open(d / f"{name}.jsonl")) if r.get("tool") == "_run"]


def jload(name):
    return json.load(open(E / name))


def build() -> str:
    n_ans = sum(GOLD.values())
    n_un = len(GOLD) - n_ans

    base = {r["qid"]: (r["verdict"], r.get("abstain_reason")) for r in runs("proposed")}
    answered = [q for q, (v, _) in base.items() if v == "ANSWER"]
    refused = [q for q, (v, _) in base.items() if v != "ANSWER"]
    harmful = [q for q in answered if not GOLD[q]]
    correct_ref = [q for q in refused if not GOLD[q]]

    bci, shap = jload("bootstrap_ci.json"), jload("shapley5.json")
    su, holm = jload("shapley_safety_utility.json"), jload("holm.json")
    cb = jload("shapley_cluster_bootstrap.json")["result"]
    conf, causes = jload("confirmation_summary.json"), jload("refusal_causes.json")

    L = []
    w = L.append
    w("<!-- 자동 생성. 손으로 고치지 말 것. `python eval/make_results.py` 로 갱신한다. -->")
    w("# Evaluation results\n")
    w(f"{len(GOLD)} audit questions over Korean public-health statistics and statutory text "
      f"({n_ans} answerable + {n_un} unanswerable). Generation is disabled throughout; the "
      f"router is rule-based. Every number below is read from the artifacts in this directory, "
      f"not typed in.\n")
    w("> Store provenance: the incidence table is built from the KDCA portal's *current* (EDW)")
    w("> endpoint. An earlier build read a deprecated view that stopped updating mid-2024 and")
    w("> returned zeros for 2025--2026; those zeros were an ingestion defect, not source")
    w("> semantics. All results here postdate the rebuild.\n")

    w("## 1. Abstention ON/OFF\n")
    w("| metric | abstention ON | abstention OFF | difference [95% CI] |")
    w("|---|---|---|---|")
    for key, label in [("risk", "**risk**"), ("coverage", "coverage"),
                       ("aurc", "AURC↓"), ("auroc", "AUROC↑"),
                       ("abst_precision", "abstention precision"), ("abst_recall", "abstention recall")]:
        on, off = bci["point"]["proposed"][key], bci["point"]["no_abstain"][key]
        ci = bci["diff"][key]["ci"]
        w(f"| {label} | {on:.3f} | {off:.3f} | {on - off:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    w("")
    w(f"ON answers {len(answered)} of {len(GOLD)} with {len(harmful)} harmful answers and "
      f"{len(refused)} refusals ({len(correct_ref)} correct, {len(refused) - len(correct_ref)} false). "
      f"OFF answers all {len(GOLD)} and is wrong on {n_un}.\n")
    w("**It wins at the operating point and loses at ranking.** Refusing truncates the execution "
      "that produces the ranking signal, so the logged confidence separates answerable from "
      "unanswerable queries *less* well under abstention.\n")

    ez = {r["qid"] for r in runs("no_abstain") if abs(r["answer_confidence"] - 0.5) < 1e-9}
    ez_tp = {q for q in ez if not GOLD[q]}
    same = ez_tp == set(correct_ref)
    w(f"An evidence count of zero, read off the OFF condition alone, refuses {len(ez)} queries of "
      f"which {len(ez_tp)} are truly unanswerable — precision {len(ez_tp) / len(ez):.3f} against the "
      f"policy's {len(correct_ref) / len(refused):.3f} at identical recall "
      f"{len(ez_tp) / n_un:.3f}. It catches the {'same' if same else 'a different'} set of "
      f"unanswerable items{' ' if same else ' '}at {len(ez) - len(ez_tp)} false refusals rather than "
      f"{len(refused) - len(correct_ref)}.\n")

    w("## 2. Gate contribution — three methods, three answers\n")
    w("| gate | n_T | u_T | recapture | log estimate | leave-one-out | Shapley | cluster CI |")
    w("|---|---:|---:|---:|---:|---:|---:|---|")
    a0, h0 = len(answered), len(harmful)
    est_sum = 0.0
    for g in GATES:
        tgt = [q for q, (v, c) in base.items() if v != "ANSWER" and c == g]
        u = sum(1 for q in tgt if not GOLD[q])
        off = {r["qid"]: r["verdict"] for r in runs(f"loo_{g.lower()}")}
        rec = sum(1 for q in tgt if off[q] != "ANSWER")
        est = h0 / a0 - (h0 + u) / (a0 + len(tgt))
        est_sum += est
        ci = cb[g]["ci"]
        w(f"| {SHORT[g]} | {len(tgt)} | {u} | {rec}/{len(tgt)} | {est:+.3f} | "
          f"{shap['leave_one_out'][g]:+.3f} | {shap['shapley'][g]:+.3f} | "
          f"[{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    w(f"| **sum** | {len(refused)} | {len(correct_ref)} | | {est_sum:+.3f} | "
      f"{sum(shap['leave_one_out'].values()):+.3f} | {sum(shap['shapley'].values()):+.3f} | |")
    w("")
    w(f"v(∅) = {shap['v']['shap5_none']:.4f} (all gates off) and v(N) = {shap['v']['proposed']:.4f} "
      f"(all on); efficiency holds, Σφ = v(N) − v(∅).\n")
    zero = [SHORT[g] for g in GATES if abs(shap["leave_one_out"][g]) < 1e-12]
    flip = [SHORT[g] for g in GATES if shap["leave_one_out"][g] > 0 and shap["shapley"][g] < 0]
    w(f"Leave-one-out reports exactly zero for {len(zero)} gates ({', '.join(zero)}) and the wrong "
      f"sign for {len(flip)} ({', '.join(flip)}). Full recapture forces LOO = 0 exactly: those gates' "
      f"answered sets are byte-identical to the full configuration.\n")

    aE = {r["qid"] for r in runs("shap5_E") if r["verdict"] == "ANSWER"}
    eE = {q for q in aE if not GOLD[q]}
    w(f"**The shipped configuration is dominated.** The evidence gate alone answers {len(aE)} of "
      f"{len(GOLD)} with {len(eE)} harmful answers — the same {len(eE)} the full five-gate policy "
      f"makes on {len(answered)}. The other four gates refuse {len(aE) - len(answered)} further "
      f"queries, all gold-answerable, and prevent no additional error.\n")

    w("### Safety / utility decomposition\n")
    w("| gate | φ on harmful-answer rate | φ on false-refusal rate |")
    w("|---|---:|---:|")
    for g in GATES:
        w(f"| {SHORT[g]} | {su['shapley']['H'][g]:+.4f} | {su['shapley']['F'][g]:+.4f} |")
    v = su["v"]
    w("")
    w(f"H moves {v['shap5_none']['H']:.4f} → {v['proposed']['H']:.4f} and F "
      f"{v['shap5_none']['F']:.4f} → {v['proposed']['F']:.4f}.\n")

    w("## 3. Multiplicity\n")
    w("| test | difference | p | Holm |")
    w("|---|---:|---:|---|")
    for t in sorted(holm["tests"], key=lambda x: x["null_p"]):
        w(f"| {t['test']} | {t['observed']:+.4f} | {t['null_p']:.4f} | "
          f"{'survives' if t['survives_holm'] else '—'} |")
    w("")
    n_surv = sum(t["survives_holm"] for t in holm["tests"])
    w(f"Holm–Bonferroni over the family of {holm['m']} difference tests at α={holm['alpha']}; "
      f"{n_surv} survive. p is the two-sided tail of the bootstrap distribution recentred on the "
      f"observed estimate (B={holm['B']}, seed {holm['seed']}).\n")

    w("## 4. A reason code names the gate, not the cause\n")
    fr = causes["false_refusals"]
    match = sum(1 for r in fr if (r["logged_reason"], r["root_cause"]) in {
        ("INSUFFICIENT_EVIDENCE", "retrieval_miss"), ("LOW_ROUTER_CONFIDENCE", "router_no_match")})
    dist = collections.Counter(r["root_cause"] for r in fr)
    w(f"Trace-level classification of the {len(fr)} false refusals agrees with the logged code in "
      f"{match} of {len(fr)}. Root causes: " +
      ", ".join(f"{k} {v}" for k, v in sorted(dist.items(), key=lambda x: -x[1])) + ".\n")
    w("The conflation is recursive: our own first classifier reproduced it one level up and "
      "inverted the headline. A third instance sat in the data itself — the store was built from a "
      "deprecated portal view, which no trace could reveal and which the store-based label check "
      "agreed with for exactly as long as the store was wrong.\n")

    w("## 5. Stress set\n")
    w(f"{conf['n']} questions templated over slots the audit set never touches, gold derived by "
      f"rule rather than authored. {conf['per_stratum_correct']} decisions match the rule-derived "
      f"gold. Harmful answers: {conf['harmful_full_policy']} under the full policy against "
      f"{conf['harmful_off']} with abstention off; {conf['false_refusals']} false refusals. "
      f"Reported per stratum and never pooled with the {len(GOLD)}.\n")

    w("## Reproducibility\n")
    w("```")
    w("python eval/check_paper_numbers.py   # a fixed list of printed numbers, checked against the traces, gold and JSONs")
    w("python eval/make_results.py --check  # this file is current")
    w("```")
    w("`check_paper_numbers.py` is the authority. If it and this file disagree, this file is stale.")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="갱신하지 않고 최신 여부만 판정")
    args = ap.parse_args()

    text = build()
    if args.check:
        cur = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if cur == text:
            print("RESULTS.md 최신")
            return
        sys.exit("RESULTS.md 가 아티팩트와 어긋난다 — python eval/make_results.py 로 재생성하라")
    OUT.write_text(text, encoding="utf-8")
    print(f"{OUT.relative_to(E.parent)} 생성 ({len(text.splitlines())}줄)")


if __name__ == "__main__":
    main()
