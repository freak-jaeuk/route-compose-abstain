"""§5.1 의 7개 차이 검정에 Holm-Bonferroni 를 실제로 적용한다.

논문은 "AURC 는 이 절의 7개 검정에 대한 보정을 통과하지 못한다"고만 적고 보정을 돌리지
않았다. 그러면 리뷰어는 헤드라인인 AUROC 도 못 통과하는 것 아니냐고 묻는다. 돌려서 답한다.

각 검정의 ASL(achieved significance level)은 페어드 항목 부트스트랩 분포에서
    ASL = 2 * min( P(d* <= 0), P(d* >= 0) )
로 잡는다. 지표 정의는 bootstrap_ci / augrc / alt_signal_auroc 에서 그대로 가져온다 —
여기서 다시 구현하면 정의가 갈라져 비교가 무의미해진다.

    python eval/holm.py [--B 10000] [--seed 0]
"""
import argparse
import json
import random
import sys
from pathlib import Path

E = Path(__file__).resolve().parent
sys.path.insert(0, str(E))

from bootstrap_ci import load, metrics                      # noqa: E402
from alt_signal_auroc import auroc as alt_auroc, _yield     # noqa: E402
from augrc import augrc_of                                  # noqa: E402

ALPHA = 0.05


def alt_score(by, qid, which):
    rs = by[qid]
    run = next(r for r in rs if r.get("tool") == "_run")
    if which == "n_cited":
        return len(run.get("cited") or [])
    if which == "route_conf":
        return run.get("route_conf") or 0.0
    return sum(_yield(c) for c in rs if c.get("tool") not in ("_run", "route"))


def asl(draws):
    """구간 역산(interval-inversion) 양측 p. 백분위 구간이 0 을 배제하는 최소 alpha 다.

    2*min(le,ge)/B 이므로 얻을 수 있는 0 아닌 값은 2/B 의 배수다. min 이 0 이면
    참값은 이 표본으로 분해되지 않으므로 값이 아니라 상한 2/B 로 보고해야 한다.
    (예전에 여기서 1/B 로 clip 해 논문에 p=0.0001 을 인쇄했는데, 그건 이 추정량이
    낼 수 없는 값이다.)
    """
    n = len(draws)
    k = min(sum(1 for d in draws if d <= 0), sum(1 for d in draws if d >= 0))
    if k == 0:
        return 2.0 / n, True
    return min(1.0, 2.0 * k / n), False


def null_p(draws, obs):
    """귀무 중심 부트스트랩 검정. p = Pr(|d* - d_hat| >= |d_hat|).

    구간 역산 p 는 백분위 구간과의 쌍대성에서 나오지 검정 구성에서 나오지 않는다.
    부트스트랩 분포를 관측값만큼 평행이동해 H0: d=0 아래 분포로 쓰는 쪽이
    가설검정으로서 근거가 분명하다. 두 정의가 같은 판정을 주는지는 실측으로 본다.
    """
    n = len(draws)
    k = sum(1 for d in draws if abs(d - obs) >= abs(obs))
    if k == 0:
        return 1.0 / n, True
    return min(1.0, k / n), False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    gold, by = load()
    qids = sorted(set(by["proposed"]) & set(by["no_abstain"]))
    assert len(qids) == 60, len(qids)

    # 원자료를 qid -> 그 질의의 모든 trace 줄 로 다시 묶는다 (alt signal 용).
    raw = {}
    for name in ("proposed", "no_abstain"):
        d = {}
        for r in map(json.loads, open(E / "runs" / f"{name}.jsonl")):
            d.setdefault(r["qid"], []).append(r)
        raw[name] = d

    def d_metric(key, sample):
        return metrics(by["proposed"], sample, gold)[key] - metrics(by["no_abstain"], sample, gold)[key]

    def d_augrc(sample):
        return augrc_of("proposed", sample) - augrc_of("no_abstain", sample)

    def d_alt(which, sample):
        a = alt_auroc([(alt_score(raw["proposed"], q, which), gold[q]["answerable"]) for q in sample])
        b = alt_auroc([(alt_score(raw["no_abstain"], q, which), gold[q]["answerable"]) for q in sample])
        return a - b

    TESTS = [
        ("risk difference",            lambda s: d_metric("risk", s)),
        ("AURC difference",            lambda s: d_metric("aurc", s)),
        ("AUROC difference",           lambda s: d_metric("auroc", s)),
        ("AUGRC difference",           d_augrc),
        ("AUROC, cited-source count",  lambda s: d_alt("n_cited", s)),
        ("AUROC, evidence count",      lambda s: d_alt("tool_yield", s)),
        ("AUROC, router confidence",   lambda s: d_alt("route_conf", s)),
    ]

    samples = [[random.choice(qids) for _ in range(60)] for _ in range(args.B)]

    rows = []
    for name, fn in TESTS:
        obs = fn(qids)
        draws = [fn(s) for s in samples]
        p, bounded = asl(draws)
        np_, np_bounded = null_p(draws, obs)
        rows.append({"test": name, "observed": obs, "asl": p, "asl_is_upper_bound": bounded,
                     "null_p": np_, "null_p_is_upper_bound": np_bounded})

    # Holm-Bonferroni: p 오름차순, i 번째 임계값 alpha/(m-i), 처음 실패하는 곳에서 전부 중단.
    m = len(rows)

    def holm(key, flag):
        order = sorted(range(m), key=lambda i: rows[i][key])
        still = True
        for rank, i in enumerate(order):
            thr = ALPHA / (m - rank)
            rows[i][f"{flag}_threshold"] = thr
            rows[i][f"survives_holm_{flag}"] = still and rows[i][key] <= thr
            if not rows[i][f"survives_holm_{flag}"]:
                still = False
        return order

    order = holm("asl", "holm")
    holm("null_p", "nullholm")
    for r in rows:                       # 논문이 쓰는 이름은 하나로 유지
        r["holm_threshold"] = r["holm_threshold"]
        r["survives_holm"] = r["survives_holm_holm"]

    print(f"페어드 항목 부트스트랩 B={args.B}, seed={args.seed}, Holm m={m}, alpha={ALPHA}\n")
    print(f"{'test':28s} {'observed':>10s} {'구간역산p':>10s} {'통과':>5s} {'귀무중심p':>10s} {'통과':>5s}")
    for i in order:
        r = rows[i]
        m1 = "<" if r["asl_is_upper_bound"] else " "
        m2 = "<" if r["null_p_is_upper_bound"] else " "
        print(f"{r['test']:28s} {r['observed']:+10.4f} {m1}{r['asl']:9.4f} "
              f"{'YES' if r['survives_holm_holm'] else 'no':>5s} "
              f"{m2}{r['null_p']:9.4f} {'YES' if r['survives_holm_nullholm'] else 'no':>5s}")
    same = all(r["survives_holm_holm"] == r["survives_holm_nullholm"] for r in rows)
    print(f"\n두 정의의 Holm 판정 일치: {same}")

    out = E / "holm.json"
    out.write_text(json.dumps({"B": args.B, "seed": args.seed, "alpha": ALPHA,
                               "m": m, "resample": "paired item", "tests": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {out.name}")


if __name__ == "__main__":
    main()
