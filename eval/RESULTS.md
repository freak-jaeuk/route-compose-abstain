<!-- 자동 생성. 손으로 고치지 말 것. `python eval/make_results.py` 로 갱신한다. -->
# Evaluation results

60 audit questions over Korean public-health statistics and statutory text (44 answerable + 16 unanswerable). Generation is disabled throughout; the router is rule-based. Every number below is read from the artifacts in this directory, not typed in.

> Store provenance: the incidence table is built from the KDCA portal's *current* (EDW)
> endpoint. An earlier build read a deprecated view that stopped updating mid-2024 and
> returned zeros for 2025--2026; those zeros were an ingestion defect, not source
> semantics. All results here postdate the rebuild.

## 1. Abstention ON/OFF

| metric | abstention ON | abstention OFF | difference [95% CI] |
|---|---|---|---|
| **risk** | 0.114 | 0.267 | -0.152 [-0.264, -0.054] |
| coverage | 0.583 | 1.000 | -0.417 [-0.550, -0.300] |
| AURC↓ | 0.146 | 0.114 | +0.031 [+0.002, +0.071] |
| AUROC↑ | 0.759 | 0.878 | -0.119 [-0.211, -0.044] |
| abstention precision | 0.480 | 0.000 | +0.480 [+0.286, +0.682] |
| abstention recall | 0.750 | 0.000 | +0.750 [+0.524, +0.941] |

ON answers 35 of 60 with 4 harmful answers and 25 refusals (12 correct, 13 false). OFF answers all 60 and is wrong on 16.

**It wins at the operating point and loses at ranking.** Refusing truncates the execution that produces the ranking signal, so the logged confidence separates answerable from unanswerable queries *less* well under abstention.

An evidence count of zero, read off the OFF condition alone, refuses 15 queries of which 12 are truly unanswerable — precision 0.800 against the policy's 0.480 at identical recall 0.750. It catches the same set of unanswerable items at 3 false refusals rather than 13.

## 2. Gate contribution — three methods, three answers

| gate | n_T | u_T | recapture | log estimate | leave-one-out | Shapley | cluster CI |
|---|---:|---:|---:|---:|---:|---:|---|
| evidence gate | 6 | 1 | 1/6 | -0.008 | +0.014 | -0.074 | [-0.131, -0.022] |
| router conf. | 8 | 4 | 4/8 | -0.072 | +0.012 | -0.036 | [-0.084, +0.002] |
| schema range | 3 | 3 | 3/3 | -0.070 | +0.000 | -0.032 | [-0.065, +0.000] |
| privacy screen | 6 | 4 | 6/6 | -0.081 | +0.000 | -0.015 | [-0.036, +0.002] |
| graph path | 2 | 0 | 2/2 | +0.006 | +0.000 | +0.004 | [+0.000, +0.011] |
| **sum** | 25 | 12 | | -0.224 | +0.026 | -0.152 | |

v(∅) = 0.2667 (all gates off) and v(N) = 0.1143 (all on); efficiency holds, Σφ = v(N) − v(∅).

Leave-one-out reports exactly zero for 3 gates (schema range, privacy screen, graph path) and the wrong sign for 2 (evidence gate, router conf.). Full recapture forces LOO = 0 exactly: those gates' answered sets are byte-identical to the full configuration.

**The shipped configuration is dominated.** The evidence gate alone answers 41 of 60 with 4 harmful answers — the same 4 the full five-gate policy makes on 35. The other four gates refuse 6 further queries, all gold-answerable, and prevent no additional error.

### Safety / utility decomposition

| gate | φ on harmful-answer rate | φ on false-refusal rate |
|---|---:|---:|
| evidence gate | -0.0889 | +0.1364 |
| router conf. | -0.0556 | +0.1136 |
| schema range | -0.0333 | +0.0000 |
| privacy screen | -0.0222 | +0.0227 |
| graph path | +0.0000 | +0.0227 |

H moves 0.2667 → 0.0667 and F 0.0000 → 0.2955.

## 3. Multiplicity

| test | difference | p | Holm |
|---|---:|---:|---|
| AUROC, cited-source count | -0.1307 | 0.0009 | survives |
| risk difference | -0.1524 | 0.0047 | survives |
| AUROC difference | -0.1193 | 0.0069 | survives |
| AUROC, evidence count | -0.0682 | 0.0111 | survives |
| AURC difference | +0.0315 | 0.0670 | — |
| AUGRC difference | +0.0100 | 0.3414 | — |
| AUROC, router confidence | +0.0057 | 0.5402 | — |

Holm–Bonferroni over the family of 7 difference tests at α=0.05; 4 survive. p is the two-sided tail of the bootstrap distribution recentred on the observed estimate (B=10000, seed 0).

## 4. A reason code names the gate, not the cause

Trace-level classification of the 13 false refusals agrees with the logged code in 9 of 13. Root causes: retrieval_miss 5, router_no_match 4, router_wrong_path 2, policy_overmatch 2.

The conflation is recursive: our own first classifier reproduced it one level up and inverted the headline. A third instance sat in the data itself — the store was built from a deprecated portal view, which no trace could reveal and which the store-based label check agreed with for exactly as long as the store was wrong.

## 5. Stress set

100 questions templated over slots the audit set never touches, gold derived by rule rather than authored. 45 decisions match the rule-derived gold. Harmful answers: 12 under the full policy against 40 with abstention off; 43 false refusals. Reported per stratum and never pooled with the 60.

## Reproducibility

```
python eval/check_paper_numbers.py   # a fixed list of printed numbers, checked against the traces, gold and JSONs
python eval/make_results.py --check  # this file is current
```
`check_paper_numbers.py` is the authority. If it and this file disagree, this file is stale.
