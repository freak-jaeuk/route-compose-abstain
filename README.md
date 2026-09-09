# Route–Compose–Abstain (RCA)

> A multi-source question-answering platform that **selectively routes and composes**, per query,
> knowledge scattered across structured statistics · legal documents · a knowledge graph, and **abstains** when evidence is insufficient.

The domain is **infectious disease** (KDCA incidence statistics + 감염병예방법 (the Infectious Disease Control and Prevention Act) + a disease-grade / reporting-hierarchy graph). The architecture is domain-independent.

## Why

Ordinary RAG sends every query through the same vector search. On numeric/aggregation queries, relational queries, and queries the data has no answer to,
this produces wasted computation and plausible-sounding wrong answers. RCA calls only the sources a given query needs,
verifies the evidence per route, and then emits one of `ANSWER` / `CLARIFY` / `ABSTAIN`.

## Components

| Route | Backend | Queries handled | Example |
|---|---|---|---|
| SQL | SQLite (read-only) | numbers · aggregation · trends | "2023년 시도별 수두 발생 건수" (2023 chickenpox case counts by province) |
| Document | Qdrant + BM25(kiwi) + reranker | definitions · descriptions | "제2급감염병 신고 기한은?" (what is the reporting deadline for a Class 2 infectious disease?) |
| Graph | Ladybug (openCypher) | relations · hierarchy | "제8조의2가 시행령에 위임한 규정" (the provisions Article 8-2 delegates to the Enforcement Decree) |
| Composite | combination of the above | compound | "수두 신고기준 설명 + 최근 3년 추이" (explain the chickenpox reporting criteria + the last 3 years' trend) |
| Abstain | — | no evidence | "김철수 확진 여부" (whether a named individual is a confirmed case — PII) · "2030년 전망" (2030 outlook — out of range) |

## Data (all public)

| Store | Scale | Source |
|---|---|---|
| Structured | 15,360 rows (64 diseases × 2015~2026 × 20 regions), of which 600 are `-1` suppression sentinels | [KDCA Infectious Disease Portal](https://dportal.kdca.go.kr) |
| Document | 202 chunks of 감염병예방법 (the Act). The Enforcement Decree and Rules are fetched too, but feed the graph rather than document retrieval | [Korean Law Information Center](https://www.law.go.kr) |
| Graph | 285 nodes (213 articles · 68 diseases · 4 grades) · 260 edges, of which 125 are delegation | rule-based extraction from the statutes above (no LLM) |
| Join hub | 67 matched: 98.5% of the 68 statistical types, 76.1% of the statute's 88 enumerated types | `data/disease_hub.csv` |

## Running

```bash
pip install -r requirements.txt

# 1) Build the data (collect from public APIs → build the stores)
python scripts/fetch_kdca.py            # collect incidence statistics (sequential, ~20 min)
python scripts/fetch_law.py             # 3 statutes
python scripts/build_disease_hub.py     # join hub
python scripts/build_sqlite.py          # structured store
python scripts/build_document_chunks.py # document chunking
python scripts/build_graph.py           # knowledge graph

# 2) Demo server (the LLM is an OpenAI-compatible endpoint, default localhost:30070)
PYTHONPATH=src uvicorn rca.api:app --port 8000 --workers 1
#   → http://localhost:8000  (single-page UI)

# 3) Evaluation (60 items × abstention ON/OFF)
PYTHONPATH=src python eval/run_eval.py
python eval/analyze_eval.py

# check_paper_numbers.py runs on the committed traces alone.
# One check (gold re-derivation) additionally needs the structured store, which is
# not tracked — run scripts/build_sqlite.py first, or that one check is skipped.
python eval/check_paper_numbers.py
```

The LLM backbone switches between local and cloud through the `RCA_LLM_BASE` and `RCA_LLM_MODEL` environment variables. Retrieval and embedding are pinned to CPU.

## Evaluation — does abstention prevent wrong answers?

Same backbone, same retrieval, same router; only the abstention policy is toggled.
60 items (44 answerable + 16 unanswerable, 6 minimal-edit pairs). Every number here is
read from [eval/RESULTS.md](eval/RESULTS.md), which is generated from the traces.

| Condition | coverage | risk | abstention P | abstention R | AUROC↑ | AURC↓ |
|---|---|---|---|---|---|---|
| **abstention ON** | 0.583 | **0.114** | 0.480 | **0.750** | 0.759 | 0.146 |
| abstention OFF | 1.000 | 0.267 | — | — | **0.878** | **0.114** |

Abstention lowers operating-point risk from **0.267 → 0.114**
(paired bootstrap 95% CI [−0.264, −0.054], B=10,000; survives Holm correction over the
7 difference tests reported, of which 4 survive).

**It wins at the operating point and loses at ranking.** AUROC falls 0.878 → 0.759 and AURC
gets worse (0.114 → 0.146): refusing truncates the execution that produces the ranking
signal, so the logged confidence separates answerable from unanswerable queries *less* well.
Reporting accuracy alone hides this half of the picture.

Two results that cut against the system, both in [eval/RESULTS.md](eval/RESULTS.md):

- **The shipped configuration is dominated.** The evidence gate alone answers 41 of 60 at
  risk 0.098 — six more answers than the full five-gate policy, and *the same four* errors.
  The other four gates refuse 6 further queries, all gold-answerable, and prevent none.
- **A zero evidence count, read off the OFF condition alone, beats the policy.** It refuses
  15 queries of which 12 are truly unanswerable — precision 0.800 against the policy's 0.480
  at identical recall 0.750.

False refusals are 13 of 25 abstentions. Root-cause classification
([`eval/refusal_causes.py`](eval/refusal_causes.py)) finds the logged reason code names the
actual cause for only 9 of the 13 — a reason code tells you which gate fired, not why the
query reached that gate.

## Which gate actually does the work?

Five of the eight reason codes fire on this workload, so the full lattice is 2⁵ = 32
configurations = 1,920 query executions — computed exactly, no sampling
([`eval/shapley.py`](eval/shapley.py), traces in `eval/runs/shap5_*.jsonl`). The other three
codes were enabled in all 32 reruns and fired in none, so they are dummy players with φ = 0.

All columns give the effect on risk of **enabling** the trigger; negative = lowers risk.

| Trigger | Leave-one-out | **Shapley φ** |
|---|---|---|
| evidence gate | +0.014 | **−0.074** |
| router confidence | +0.012 | −0.036 |
| schema-range check | 0.000 | −0.032 |
| privacy screen | 0.000 | −0.015 |
| graph path check | 0.000 | +0.004 |
| **Σ** | +0.026 | **−0.152** |

Efficiency holds: Σφ = v(N) − v(∅) = 0.114 − 0.267 = −0.152.

**Leave-one-out reports exactly zero for three gates, and the wrong sign for the other two.**
Removing a trigger does not stop the query from being abstained; it only changes *which* gate
catches it. Drop `PRIVACY_RESTRICTED` and all of its items fall through to
`LOW_ROUTER_CONFIDENCE`; drop `OUT_OF_SCHEMA` and they fall through to
`INSUFFICIENT_EVIDENCE`. The answered sets come back byte-identical, which forces LOO = 0
exactly. Abstention triggers **cascade**, so one-at-a-time ablation measures a contribution
only when nothing downstream catches the query.

The evidence gate carries **48% of the total risk reduction** (φ = −0.074) while
leave-one-out gives it the opposite sign (+0.014).

## Documentation

| Document | Contents |
|---|---|
| [docs/TECHNICAL_OVERVIEW.md](docs/TECHNICAL_OVERVIEW.md) | Technical overview — flow · components · stack · "how this differs from ordinary RAG" |
| [ARCHITECTURE_v1.md](ARCHITECTURE_v1.md) | System design — trace schema · security boundary · ADRs |
| [docs/RESEARCH_PLAN_v2.md](docs/RESEARCH_PLAN_v2.md) | Research design — evaluation set · labeling · metrics (for the paper extension) |
| [eval/RESULTS.md](eval/RESULTS.md) | Measured results |

## Design points

- **Instrumentation first** — 1 tool call = 1 JSONL line. Every metric comes from this log and nowhere else.
- **A successful tool call ≠ sufficient evidence** — even when retrieval returns results, an answer is given only after the evidence gate is passed.
- **The graph is not built with an LLM** — the "법 제N조" ("Article N of the Act") delegations in the Enforcement Decree are extracted by regular expression (reproducibility).
- **Security is not negotiable** — SQL is read-only · SELECT-only · parameter-bound · whitelisted · PII-blocked.

## Notice

The output of this repository is **not medical or legal advice**; it is reference material grounded in public statistics and statutes. No personal data is handled.
Statute full texts are not redistributed but reproduced via `scripts/fetch_law.py` (source: 법제처 / Ministry of Government Legislation, KOGL).

## License

MIT (code) / data follows the license of each source.
