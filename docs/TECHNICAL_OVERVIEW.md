# Technical Overview — Route·Compose·Abstain (Infectious Disease Domain)

> ⚠️ **Read with [IMPLEMENTATION.md](IMPLEMENTATION.md).** This overview was first written while v0.1 was being built,
> as a description of the finished target state, and several parts of that target were never built. It has since been
> corrected to describe what the code does. Parts that were designed but not built are kept, marked
> **Planned, not built**.

---

## 0. One-line definition

> A multi-source question answering platform that, for knowledge scattered across heterogeneous public data (structured statistics · legal documents · knowledge graph), picks a source for each query, runs only that plan, and declines to answer when evidence is missing.

The domain is **infectious disease**: KDCA incidence statistics (SQL) + 감염병예방법 (Infectious Disease Control and Prevention Act) (documents) + a knowledge graph of the articles of the Act and its 시행령 (Enforcement Decree), and of disease grades. The orchestration is not tied to this domain in principle, but the shipped rules (router patterns, query parser, graph templates) are written for it, and no second domain has been tried.

**The core claim in one sentence**: a single retrieval path, or always calling every tool, is inefficient and hard to trust in an environment where structured, unstructured, and relational data are mixed. It is better to pick a path per query, check evidence per path, and abstain when you cannot. The shipped evaluation tests only the abstention half of this claim: routing is held fixed and only the abstention policy varies.

---

## 1. End-to-end flow (query → response)

```
User query
  │
  ▼
PII screen          Person-identifying query patterns (regex) → ABSTAIN(PRIVACY_RESTRICTED)
  │
  ▼
Router (5-way)      SQL │ DOCUMENT │ GRAPH │ COMPOSITE │ ABSTAIN  + confidence
  │                 Rules in the evaluation; LLM few-shot with a rule fallback in the demo server.
  │                 Route ABSTAIN or confidence < 0.5 → ABSTAIN(LOW_ROUTER_CONFIDENCE)
  ▼
Fixed plan          One leg per route. COMPOSITE = the document leg, then the SQL leg, both on the whole question
  │
  ▼
Tools               query_structured_data │ retrieve_documents │ query_knowledge_graph
  │                 (each call writes 1 trace JSONL line when it ends, also on exceptions)
  │                 Before each leg: 180-second deadline check. A leg that finds nothing, a SQL question that names
  │                 no known disease and no grade (제1급–제4급) but has a word ending in a disease suffix (감염병·
  │                 감염증·바이러스·병·열·증), or a SQL tool error (SqlError) → ABSTAIN(its reason code). Other unknown
  │                 names are dropped (IMPLEMENTATION.md §7). Other exceptions propagate
  ▼
Evidence gate       No evidence collected → ABSTAIN(INSUFFICIENT_EVIDENCE)
  │
  ▼
Answer              Demo: LLM answer from the evidence. Evaluation: verdict + heuristic confidence, no answer text
```

Each gate acts only when it is enabled. With a gate off, the query goes on: a router ABSTAIN is sent down the document path, an expired deadline skips the remaining legs and the run goes to the evidence gate with what it has, and without the evidence gate a run can answer with no evidence. The SQL tool also runs the privacy patterns itself before every query, so with the privacy gate off a matching question still gets no SQL result.

The response of the demo API carries the question, route and route confidence, verdict, whether the answer is only the evidence list because the LLM was unreachable or gave a malformed reply (`degraded`), answer, abstain reason, confidence, cited source IDs, the evidence list, the elapsed time, and a disclaimer.

**Planned, not built:** a separate Query Analyzer stage; decomposing COMPOSITE queries into sub-queries; a Verifier with a cross-source conflict check; the `CLARIFY` verdict; tool retries and fallback paths; a cost summary in the response.

The 5 core design principles, as built:

| Principle | Meaning |
|---|---|
| Instrumentation first | Every tool call writes 1 trace JSONL line. The routing and abstention metrics are computed from this log joined with the gold labels |
| Abstention is not failure | ABSTAIN is a normal terminal state and is preferred over an answer without evidence (`CLARIFY` is planned, not built) |
| One runtime for every condition | Every evaluation condition runs the same rule router and retrievers, with no LLM; only the set of enabled abstention gates differs |
| Conditions are config | A condition is a parameter of the engine (`run_query_graph`, or the reference `run_query`: the set of enabled gates, passed through the graph's config), not an `if system==...` branch |
| Embedded first | SQLite, Ladybug and an in-memory NumPy index: the stores need no server. The demo server calls an OpenAI-compatible LLM server when one is reachable. Data collection and the first model download need the network (`docs.py` defaults to offline; see the README) |

---

## 2. Data layer — three stores, one disease vocabulary

| Path | Store | Source | Where diseases appear |
|---|---|---|---|
| Structured | SQLite (embedded, read-only) | KDCA infectious disease portal, current (EDW) regional incidence view (`scripts/fetch_kdca_edw.py`) | `disease` column (year × province × disease × cases) |
| Unstructured | In-memory NumPy dense index + BM25 | 감염병예방법 only (법제처 API — Ministry of Government Legislation); the 시행령 feeds the graph, and the 시행규칙 (Enforcement Rule) is fetched but unused | Article titles and bodies |
| Graph | Ladybug (embedded Cypher) | Articles of the Act and the Decree + the grade of each statistical disease | `DiseaseType` nodes |

The link between the stores is the **join hub** `data/disease_hub.csv`: 68 rows, one per statistical disease code, with columns `(disease, law_grade, stat_code, stat_grade, surveillance, matched)`. 67 rows are matched to a statutory grade. The hub is build-time metadata. Its disease names become the graph's `DiseaseType` nodes, and those node names are the vocabulary the query parser uses to put a disease filter on SQL queries; the build also loads the hub into SQLite for integrity checks. Documents are searched by the question text, with no entity linking.

The hub stores the statutory grade, not the statute's own disease name, and several statistical types map to one statutory type (e.g. 매독(1기) … 매독(잠복) → 매독). 64 of the 68 codes have rows in the statistics table. The hub is generated by `scripts/build_disease_hub.py` from `data/law/law_grade_diseases.json` (the grade lists of 제2조, Article 2; the code that produced this file is not in the repository, and `data/law/` is gitignored) and from the portal's code table `data/raw/code_grade.json` (saved by hand from the portal's option list and committed; `scripts/fetch_kdca_edw.py` reads it too).

One piece of structure: the statistics cover grades 1–3 only. Grade-4 diseases are under 표본감시 (sentinel surveillance) and reported separately, so a question about them can be answered only from the statute text.

**Planned, not built:** resolving one disease across all three stores at query time (for example, linking the statute's name for a disease to its statistical codes).

---

## 3. Router

The router classifies a query into 5 paths and emits a confidence. There is no fine-tuning.

| Variant | Implementation | Status |
|---|---|---|
| `rules` | keyword counts per route: no keyword → ABSTAIN (0.25); SQL and DOCUMENT keywords together → COMPOSITE (0.6); otherwise the route with the most hits, confidence 0.55 + 0.15 per hit, at most 0.9 | built; the only router the evaluation uses |
| `llm` | few-shot; the reply is free text, the route is read from the span between its first `{` and its last `}`, and unknown routes become ABSTAIN (no schema-constrained output) | built; demo server only, with a fallback to `rules` |
| `encoder` | bge-m3 embedding → logistic regression | planned, not built |
| `oracle` | gold labels injected | planned, not built |

Intended routing criteria, applied in order when they conflict (the labeling criteria of [RESEARCH_PLAN_v2.md](RESEARCH_PLAN_v2.md) §3.2). The shipped rule router does not apply them: it counts keywords (see the table) and disagrees with the gold `route_label` on 17 of the 60 items; for example "2030년 시도별 수두 발생 전망치를 알려줘" (gold ABSTAIN) goes to SQL. The demo's LLM router gets a similar, unordered list in its prompt.
1. If the answer comes only from an **aggregation of statistical values**, SQL ("2023년 시도별 수두 발생 건수" — 2023 chickenpox case counts by province)
2. If the answer comes only from **the wording of an article**, DOCUMENT ("결핵의 신고 기한은?" — what is the notification deadline for tuberculosis?)
3. If the answer requires a **relation path between two entities**, GRAPH ("제8조의2가 시행령에 위임한 규정은?" — which provisions of the Enforcement Decree implement the delegation in Article 8-2?)
4. If two or more of the above are all needed, COMPOSITE
5. If the evidence exists nowhere, ABSTAIN

If the router returns ABSTAIN, or its confidence is below a fixed threshold (0.5; not calibrated, and there is no dev split), the system abstains with `LOW_ROUTER_CONFIDENCE`. With the rule router every other route has a confidence of at least 0.6, so in the evaluation this gate fires exactly when no keyword matched. With the gate off, a router ABSTAIN goes down the document path.

---

## 4. SQL path — security controls

Natural language is never turned directly into SQL. It goes through an intermediate representation (QuerySpec).

```
Natural language query
  → Build a QuerySpec by rules (disease, years, regions, aggregation; no LLM)
  → Validate it against the whitelists
  → Generate parameter-bound SQL (SELECT only)
  → Read-only execution
  → No rows, or every count zero → treated as missing evidence
```

Security controls:

| Control | Implementation |
|---|---|
| Read-only | SQLite `file:db?mode=ro` |
| SELECT only | The QuerySpec→SQL generator emits SELECT only. There is no free-form SQL execution path |
| Multi-statement blocking | Rejected if the generated SQL contains a semicolon |
| Whitelist | QuerySpec values outside the schema (disease, grade, region, year; more than 20 regions) get `OUT_OF_SCHEMA`; tables and columns are fixed in the generator. The rule parser fills a QuerySpec only with disease names from the graph (68; four of them, 매독(1기)·매독(2기)·매독(3기)·매독(잠복), are not in the store and fail this check), the 17 province names, years and one of three aggregations, and never sets a grade; other names in the question are dropped before this check (IMPLEMENTATION.md §7) |
| Parameter binding | Values are 100% bound. String concatenation is forbidden |
| PII screen | Person-identifying query patterns (regex) → `PRIVACY_RESTRICTED` |
| Result size | The parser requests three aggregate shapes (sum, by_year, by_region); a fourth, `raw`, is capped at 500 rows, and only direct callers of `sql.py` can request it. At most 20 regions per QuerySpec |

**Planned, not built:** a statement timeout; validating result values (the portal's `-1` placeholder currently passes, see IMPLEMENTATION.md §7).

The public infectious disease statistics are aggregates, so there are 0 personal-data columns. PII control is therefore **demonstrated through query blocking**: a person-identifying question such as "김철수 확진 여부" (whether a named individual is a confirmed case) matches a pattern and is refused before any store is queried. The screen is a set of patterns, not a guarantee: "환자 홍길동의 진단 이력" (the diagnosis history of patient 홍길동, a placeholder name) passes it, and is refused only because the rule router cannot place it (`LOW_ROUTER_CONFIDENCE`). The patterns also refuse some statistics and definition questions, such as "2023년 수두 환자 수" (the 2023 chickenpox patient count); two answerable items of the 60 are refused this way.

---

## 5. Document path — hybrid retrieval

Statutes arrive with 조·항·호·목 (article, paragraph, subparagraph, item) already structured as API fields, so chunking is a field-mapping problem rather than a parsing problem.

```
Statute JSON (법제처 API, the Act only)
  → Chunk at article granularity; an article over 1,200 characters becomes one chunk per 호 (subparagraph),
     and the split drops its 항 (paragraph) text (a known bug: 37 paragraphs of 4 articles are not indexed)
     meta: {chunk_id, law, article_no, article_title, effective_date, n_chars}
  → Index
     ├── BM25 (bm25s + kiwipiepy morphological tokenizer)   ← without morphology, BM25 is meaningless for Korean
     └── Dense (BGE-m3-ko embeddings, in-memory NumPy array)
  → At query time: BM25 top-30, then dense top-30 → RRF fusion (k = 60, unweighted)
  → Cross-encoder rerank (bge-reranker-v2-m3-ko, top-30 → top-5; chunks scoring below 0.15 are dropped)
  → Return whole chunks as evidence (the orchestrator keeps the top 3)
```

What actually trips up parsing (handled in `scripts/build_document_chunks.py`):
- **Branch article numbers (조문가지번호)** — so that 제11조 and 제11조의2 (Article 11 and Article 11-2) do not collide on the same key
- **Missing 항 (paragraph) text** — definition articles sometimes have only 호 (subparagraphs); the chunk starts from the 호
- 항/호/목 arriving as either a dict or a list

There is no tuning record for these settings, and there is no dev split.

---

## 6. Graph path — Cypher templates + a rule-extracted graph

**We do not build the graph with an LLM.** The citations between statute articles are extracted by a regular expression, so the same inputs give the same graph; the rule has errors of its own (below).

```
Nodes: Article (213, Act + Decree) · DiseaseType (68, the hub rows; surveillance is a property) · Grade (4)
Edges (260):
  Article -[:DELEGATES_TO]-> Article      125  (citation "법 제N조" in 시행령 body text, regex)
  DiseaseType -[:CLASSIFIED_AS]-> Grade    67  (the statutory grade from the join hub)
  DiseaseType -[:DEFINED_IN]-> Article     68  (all to 제2조, Article 2 of the Act)
```

`DELEGATES_TO` edges are extracted from 시행령 article bodies with the regex `법\s*제(\d+)조(?:의(\d+))?` and matched against the set of statute articles. The rule takes every citation written "법 제N조" in a Decree article's text, paragraphs and subparagraphs (item (목) text is not read). It does not check that the citation delegates, or that it names this Act (2 of the 125 edges come from citations of other acts), and an article number in a list or range written without its own "법" gets no edge (for example 제12조 and 제13조 in "법 제11조부터 제13조까지"); see [IMPLEMENTATION.md](IMPLEMENTATION.md) §7. Instead of free-form Cypher generation there are **3 templates**, one per relation type; regex rules pick the template and fill its parameters. There is no free-form Cypher path, so write clauses never occur.

A question that only the graph can answer:
> "제8조의2가 시행령에 위임한 규정은?" (which provisions of the Enforcement Decree implement the delegation in Article 8-2?)
> → a one-hop `Article -[:DELEGATES_TO]-> Article` lookup returns the 5 Decree articles that cite Article 8-2 (제1조의3·제1조의4·제1조의5·제32조·제32조의3); it does not check which of them carry out a delegation. Document retrieval indexes only the Act, so it cannot return the Decree side at all.

**Planned, not built:** LLM template selection; `Law`, `SurveillanceType`, `Region` and `Year` nodes with `CONTAINS` and `REPORTED_VIA` edges.

**Backend caveat**: we use openCypher, but Ladybug and Neo4j queries are not directly compatible (schema DDL is mandatory, shortest-path syntax differs, walk/trail semantics differ). We fix the backend to Ladybug alone and mark a Neo4j migration as "requires rewriting the Graph Agent." (This judgment was initially written down incorrectly as "queries are shareable as strings because it is openCypher," then corrected; Neo4j itself was not tested and is marked unverified.)

---

## 7. Composite — multi-source queries

**As built:** a COMPOSITE query runs the document leg and then the SQL leg, each on the whole question. There is no decomposition, no integration step and no cross-source check. The plan stops at the first leg that triggers an enabled abstention. In the evaluation, whole-question document search returns nothing above the reranker's score floor for any of the 6 composite items, so with abstention on all 6 abstain before the SQL leg runs.

**Planned, not built:** decomposing the question into sub-queries, integrating the results, and checking consistency across sources. Example:
> "수두의 법정감염병 등급과 신고 기한을 설명하고, 최근 3년 시도별 발생 추이를 보여줘" (explain the statutory disease grade and notification deadline for chickenpox, and show the per-province incidence trend over the last 3 years)

```
Decomposition:
  q1(DOCUMENT) → articles on the grade and notification rules in 감염병예방법
  q2(SQL)      → aggregate 수두 over the last 3 years by province
Integration → a Verifier cross-checks the statutory evidence against the statistical values
Response → narrative (article citations) + numbers (aggregates) + sources
```

---

## 8. Response policy — verdicts + reason codes

| Verdict | Condition |
|---|---|
| `ANSWER` | No enabled gate fired. With the evidence gate on, this means at least one piece of evidence was collected; with it off, an answer can have none (15 of the 60 answers in the OFF condition) |
| `ABSTAIN` | One of the reason codes below |
| `CLARIFY` | Planned, not built: a qualifier such as year, region, or disease is missing |

8 abstention reasons: `OUT_OF_SCHEMA` · `INSUFFICIENT_EVIDENCE` · `LOW_ROUTER_CONFIDENCE` · `SQL_EXECUTION_FAILURE` · `GRAPH_PATH_NOT_FOUND` · `SOURCE_CONFLICT` · `PRIVACY_RESTRICTED` · `BUDGET_EXCEEDED`. Five of them fire in the evaluation; `SOURCE_CONFLICT` has no emitter, and `SQL_EXECUTION_FAILURE` and `BUDGET_EXCEEDED` have emitters that never fired.
4 clarification reasons (planned, not built): `MISSING_TIME_RANGE` · `MISSING_REGION` · `AMBIGUOUS_ENTITY` · `MULTIPLE_INTERPRETATIONS`

If the reason is not recorded as a code, "what was missing" cannot be reconstructed after the fact — the whole error analysis table simply disappears.

**Evidence gate**: an answer needs at least one piece of collected evidence; empty results, and SQL results whose counts are all zero, count as missing. Only with this gate does the "retrieval succeeded but evidence was insufficient" class of abstention become demonstrable. **Planned, not built:** abstaining when the LLM judges its answer unsupported by the evidence. The demo asks the LLM, but a "no" only lowers the confidence to 0.1; the answer is still returned.

---

## 9. Orchestration — budgets

```
built:    elapsed time ≥ 180 s before a leg starts → ABSTAIN(BUDGET_EXCEEDED)
            (gate off: the remaining legs are skipped and the run goes to the evidence gate)
          router returns ABSTAIN, or confidence < 0.5 → ABSTAIN(LOW_ROUTER_CONFIDENCE)
          a leg finds nothing, a SQL question names no known disease and no grade but has a word ending
            in a disease suffix, or a SQL tool error (SqlError, including an sqlite error while the SQL tool
            loads its whitelist or opens the store) → ABSTAIN(that leg's reason code); other unknown names
            are dropped
          answer generation fails or the LLM reply is malformed → the evidence list, marked degraded
          an exception from the document or graph tool → propagates; the API returns HTTP 500
planned:  step / token / per-tool limits → ABSTAIN(BUDGET_EXCEEDED)
          tool error → 1 retry → 1 fallback path → record the reason and stop
          numeric mismatch across sources → ABSTAIN(SOURCE_CONFLICT)
```

The budget decision lives in exactly one function (`Budget.exhausted`) and means "can the next call be started?" It is checked before each leg; a running leg is not interrupted. The step, token and per-tool limits are defined there, but the orchestrator never records the executed steps, so only the deadline can trigger. The plan has at most two legs, so there is no loop to bound.

Honestly: this is planned orchestration (a fixed plan per route) with no recovery loop, not an autonomous multi-agent system in which the agent freely chooses its own tools. A ReAct-style baseline with free tool selection was planned and not built.

---

## 10. Observability — the trace JSONL is the core of the architecture

1 tool call = 1 JSONL line, written when the call ends (also on exceptions); 1 query = 1 `_run` terminating line. The routing and abstention metrics are computed from these traces joined with the gold labels in `eval/qa/`; the confidence intervals, Holm tests and Shapley values are computed by separate scripts in `eval/`, and store and corpus counts come from the data files.

Two lines from `eval/runs/proposed.jsonl`:

```json
{"run_id": "shapley", "system": "proposed", "backbone": "gpt-oss-20b", "temperature": 0.0, "seed": 0, "qid": "g001", "step": 2, "tool": "query_structured_data", "input": {"disease": "수두", "regions": [], "year_from": 2023, "year_to": 2023, "agg": "by_region"}, "output": {"row_count": 17}, "ok": true, "error": null, "retry": 0, "tokens_in": 0, "tokens_out": 0, "kind": "tool", "route_pred": "SQL", "latency_ms": 8}
{"run_id": "shapley", "system": "proposed", "backbone": "gpt-oss-20b", "temperature": 0.0, "seed": 0, "qid": "g001", "step": 3, "tool": "_run", "elapsed_ms": 9, "verdict": "ANSWER", "answer_confidence": 0.6, "abstain_reason": null, "route_pred": "SQL", "route_conf": 0.9, "cited": ["infectious_stats"]}
```

(`backbone` is a known mislabel in the committed traces: no LLM ran. See [eval/runs/README.md](../eval/runs/README.md).)

Metrics derived from this log:

| Metric | Derivation | Status |
|---|---|---|
| Router Macro-F1 | `route_pred` vs gold `route_label` | built |
| Coverage, risk, abstention P/R | `verdict` vs gold `answerable` | built |
| **AURC**, AUROC | ranking by `answer_confidence` (tied scores grouped) | built |
| Recall@k, nDCG, citation precision | — | not built: the 60 items have no evidence labels (the `gold_article` labels on 66 of the 150 held-out items are not used) |
| SQL invalid query rate | `ok`, `error` | computable, not reported |
| p95 latency, calls, tokens, cost per query | `_run.elapsed_ms`, `tokens_*` | computable, not reported (the evaluation makes no LLM calls) |

`answer_confidence` gives the risk–coverage curve more than one point. `cited` lists the source IDs of the evidence collected for the answer; it is filled before any generation, so it does not record what an answer text cites, and citation precision cannot be measured from it yet.

---

## 11. Experiment harness — conditions are config

A condition is the set of enabled abstention gates, passed to `run_query`. The evaluation runs, all with the rule router and no LLM:
- abstention ON/OFF and leave-one-trigger-out on the 60 items (`eval/run_eval.py`);
- the 32-configuration lattice over the 5 gates that fire, for exact Shapley values (`eval/shapley.py --game 5`);
- ON/OFF on a 100-question stress set (`eval/run_confirmation.py`);
- abstention OFF and the same 32-configuration lattice on a separate 150-item held-out set (`eval/go_no_go/run_heldout_suite_v1.py`; labels derived from the stores by `eval/qa/make_heldout_v1.py`).

**Planned, not built:** 8 conditions (`doc_only`·`sql_only`·`graph_only`·`always_all`·`react`·`proposed`·`oracle_route`·`oracle_abstain`) over four axes — orchestrator (`planned`·`react`), router (`fixed`·`rules`·`encoder`·`llm`·`oracle`·`none`), verifier (`none`·`per_path`) and abstention (`none`·`calibrated`·`oracle`). A single `always_all` trace would have given a query × store performance matrix and an oracle upper bound at no extra cost.

---

## 12. Tech stack (with the role of each piece)

| Layer | Technology | Why |
|---|---|---|
| Language·API | Python 3.11, FastAPI, Pydantic v2 | A wrong verdict, route or reason code assigned to the state model fails immediately (Literal + validate_assignment); items appended to its evidence and cited lists are not checked |
| Orchestration | LangGraph `StateGraph` (`src/rca/workflow.py`; a fixed plan per route), with the plain loop `run_query` kept as the reference engine | Explicit control over abstention: the gates are deterministic code nodes, and both engines give the same results. Only the 180-second deadline is enforced, and there are no retries |
| Structured | SQLite (read-only) | Embedded; `sql.py` is SQLite-only, so a server database would need a new connector |
| Vector | NumPy, in memory (202 × 1024 float32, cached as `.npy`) | 202 chunks need no vector database. The documented server command runs one Uvicorn worker, so one process holds the models and writes the trace file (its qid counter restarts on each launch) |
| Graph | Ladybug (embedded openCypher) | Kùzu upstream archived (2025-10) → successor fork. No server required |
| Embedding | BGE-m3-ko | Korean dense retrieval (CPU by default; `RCA_DEVICE` overrides) |
| Lexical search | bm25s + kiwipiepy | A Korean morphological tokenizer is mandatory |
| Reranker | bge-reranker-v2-m3-ko | Korean cross-encoder |
| LLM | vLLM gpt-oss-20b (OpenAI-compatible), demo server and self-checks only | Local serving. No API key is sent, so a hosted API that requires one does not work (see the README for the other requirements) |
| Deployment | Planned, not built (HuggingFace Spaces, Docker SDK) | — |
| Instrumentation | JSONL + pure Python | Append-only, git-diffable. No DB needed at this scale (60-, 100- and 150-item sets × at most 33 configurations) |

---

## 13. How this differs from ordinary RAG

Three answers to "so what makes this different from ordinary RAG?":

1. **Path selection** — ordinary RAG runs every query through vector search. Here, numeric queries route to SQL and relational queries to the graph. The effect of this choice has not been measured: no always-call-everything (`always_all`) baseline was run, and the evaluation holds routing fixed and varies only the abstention policy.
2. **Quantifying abstention** — plenty of RAG systems emit "I don't know," but measuring abstention with a risk–coverage curve (AURC) and attributing it to each gate (leave-one-out and exact Shapley values) is rare. The shipped result cuts both ways: abstention lowers risk at its operating point but ranks answerable against unanswerable queries less well (see the README).
3. **Tool execution success ≠ sufficient evidence** — a successful tool call is not enough: empty results, and SQL results whose counts are all zero, count as missing evidence, and the reason for each abstention is recorded as a code.

---

## 14. Limitations (honestly)

- It is planned orchestration, not an autonomous multi-agent system; the ReAct baseline was planned and not built.
- Decree-to-Act links (`DELEGATES_TO`) are the largest edge type of the graph (125 of 260); the rule does not check that a citation delegates or that it names this Act (2 edges come from other acts), it misses article numbers in a list or range written without their own "법", and citations within one statute are not extracted.
- Answer content is not scored: the evaluation generates no answer text, and EM/F1 and manual scoring are not built.
- Domain independence is not tested: the system has run on one domain only, and its rules are written for that domain.
- Known bugs are listed in [IMPLEMENTATION.md](IMPLEMENTATION.md) §7.
