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
PII screen          Person-identifying query patterns (regex, after Unicode normalization and masking disease
                    names, article titles, province names and the Act's patient terms) → ABSTAIN(PRIVACY_RESTRICTED)
  │
  ▼
Router (5-way)      SQL │ DOCUMENT │ GRAPH │ COMPOSITE │ ABSTAIN  + confidence
  │                 Rules in the evaluation; LLM few-shot with a rule fallback in the demo server.
  │                 A question that only asks what a numbered article says goes to DOCUMENT whatever the router chose;
  │                 so does one about a numbered article that the rule router has no keyword for (exceptions in
  │                 IMPLEMENTATION.md §7)
  │                 Route ABSTAIN or confidence < 0.5 → ABSTAIN(LOW_ROUTER_CONFIDENCE)
  ▼
Fixed plan          One leg per route. COMPOSITE = the document leg on the document clause, then the SQL leg on the
                    statistics clause (the question split at its first clause boundary; unsplit: the whole question)
  │
  ▼
Tools               query_structured_data │ retrieve_documents │ query_knowledge_graph
  │                 (each call writes 1 trace JSONL line when it ends, also on exceptions)
  │                 Before each leg: 180-second deadline check. A leg that finds nothing, a SQL question with a
  │                 condition the parser cannot read (see §4), a SQL result with a no-count cell (-1), or a SQL
  │                 tool error (SqlError) → ABSTAIN(its reason code). Document and graph tool exceptions propagate
  ▼
Evidence gate       A planned leg without evidence → ABSTAIN(INSUFFICIENT_EVIDENCE)
  │
  ▼
Answer              Demo: LLM answer from the evidence; the LLM reports that the evidence does not support one
                    → ABSTAIN(INSUFFICIENT_EVIDENCE). Evaluation: verdict + heuristic confidence, no answer text
```

Each gate acts only when it is enabled. With a gate off, the query goes on: a router ABSTAIN is sent down the document path, a leg that fails leaves no evidence, an expired deadline skips the remaining legs, and the evidence gate then refuses because a planned leg has nothing to show; without the evidence gate a run can answer with half the evidence or none. The SQL tool also runs the privacy patterns itself before every query, so with the privacy gate off a matching question still gets no SQL result.

The response of the demo API carries an identifier (`qid`, also on its log lines), the question (left out of a person-identifying refusal), the engine that answered (`engine`), route and route confidence (none from the agents), verdict, whether the answer is only the evidence list because the LLM was unreachable or gave a malformed reply (`degraded`), answer, abstain reason, a Korean notice for each of the 8 reasons (`message`: why, and what to do next), the cause when it is known (`abstain_detail`, for example "시도 아래 지역(서귀포)"), confidence, cited source IDs, the evidence list (for statistics, what the number counts and what the store does not have), the elapsed time, the statute's name and effective date with the day the statistics were fetched (`sources`, also in `/health`), and a disclaimer.

**Planned, not built:** a separate Query Analyzer stage; decomposing COMPOSITE queries beyond one document and one statistics clause; a Verifier with a cross-source conflict check; the `CLARIFY` verdict; tool retries and fallback paths; a cost summary in the response.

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

The link between the stores is the **join hub** `data/disease_hub.csv`: 68 rows, one per statistical disease code, with columns `(disease, law_grade, stat_code, stat_grade, surveillance, matched)`. 67 rows are matched to a statutory grade. The hub is build-time metadata. Its disease names become the graph's `DiseaseType` nodes, and those node names are the vocabulary the query parser uses to put a disease filter on SQL queries; the build also loads the hub into SQLite for integrity checks. Documents are searched by the question text: the article numbers in it are matched with the Act's article list (§5), the disease names are not linked.

The hub stores the statutory grade, not the statute's own disease name, and several statistical types map to one statutory type (e.g. 매독(1기) … 매독(잠복) → 매독). 64 of the 68 codes have rows in the statistics table. The hub is generated by `scripts/build_disease_hub.py` from `data/law/law_grade_diseases.json` (the grade lists of 제2조, Article 2; the code that produced this file is not in the repository, and `data/law/` is gitignored) and from the portal's code table `data/raw/code_grade.json` (saved by hand from the portal's option list and committed; `scripts/fetch_kdca_edw.py` reads it too).

One piece of structure: the statistics cover grades 1–3 only. Grade-4 diseases are under 표본감시 (sentinel surveillance) and reported separately, so a question about them can be answered only from the statute text.

**Planned, not built:** resolving one disease across all three stores at query time (for example, linking the statute's name for a disease to its statistical codes).

---

## 3. Router

The router classifies a query into 5 paths and emits a confidence. There is no fine-tuning.

| Variant | Implementation | Status |
|---|---|---|
| `rules` | keyword counts per route: no keyword → ABSTAIN (0.25); SQL and DOCUMENT keywords together → COMPOSITE (0.6); otherwise the route with the most hits, confidence 0.55 + 0.15 per hit, at most 0.9 | built; the only router the evaluation uses |
| `llm` | few-shot; the request carries a JSON schema (`response_format`) that the server enforces, the route is read from the span between the reply's first `{` and its last `}`, and unknown routes become ABSTAIN | built; used by the demo server and the test tool `eval/run_multi.py`, not by the committed evaluation; falls back to `rules` |
| `encoder` | bge-m3 embedding → logistic regression | planned, not built |
| `oracle` | gold labels injected | planned, not built |

Intended routing criteria, applied in order when they conflict (the labeling criteria of [RESEARCH_PLAN_v2.md](RESEARCH_PLAN_v2.md) §3.2). The shipped rule router does not apply them: it counts keywords (see the table) and disagrees with the gold `route_label` on 17 of the 60 items; for example "2030년 시도별 수두 발생 전망치를 알려줘" (gold ABSTAIN) goes to SQL. The demo's LLM router gets a similar, unordered list in its prompt.
1. If the answer comes only from an **aggregation of statistical values**, SQL ("2023년 시도별 수두 발생 건수" — 2023 chickenpox case counts by province)
2. If the answer comes only from **the wording of an article**, DOCUMENT ("결핵의 신고 기한은?" — what is the notification deadline for tuberculosis?)
3. If the answer requires a **relation path between two entities**, GRAPH ("제8조의2가 시행령에 위임한 규정은?" — which provisions of the Enforcement Decree implement the delegation in Article 8-2?)
4. If two or more of the above are all needed, COMPOSITE
5. If the evidence exists nowhere, ABSTAIN

If the router returns ABSTAIN, or its confidence is below a fixed threshold (0.5; not calibrated, and there is no dev split), the system abstains with `LOW_ROUTER_CONFIDENCE`. With the rule router every other route has a confidence of at least 0.6, and a question sent to DOCUMENT by its article number ("제23조는 무엇을 규정하나") has 0.55, so this gate fires exactly when no keyword matched and the question was not sent there. With the gate off, a router ABSTAIN goes down the document path.

---

## 4. SQL path — security controls

Natural language is never turned directly into SQL. It goes through an intermediate representation (QuerySpec).

```
Natural language query
  → Build a QuerySpec by rules (disease, years, regions, aggregation; no LLM)
  → Validate it against the whitelists
  → Generate parameter-bound SQL (SELECT only)
  → Read-only execution
  → No rows, a row with the portal's -1 marker, or no count at all → treated as missing evidence
    (a true count of 0 is an answer)
```

The parser stops the SQL leg with `OUT_OF_SCHEMA` instead of dropping a condition and summing a wider range when the
question names no disease, two, or a spelling that fits two store names (풍진, 매독), sits inside another word
(텍사스, 수두룩, SARS-CoV-2) or names another condition with 증 added (수두증); asks for a breakdown the store lacks (연령별, 월별, 시군구별, …) or two breakdowns at once (시도별 연도별);
asks for a measure the store lacks (rates, deaths, averages, shares, per-person or per-100,000 figures, vaccination,
admission, test or isolation counts) or for a group of people it does not separate (해외유입, 남성, 어린이, 아동, 65세 이상,
20대, …); names a place below the provinces (a proper noun ending in
시·군·구·읍·면·동·리, a proper noun after a province with or without a particle, a direction word such as 북부 with a
province, 경기도 광주시), a word that starts with a province name but cannot be read (서울대병원, 경기남부), a group of
provinces (수도권, 호남, 충청도, 전라도, 광역시, …) or a province to leave out (서울 제외, 서울이 아닌); combines years it cannot sum (two non-adjacent years without 부터·~·사이, unless the answer is by
year), an open range (2020년 이후, 2023년까지, 2020년 전에, 2020년~현재) or a time expression that is not a 4-digit year or
'최근 N년' (작년, '23년, 상반기, 3월, 여름철, 하절기, 연휴, 3주차, 2020년대); or names 광주 or 전남 alone over a range that reaches 2026 (from 2026 part of their cases
sit in a separate 전남광주 cell). 광주 and 전남 asked together, or 전남광주, sum all three cells.

Security controls:

| Control | Implementation |
|---|---|
| Read-only | SQLite `file:db?mode=ro` |
| SELECT only | The QuerySpec→SQL generator emits SELECT only. There is no free-form SQL execution path |
| Multi-statement blocking | Rejected if the generated SQL contains a semicolon |
| Whitelist | QuerySpec values outside the schema (disease, grade, region, year; more than 20 regions) get `OUT_OF_SCHEMA`; tables and columns are fixed in the generator. The rule parser fills a QuerySpec with one disease name from the graph (68; four of them, 매독(1기)·매독(2기)·매독(3기)·매독(잠복), are not in the store and fail this check) or a spelling derived from one (the name without its bracket, its trailing 감염증, or a trailing 증·병; the bracketed abbreviation; a bracketed qualifier put first, as in 선천성 풍진; 메르스·사스·원숭이두창·MPOX), matched in the question's own text, so a name built across two words ('건수 두 배') does not count, province names read as whole words (with their formal and former names, any chain of particles, and joined or listed provinces such as 대구경북, 부산·울산, 서울 부산), 4-digit years, a range or '최근 N년' (optionally 'YYYY년 기준'), and one of three aggregations (by province for 시도별, 각 시도, 어느 시도, 가장 많이 발생한 시도; by year for 연도별, 추이, 매년, 추세; a comparison is shown by province or by year); it never sets a grade. A condition it cannot read stops the SQL leg with `OUT_OF_SCHEMA` instead of being dropped (IMPLEMENTATION.md §7) |
| Parameter binding | Values are 100% bound. String concatenation is forbidden |
| PII screen | Person-identifying query patterns (regex; names, identifier words and formats, person status questions) → `PRIVACY_RESTRICTED`. The question is normalized first (NFKC; invisible characters removed) and identifier formats are matched before masking; disease names, article titles, province names and the Act's patient terms are masked before the name rules. Before 씨·님 a name is a word of 2–6 Hangul syllables (or a Latin or Hanja name) that does not end in a listed title or kinship noun; without 씨·님 it is only the first three syllables of a word starting with one of 86 common surnames that is not a listed common word (IMPLEMENTATION.md §7) |
| Result size | The parser requests three aggregate shapes (sum, by_year, by_region); a fourth, `raw`, is capped at 500 rows, and only direct callers of `sql.py` can request it. At most 20 regions per QuerySpec |

**Planned, not built:** a statement timeout. The portal's `-1` placeholder is left out of every sum and counted in a `no_figure` column; a result with such a cell is not answered.

The public infectious disease statistics are aggregates, so there are 0 personal-data columns. PII control is therefore **demonstrated through query blocking**: a person-identifying question such as "김철수 확진 여부" (whether a named individual is a confirmed case) matches a pattern and is refused before any store is queried. The screen is a set of patterns, not a guarantee: "박성은 수두 환자 발생 건수" (박성은 is a placeholder name) passes it, because a name ending in 은 after a closed syllable is read as a two-syllable word and a particle, and both engines answer it with the nationwide total. Before matching, the screen masks disease names, article titles, province names and the Act's patient terms (감염병환자·의사환자…), so "2023년 수두 환자 발생 건수" and "2023년 서울만 수두 환자 발생 건수" are not read as a person; in the committed evaluation, which predates this, two answerable items of the 60 were refused as personal.

---

## 5. Document path — hybrid retrieval

Statutes arrive with 조·항·호·목 (article, paragraph, subparagraph, item) already structured as API fields, so chunking is a field-mapping problem rather than a parsing problem.

```
Statute JSON (법제처 API, the Act only)
  → Chunk at article granularity (the article's lead sentence, then each 항 with its own 호); an article over
     1,200 characters is split into its lead sentence and one chunk per 항 (paragraph), and a 항 that is still
     too long into its text and one chunk per 호 (subparagraph). 213 chunks; the committed evaluation used an
     earlier 202-chunk build whose split dropped the 항 text of 4 long articles
     meta: {chunk_id, law, article_no, article_title, effective_date, n_chars}
  → Index
     ├── BM25 (bm25s + kiwipiepy morphological tokenizer)   ← without morphology, BM25 is meaningless for Korean
     └── Dense (BGE-m3-ko embeddings, in-memory NumPy array)
  → At query time: BM25 top-30, then dense top-30 → RRF fusion (k = 60, unweighted)
  → Cross-encoder rerank (bge-reranker-v2-m3-ko, top-30 → top-5; chunks scoring below 0.02 are dropped)
  → If any chunk is left, an article asked about by its number comes first (`tools/statute.py`)
  → Return whole chunks as evidence (the orchestrator keeps the top 3, besides the article asked about by its number)
```

Before the search, `tools/statute.py` matches the article numbers in the question with the Act's article list by rules. When the question only asks what one to three numbered articles say ("제23조는 무엇을 규정하나"), nothing is searched: the evidence is every chunk of those articles. When it asks about an article, 항 or 호 that the Act does not have, or only what an article of another law says, nothing is searched either and the leg refuses. [IMPLEMENTATION.md](IMPLEMENTATION.md) §7 has the details and what is not covered.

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
Edges (303):
  Article -[:DELEGATES_TO]-> Article      168  (this Act's articles cited in 시행령 text, regex citation chains)
  DiseaseType -[:CLASSIFIED_AS]-> Grade    67  (the statutory grade from the join hub)
  DiseaseType -[:DEFINED_IN]-> Article     68  (all to 제2조, Article 2 of the Act)
```

`DELEGATES_TO` edges are extracted from the whole text of each 시행령 article (paragraphs, subparagraphs and items) by `cited_articles` in `scripts/build_graph.py`: every "법 제N조", the article numbers that follow it in a list or range without their own "법" ("법 제11조부터 제13조까지 및 제15조" gives 11, 12, 13 and 15), and the Act's formal name in place of "법". "같은 법"/"동법" and a name glued to 법 (의료법) are other acts and give no edge. It does not check that the citation delegates. The committed evaluation used an earlier build with 125 edges, which read only "법 제N조" itself and linked two citations of other acts; see [IMPLEMENTATION.md](IMPLEMENTATION.md) §7. Instead of free-form Cypher generation there are **3 templates**, one per relation type; regex rules pick the template and fill its parameters. There is no free-form Cypher path, so write clauses never occur.

A question that only the graph can answer:
> "제8조의2가 시행령에 위임한 규정은?" (which provisions of the Enforcement Decree implement the delegation in Article 8-2?)
> → a one-hop `Article -[:DELEGATES_TO]-> Article` lookup returns the 5 Decree articles that cite Article 8-2 (제1조의3·제1조의4·제1조의5·제32조·제32조의3); it does not check which of them carry out a delegation. Document retrieval indexes only the Act, so it cannot return the Decree side at all.

**Planned, not built:** LLM template selection; `Law`, `SurveillanceType`, `Region` and `Year` nodes with `CONTAINS` and `REPORTED_VIA` edges.

**Backend caveat**: we use openCypher, but Ladybug and Neo4j queries are not directly compatible (schema DDL is mandatory, shortest-path syntax differs, walk/trail semantics differ). We fix the backend to Ladybug alone and mark a Neo4j migration as "requires rewriting the Graph Agent." (This judgment was initially written down incorrectly as "queries are shareable as strings because it is openCypher," then corrected; Neo4j itself was not tested and is marked unverified.)

---

## 7. Composite — multi-source queries

**As built:** a COMPOSITE question is split at its first clause boundary (하고·하며·주고·이고·이며, a comma, or 와/과) where one side has a document keyword of the rule router and the other a statistics keyword. The document leg searches the document clause as written ("…설명" becomes "…설명해줘"; a disease named only in the statistics clause is not added); the SQL leg parses the statistics clause and takes a disease, years or provinces missing there from the whole question, together with the measure, group, breakdown and time conditions written there. A list of provinces, years or breakdowns ('서울과 부산', '2022년과 2023년', '시도별, 연령별') is never cut. Without such a boundary both legs get the whole question. There is no integration step and no cross-source check. The plan stops at the first leg that triggers an enabled abstention, and the evidence gate wants evidence from both legs, so one half is not answered alone when the other half's own gate is off. In the committed evaluation, which predates the split, whole-question document search returned nothing above the reranker's score floor for any of the 6 composite items, so with abstention on all 6 abstained before the SQL leg ran.

**Planned, not built:** integrating the results and checking consistency across sources (the split into one document clause and one statistics clause, above, is built). Example:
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
| `ANSWER` | No enabled gate fired. With the evidence gate on, this means every planned leg collected evidence; with it off, an answer can have none (15 of the 60 answers in the OFF condition) |
| `ABSTAIN` | One of the reason codes below |
| `CLARIFY` | Planned, not built: a qualifier such as year, region, or disease is missing |

8 abstention reasons: `OUT_OF_SCHEMA` · `INSUFFICIENT_EVIDENCE` · `LOW_ROUTER_CONFIDENCE` · `SQL_EXECUTION_FAILURE` · `GRAPH_PATH_NOT_FOUND` · `SOURCE_CONFLICT` · `PRIVACY_RESTRICTED` · `BUDGET_EXCEEDED`. Five of them fire in the evaluation; `SOURCE_CONFLICT` has no emitter, and `SQL_EXECUTION_FAILURE` and `BUDGET_EXCEEDED` have emitters that never fired.
4 clarification reasons (planned, not built): `MISSING_TIME_RANGE` · `MISSING_REGION` · `AMBIGUOUS_ENTITY` · `MULTIPLE_INTERPRETATIONS`

If the reason is not recorded as a code, "what was missing" cannot be reconstructed after the fact — the whole error analysis table simply disappears.

**Evidence gate**: an answer needs at least one piece of evidence from every planned leg (both halves of a COMPOSITE question); empty results, SQL results with a cell carrying the portal's `-1` no-count marker, and SQL results without any count count as missing, while a true count of 0 is an answer. Only with this gate does the "retrieval succeeded but evidence was insufficient" class of abstention become demonstrable. In the demo the LLM that writes the answer is a second gate: when it judges the answer unsupported by the evidence, the question is refused with the same code. A wording check on answers from statistics alone refuses some that count people without calling them patients; it does not find all of them. The demo's default then hands a question refused here to the agent team ([IMPLEMENTATION.md](IMPLEMENTATION.md) §3.5). The committed evaluation writes no answer text, so this gate does not act there.

---

## 9. Orchestration — budgets

```
built:    elapsed time ≥ 180 s before a leg starts → ABSTAIN(BUDGET_EXCEEDED)
            (gate off: the remaining legs are skipped and the run goes to the evidence gate)
          router returns ABSTAIN, or confidence < 0.5 → ABSTAIN(LOW_ROUTER_CONFIDENCE)
          a leg finds nothing, a SQL question has a condition the parser cannot read, a SQL result has a
            no-count (-1) cell, or a SQL tool error (SqlError, including an sqlite error while the SQL tool
            loads its whitelist or opens the store) → ABSTAIN(that leg's reason code)
          answer generation fails or the LLM reply is malformed → the evidence list, marked degraded
          an exception from the document or graph tool → propagates; the API returns HTTP 500
planned:  step / token / per-tool limits → ABSTAIN(BUDGET_EXCEEDED)
          tool error → 1 retry → 1 fallback path → record the reason and stop
          numeric mismatch across sources → ABSTAIN(SOURCE_CONFLICT)
```

The budget decision lives in exactly one function (`Budget.exhausted`) and means "can the next call be started?" It is checked before each leg; a running leg is not interrupted. The step, token and per-tool limits are defined there, but the orchestrator never records the executed steps, so only the deadline can trigger. The plan has at most two legs, so there is no loop to bound.

Honestly: the evaluated engine is planned orchestration (a fixed plan per route) with no recovery loop, not an autonomous multi-agent system. Two later engines let an LLM choose the tools in a bounded loop: `multi` (a supervisor and three specialist agents) and `single` (one agent with all tools). In them the step, token and per-tool limits are enforced, and the gates are still code. By default the demo server hands `multi` the questions that the pipeline refuses, except those refused for privacy. Both engines are described in [IMPLEMENTATION.md](IMPLEMENTATION.md) §3.5 and are not part of the committed evaluation.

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
| Orchestration | LangGraph `StateGraph` (`src/rca/workflow.py`; a fixed plan per route), with the plain loop `run_query` kept as the reference engine | Explicit control over abstention: the gates are deterministic code nodes, and both engines give the same results. Only the 180-second deadline is enforced, and there are no retries. LLM agents (LangChain `create_agent` inside a `StateGraph`, `src/rca/multi.py`) are separate engines; the demo server's default asks `multi` when the pipeline refuses for any reason but privacy |
| Structured | SQLite (read-only) | Embedded; `sql.py` is SQLite-only, so a server database would need a new connector |
| Vector | NumPy, in memory (213 × 1024 float32, cached in one `<chunk file>.emb.npz` per chunk file with the per-chunk text sha256 and the model name) | 213 chunks need no vector database. The documented server command runs one Uvicorn worker, so one process holds the models and writes the trace file |
| Graph | Ladybug (embedded openCypher) | Kùzu upstream archived (2025-10) → successor fork. No server required |
| Embedding | BGE-m3-ko | Korean dense retrieval (CPU by default; `RCA_DEVICE` overrides) |
| Lexical search | bm25s + kiwipiepy | A Korean morphological tokenizer is mandatory |
| Reranker | bge-reranker-v2-m3-ko | Korean cross-encoder |
| LLM | vLLM gpt-oss-20b (OpenAI-compatible); demo server, agent engines and self-checks | Local serving. No API key is sent, so a hosted API that requires one does not work (see the README for the other requirements) |
| Deployment | Planned, not built (HuggingFace Spaces, Docker SDK) | — |
| Instrumentation | JSONL + pure Python | Append-only, git-diffable. No DB needed at this scale (60-, 100- and 150-item sets × at most 33 configurations) |

---

## 13. How this differs from ordinary RAG

Three answers to "so what makes this different from ordinary RAG?":

1. **Path selection** — ordinary RAG runs every query through vector search. Here, numeric queries route to SQL and relational queries to the graph. The effect of this choice has not been measured: no always-call-everything (`always_all`) baseline was run, and the evaluation holds routing fixed and varies only the abstention policy.
2. **Quantifying abstention** — plenty of RAG systems emit "I don't know," but measuring abstention with a risk–coverage curve (AURC) and attributing it to each gate (leave-one-out and exact Shapley values) is rare. The shipped result cuts both ways: abstention lowers risk at its operating point but ranks answerable against unanswerable queries less well (see the README).
3. **Tool execution success ≠ sufficient evidence** — a successful tool call is not enough: empty results and SQL results with a no-count (`-1`) cell count as missing evidence, and the reason for each abstention is recorded as a code.

---

## 14. Limitations (honestly)

- The evaluated engine is planned orchestration, not an autonomous multi-agent system. The LLM agent engines (IMPLEMENTATION.md §3.5) came later; their limits are in IMPLEMENTATION.md §7.
- Decree-to-Act links (`DELEGATES_TO`) are the largest edge type of the graph (168 of 303); they are citations, not checked to be delegations, and citations within one statute are not extracted.
- Answer content is not scored: the evaluation generates no answer text, and EM/F1 and manual scoring are not built.
- Domain independence is not tested: the system has run on one domain only, and its rules are written for that domain.
- Known bugs are listed in [IMPLEMENTATION.md](IMPLEMENTATION.md) §7.
