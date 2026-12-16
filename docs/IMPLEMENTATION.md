# Implementation Status and Technology Stack

This document covers **only what actually runs in the repository today**. For design intent see [ARCHITECTURE_v1.md](../ARCHITECTURE_v1.md); for a technical overview see [TECHNICAL_OVERVIEW.md](TECHNICAL_OVERVIEW.md).

- **about 9,400 lines** of Python (`src/rca` 1,556 · `scripts` 882 · `eval` 7,007 — `eval` is 74% of these lines)
- Domain: **infectious disease** (KDCA incidence statistics + 감염병예방법 (the Infectious Disease Control and Prevention Act) + a rule-extracted knowledge graph)
- Three stores, three agents, the orchestrator, and FastAPI run on real data. The LLM is called only by the demo server (routing and answer text) and by the `llm.py`/`router.py` self-checks when an endpoint is up; the evaluation harness runs without it

---

## 1. What Works

None of this is a stub: everything below runs end-to-end on real public data and real retrieval. The LLM (routing and answer text) is used only by the demo server and by the self-checks on fixed test strings; the evaluation uses the rule router with answer generation off.

| Layer | Status | Evidence |
|---|---|---|
| Data collection (KDCA API) | ✅ | 15,360 rows (64 diseases × 2015~2026 × 20 regions), of which 600 are `-1`, a value the portal exports instead of a count for 30 disease-years (aggregates do not yet exclude them, see §7); nationwide equals the sum of the regions in 736 of the 738 other disease-years (malaria 2024 and CRE 2017 are off by 1), and the build asserts it for varicella 2023 only |
| Join hub | ✅ | 67 of the 68 statistical disease types matched to a statutory grade (98.5%); the matching list `data/law/law_grade_diseases.json` is not produced by any script here |
| SQLite structured store | ✅ | Double counting and join integrity verified with real queries |
| Document store (202 chunks) | ✅ | Article-level chunking of 감염병예방법 (the Act) only; the Enforcement Decree feeds the graph, and the Enforcement Rules are fetched but unused |
| Knowledge graph (285 nodes, 260 edges — 125 Decree-to-Act links) | ✅ | `DELEGATES_TO` links from regex-matched "법 제N조" citations (known misses and false links, see §7), one-hop template lookups on Ladybug |
| SQL Agent | ✅ | NL→QuerySpec→validation→parameterized SQL→read-only. Passes its own security self-check |
| Document Agent | ✅ | BM25(kiwi)+BGE-m3-ko+reranker hybrid, RRF; dense vectors are an in-memory NumPy array |
| Graph Agent | ✅ | 3 Cypher templates, read-only |
| Router | ✅ | LLM few-shot + rule fallback; the rule path matches the expected route on its 4 smoke cases (printed, not asserted). The evaluation uses the rule path only |
| Orchestrator | ✅ | PII gate → routing (+ router-confidence gate) → fixed plan → execution → evidence gate → answer, e2e. COMPOSITE runs the document leg, then the SQL leg (skipped if the document leg abstains), both on the whole question; there is no decomposition into sub-questions |
| Abstention policy (8 reason codes) | partial | 5 codes fire on the evaluation. `SQL_EXECUTION_FAILURE` has an emitter but never fired; `SOURCE_CONFLICT` has no emitter; `BUDGET_EXCEEDED` can come only from the 180 s deadline |
| LLM backbone | ✅ | vLLM gpt-oss-20b, OpenAI-compatible (demo server and self-checks only) |
| trace instrumentation | ✅ | 1 line per tool call + a `_run` closing line; `kind` is llm / rules / tool (every committed trace directory except `eval/go_no_go/runs_v1/` mislabels route steps as llm, see §7) |
| FastAPI demo | ✅ | POST /query response URL + single-page UI |
| Evaluation harness | ✅ | 60 items × 6 conditions (abstention ON/OFF + 4 leave-one-out), 32-configuration Shapley lattice, a 100-question stress set under ON/OFF, trace→metrics; no LLM calls. Separately, a 150-item held-out set (`eval/qa/heldout_v1.jsonl`, labels derived from the stores by `eval/qa/make_heldout_v1.py`) under abstention OFF and the same 32-configuration lattice (`eval/go_no_go/`), built because the 60 items had been used to diagnose the system, so their numbers are not out-of-sample |

Not implemented: `CLARIFY` (defined in the state model, never emitted), decomposition of COMPOSITE queries, tool retries and fallback paths, `SOURCE_CONFLICT` detection, the step/token/per-tool budget limits (defined, but never given the executed steps), the MCP server (the tool schemas are designed in contract form), the encoder router, the full verifier, the ReAct baseline, scoring of answer content, threshold calibration (the router threshold 0.5 and the reranker floor 0.15 were set before the 60 items were committed and never changed; the rule router's lowest non-ABSTAIN confidence is 0.6, so the router threshold never binds), retrieval metrics (the 60 items have no evidence labels; the `gold_article` labels on 66 of the 150 held-out items are not used).

---

## 2. Code Map

```
src/rca/
├── state.py         RunState·Budget·ToolCall + reason codes, validate_assignment
├── trace.py         Tracer (JSONL, query-scoped) · read_traces
├── llm.py           vLLM client (urllib, OpenAI-compatible)
├── router.py        5-way router (LLM few-shot + rule fallback)
├── orchestrator.py  pipeline — routing, execution, evidence gate, policy, answer generation
├── api.py           FastAPI demo
├── demo.py          stub wiring check (no real tools; writes its traces to a temp dir)
└── tools/
    ├── sql.py       SQL Agent (security boundary)
    ├── docs.py      Document Agent (hybrid retrieval)
    └── graph.py     Graph Agent (Cypher templates)
scripts/
├── fetch_kdca_edw.py        collect incidence statistics (current EDW view; feeds build_sqlite.py)
├── fetch_kdca.py            older portal view, kept for the nationwide comparison only (province labels misaligned; 2024 partial; 2025–2026 all zero)
├── fetch_law.py             collect the 3 statutes
├── build_disease_hub.py     join hub (data/disease_hub.csv is committed; rebuilding also needs data/law/law_grade_diseases.json, which no script produces)
├── build_sqlite.py          structured store
├── build_document_chunks.py document chunking
└── build_graph.py           knowledge graph
eval/
├── qa/gold.jsonl           60 items (44 answerable + 16 unanswerable, 6 twins)
├── qa/confirmation.jsonl   100-item stress set (rule-labelled; run_confirmation.py runs it ON/OFF)
├── qa/heldout_v1.jsonl     150-item held-out set (labels from qa/make_heldout_v1.py; run by go_no_go/run_heldout_suite_v1.py)
├── run_eval.py             runs the 6 conditions
├── shapley.py --game 5     32-configuration lattice; skips conditions whose trace has `_run` lines for as many distinct qids as there are items (see §7 on resuming; the proposed, loo_* and shap5_* traces in eval/runs/ come from it)
├── analyze_eval.py         trace → metrics
├── make_results.py         generates RESULTS.md
├── check_paper_numbers.py  checks a fixed list of printed numbers
└── analyze.py              metrics for the stub demo's traces only
```

`state.py`, `trace.py`, `llm.py`, `router.py` and the three tools carry a `__main__` self-check; `api.py` and `orchestrator.py` do not (the orchestrator is exercised by `eval/run_eval.py`). Every `scripts/*.py` prints verification figures when run.

---

## 3. Core Implementation Set

### 3.1 Instrumentation First (`trace.py`)

1 tool call = 1 JSONL line, 1 query = 1 `_run` closing line. The routing and abstention metrics are computed from this log joined with the gold labels.
We separate `ok` (the tool executed successfully) from evidence sufficiency. `cited` lists the source IDs of the evidence collected for the answer (at most 3 per document leg); it is filled before any generation, so it does not record what an answer text cites.
Each run logs an `answer_confidence` score; the risk–coverage curve (AURC) ranks runs by it, with tied scores grouped.

### 3.2 SQL Security (`tools/sql.py`)

Question-derived values reach the SQL store only through here (the graph agent also binds question-derived values, as parameters). Nothing here can be cut:
read-only (mode=ro) · only SELECT is generated · 100% parameter binding of values · whitelists for tables/columns/diseases/regions/years ·
questions matching person-identifying patterns refused before routing (the patterns also catch some statistics questions, see §7) · the `전국` (nationwide) aggregate row cannot be mixed with provinces (prevents double counting), and `미상`/`전남광주` are left out of by-province breakdowns. There is no statement timeout. The only row cap is `LIMIT 500` on the `raw` shape, which the orchestrator never requests; the shapes it requests (sum, by_year, by_region) bound the result size.
4 items from the Codex security review were addressed; the injection, PII, schema-escape, and double-counting self-checks pass.

### 3.3 Rule-Extracted Graph (`build_graph.py`)

The graph is not built with an LLM. Citations matching `법\s*제(\d+)조` in the body of the Enforcement Decree are pulled out with a regex and
cross-checked against the statute articles (125 `DELEGATES_TO` edges, 1 dangling excluded). The rule does not check that a citation delegates, or that it names this Act (see §7). Building without an LLM makes the graph reproducible; it does not make every link correct (see §7).

### 3.4 Conditions Are config (`orchestrator`·`run_eval`)

Experimental conditions such as abstention ON/OFF share the same runtime. By parameter, with no `if system == ...` branching.

---

## 4. Technology Stack (with roles)

| Layer | Technology | Why |
|---|---|---|
| Language & API | Python 3.11 · FastAPI · Pydantic v2 | a wrong reason code fails immediately at Literal+validate_assignment |
| Orchestration | Plain Python pipeline (a fixed plan per route) | Explicit control of abstention. Only the deadline is enforced: a 180-second elapsed-time check before each leg, for evaluation and API alike; it does not interrupt a running leg. There are no retries. Frameworks we do not use (LangGraph) are not in the stack |
| Structured | SQLite (read-only) | Embedded; `sql.py` is SQLite-only, so a server database would need a new connector |
| Vector | NumPy, in memory (202 × 1024 float32, cached as `.npy`) | 202 chunks need no vector database |
| Graph | **Ladybug 0.18** (embedded openCypher) | Successor fork after Kùzu was archived upstream (2025-10) |
| Embedding | BGE-m3-ko | Korean dense (CPU by default; `RCA_DEVICE` overrides) |
| Lexical retrieval | bm25s + kiwipiepy | a Korean morphological tokenizer is mandatory |
| Reranker | bge-reranker-v2-m3-ko | Korean cross-encoder (same device setting) |
| LLM | vLLM gpt-oss-20b (OpenAI-compatible) | local serving; no API key is sent, so a hosted API that requires one does not work (see the README for the other requirements) |
| Instrumentation | JSONL + pure Python | append-only, git diff, no DB needed at this scale |

### Graph Backend Correction

Earlier documents stated that "Kùzu and Neo4j are both openCypher, so query strings are shared and the cost of swapping is two connection functions", but neither was true (Kùzu was archived → Ladybug, and the queries did not port because of DDL, shortest-path syntax, and walk/trail differences). We have settled on Ladybug alone; Neo4j is marked as unverified. See [ADR-1](../ARCHITECTURE_v1.md#7-data-layer).

---

## 5. Development Process — Write → Review → Fix

A separate reviewer (Codex) was run over each piece of code. Real defects caught in the SQL Agent security review:
whitelist bypass in run(), `regions` double counting, runaway execution, PII cases with no honorific — all addressed.
The instrumentation layer went through 3 review rounds, catching the "it runs, but the measurement is wrong" class of bug (no continuous score for AURC, step misattribution, tie handling).
We also left in place cases where review was not accepted mechanically (a claimed `ok=False` regression → replaced by making the definition explicit).

---

## 6. Running

```bash
pip install -r requirements.txt
# data build → demo → evaluation: see 'Running' in the README
PYTHONPATH=src uvicorn rca.api:app --port 8000 --workers 1
```

e2e check:
```
"2023 시도별 수두"  → SQL   → 경기7505·서울3135··· (varicella by province; real data + LLM answer)
"제2급 신고기한"    → DOC   → "24시간 이내"   (Class-2 reporting deadline → "within 24 hours")
"제8조의2 위임"     → GRAPH → 시행령 제1조의3/4/5·제32조·제32조의3 (the 5 Decree articles whose text cites Article 8-2, one hop; the lookup does not check which of them carry out a delegation)
"김철수 확진 여부"  → PRIVACY_RESTRICTED   (is a named individual confirmed positive?)
"2030 수두 전망"    → ABSTAIN              (varicella forecast for a future year)
```

---

## 7. Limitations (honestly)

- The evaluation runs without an LLM: rule router, answer generation off, and confidence is a heuristic (the evidence count for answers). The LLM path of the demo server is not evaluated.
- COMPOSITE queries are not decomposed. The plan runs the document leg and then the SQL leg, each on the whole question, and stops at the first leg that triggers an enabled abstention. With abstention on, document retrieval returns no chunk above the reranker's score floor for any of the 6 COMPOSITE items, so all 6 abstain with `INSUFFICIENT_EVIDENCE` before the SQL leg runs; with abstention off all 6 get an `ANSWER` verdict, four with SQL evidence and two with no evidence.
- The LLM's "supported by the evidence?" check in the demo lowers confidence to 0.1 but still returns the answer; it does not abstain.
- Known bugs, not yet fixed:
  - Aggregate SQL adds the `-1` rows into sums: 매독(선천성) (congenital syphilis), nationwide 2015–2026, returns 22 instead of 31. A nationwide single-year question about a `-1` year gets −1 back, which passes the evidence gate (it treats only no rows, or rows whose counts are all zero or null, as missing), so the system answers instead of abstaining: with abstention on, 6 of the 7 sentinel items of the stress set (`eval/qa/confirmation.jsonl`, c050–c055) are answered this way. The `label_rule` text of the 7 sentinel items (c049–c055) says the disease was "not under surveillance that year"; the repository supports only that the store has no count for it (the generator now says so).
  - A disease name that the query parser does not know is dropped. Before the query runs, the SQL leg stops with `OUT_OF_SCHEMA` if the question names no known disease and no grade (제1급–제4급) and contains two or more Hangul syllables, ASCII letters or digits followed, with or without spaces, by a disease suffix (감염병·감염증·바이러스·병·열·증) and then a character other than a letter, digit or underscore, or the end of the question (so 폐병 does not trigger this check, while 지카 바이러스 does). Otherwise the unknown name is ignored and, if the question names no other disease, the figures are summed over all diseases. With abstention on, the unanswerable items g034 (코로나19) and g041 (결핵) are answered this way (all-disease counts by province), and so is a disease that the store spells differently (엠폭스 is stored as `@엠폭스`; c049 in the stress set). The parser never sets a grade either, so "2023년 제2급감염병 발생 건수" also returns the total over all diseases. (Validation in the same leg returns `OUT_OF_SCHEMA` for other reasons too, whatever disease is named: a year outside 2015–2026, as in g035, and the four 매독 stages, 1기·2기·3기·잠복, that the graph's disease list has but the store lacks.)
  - By-province results leave out `전남광주`, which carries its own counts in 2026 for 19 of the 64 diseases (e.g. 수두 197), so for those diseases the 2026 by-province rows sum to less than the nationwide figure. A question that names `전남광주` is matched to `전남` and `광주` separately.
  - A place name that is not one of the 17 provinces (e.g. 강남구, 읍면동) is ignored, so the query returns the nationwide figure: the unanswerable items g036 and g037 are answered this way.
  - The privacy patterns (`PII_PATTERNS` in `src/rca/tools/sql.py`) match surface strings, so they also refuse statistics and definition questions: two to four Hangul syllables followed by 환자, 씨 or 님 ("2023년 수두 환자 수"); any of the strings 이름·주소·성명·연락처·전화번호·주민등록번호·주민번호, even inside a longer word; 개인 followed by 정보·식별·이력 (so a question about the Act's 제76조의3 "개인정보처리 보고서 작성 및 공개" is refused); or two to four Hangul syllables, optionally followed by 씨·님·이·가, then 확진·양성·감염 and then 여부·인지·받·됐·되었 ("수두 감염 여부 통계"). Two answerable items of the 60 are refused this way (g015, g049). The SQL tool runs the same patterns again before every query, whatever the gates, so with the privacy gate off a matching question still gets no SQL result.
  - An article longer than 1,200 characters is split into one chunk per 호 (subparagraph), and the split drops its 항 (paragraph) text: 37 paragraphs (5,156 characters) of 제42조, 제49조, 제60조의2 and 제76조의2 are not indexed.
  - The cached embeddings are reused whenever the chunk count matches, even if the chunk text changed.
  - `scripts/build_graph.py` fails on a rebuild: it calls `shutil.rmtree` on the graph database, which is now a single file.
  - The step, token and per-tool budget limits are never given the executed steps, so only the deadline can trigger `BUDGET_EXCEEDED`.
  - Only the SQL tool's `SqlError` is mapped to a reason code. An sqlite error raised while the SQL tool loads its value whitelist (for example a store file without the `infectious_stats` table), an exception from the document or graph tool, or an LLM error during answer generation propagates, and the API returns HTTP 500.
  - The demo server numbers requests with a per-process counter that restarts at `api_00001` on each launch, so after a restart `data/runs/api.jsonl` holds repeated qids.
  - The demo server writes `backbone: "gpt-oss-20b"` on every trace line, whether or not an LLM ran and whatever `RCA_LLM_MODEL` names.
  - Resuming an interrupted evaluation run (`eval/run_eval.py`, `eval/run_confirmation.py`, `eval/shapley.py`, `eval/go_no_go/run_heldout_suite_v1.py`) treats every qid with a line containing `"_run"` as done. A query that raised leaves a `_run` line without a verdict and is skipped (`eval/shapley.py` then counts it as not answered); a killed process leaves the step lines written so far without a `_run` line, and the rerun writes those steps again; a line cut off mid-write is not detected: depending on where it was cut, the resume stops with a decode error, or it goes on and writes its next line onto the fragment, which readers that parse every line (such as `eval/make_results.py`) then fail on. No committed trace has a `_run` line without a verdict.
  - The cluster bootstraps (`eval/shapley_cluster_bootstrap.py`, `eval/cluster_bootstrap_main.py`) use a hand-made pairing of variant items that matches `twin_of` in `eval/qa/gold.jsonl` for 2 of its 6 pairs (g035, g036).
- This is planned orchestration, not autonomous multi-agent (ReAct is the v0.2 baseline).
- Decree-to-Act links (`DELEGATES_TO`) are the largest edge type (125 of 260). The rule takes every string of the form "법 제N조" in the text, paragraphs (항) and subparagraphs (호) of a Decree article; item (목) text is not read. It does not check that a citation delegates (Decree 제32조의3, for example, is about processing sensitive information) or that it names this Act: two edges come from other acts. 시행령 제20조's "같은 법 제43조" (의료법 제43조) becomes an edge to the Act's 제43조, and 시행령 제21조의2's "고용산재보험료징수법 제21조" becomes an edge to the Act's 제21조. The rule does not expand lists or ranges, so an article number written without its own "법" gets no edge: of "법 제11조부터 제13조까지 및 제15조" in 시행령 제32조의3, only 제11조 is linked. Citations within one statute are not extracted.
- The evaluation covers routing and abstention metrics only. Answer content is not scored: the evaluation generates no answer text, and there is no EM/F1 or manual scoring yet.
- Every committed trace directory except `eval/go_no_go/runs_v1/` (`eval/runs/`, `eval/runs_confirmation/`, and the older `eval/runs_before/`, `eval/runs_confirmation_legacy/`, `eval/runs_legacy_oldstore/`) carries two wrong metadata labels (`backbone`, and `kind` on route steps); see [eval/runs/README.md](../eval/runs/README.md). The three older directories are read by no script; `eval/runs_legacy_oldstore/` and `eval/runs_confirmation_legacy/` hold runs on the store built from the retired portal view, replaced on 2026-08-07. `eval/runs_before/loo_graph_path_not_found.jsonl` stops after 32 of the 60 items, and three of their files repeat a route step for one item, as a killed and resumed run leaves it.
- Domain independence is "claimed" from a single domain; empirical validation on a second domain is v0.2.
- LLM answer generation is slow on the shared GPU (~20 s/item). For demos, pre-caching plus a parallel video recording is recommended.
