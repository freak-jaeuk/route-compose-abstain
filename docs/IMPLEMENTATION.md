# Implementation Status and Technology Stack

This document covers **only what actually runs in the repository today**. For design intent see [ARCHITECTURE_v1.md](../ARCHITECTURE_v1.md); for a technical overview see [TECHNICAL_OVERVIEW.md](TECHNICAL_OVERVIEW.md).

- **about 10,000 lines** of Python (`src/rca` about 2,300 · `scripts` about 900 · `eval` about 7,200 — `eval` is more than two thirds of these lines)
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
├── shapley.py --game 5     32-configuration lattice; skips conditions whose trace in the `--out` folder has a finished attempt (a `_run` line with a verdict) for every item (see §2 on resuming; the proposed, loo_* and shap5_* traces in eval/runs/ come from it)
├── analyze_eval.py         trace → metrics
├── make_results.py         generates RESULTS.md
├── check_paper_numbers.py  checks a fixed list of printed numbers
└── analyze.py              metrics for the stub demo's traces only
```

`state.py`, `trace.py`, `llm.py`, `router.py` and the three tools carry a `__main__` self-check; `api.py` and `orchestrator.py` do not (the orchestrator is exercised by `eval/run_eval.py`). Every `scripts/*.py` prints verification figures when run.

The four evaluation runners (`eval/run_eval.py`, `eval/run_confirmation.py`, `eval/shapley.py`, `eval/go_no_go/run_heldout_suite_v1.py`) write traces only to the folder named by `--out` (relative paths start at the repository root; `eval/out/` is ignored by git), and `eval/shapley.py` writes its result JSON there too. They, and the analysis scripts below that write a JSON file, stop when the `rca` package they import lies in another copy of the repository than the script itself (a copied `eval/` run with `PYTHONPATH` set to another checkout's `src`, a `src` link to another checkout, or a notebook that has already imported `rca` from another checkout), because relative paths, the committed baseline and the result JSON would then belong to that other copy.

Before loading any model, `rca.trace.check_out` refuses:

- a path that is a file, the repository root and any folder that contains it;
- any other folder inside this repository except those under `eval/out/`, so a copy of the repository without `.git`, or with a new repository of its own, still refuses its committed trace folders (the rule protects the copy whose own scripts run);
- in every git checkout that contains the folder (this one, another clone or a worktree; when one repository lies inside another, each of them), a folder that holds files git tracks (in the index or in `HEAD`) or lies inside a folder holding tracked `*.jsonl` files;
- a folder that directly contains a symbolic link, a hard-linked file or an entry that is neither a file nor a folder (a FIFO, which blocks when opened until another process opens it too, a socket, which cannot be opened, or a device file, which can block or never end), and a folder whose entries it cannot list. Runners and analysis scripts write and read only the files directly in the folder, so what lies inside its subfolders does not count.

It also stops when it cannot tell what a checkout has committed: when git fails or does not finish within two minutes (for example when `HEAD` names a commit whose files git cannot read, or a FIFO inside `.git` makes git wait); when `HEAD` names no commit (an empty, broken or lost branch reference, an orphan branch, or a reference to a tree or another object that is not a commit; a tag of a commit counts as that commit; `HEAD` itself is read, not looked up as a name, so a tag or another reference named `HEAD` does not stand in for a missing branch or a lost `HEAD` entry of a reftable repository) and the repository may hold a commit (a file in its reference, reflog or object folders cannot be read or is not a regular file, a folder there is a symbolic link, a pack there has no index or the index of another pack, a reference or reflog leads to a commit, the object store holds a commit object or an object git cannot read, or git prints an error or a warning other than the lines it prints for every command, such as configuration warnings); or when a folder holds a `.git` that git does not read as that folder's checkout (an empty `.git` folder or a broken `.git` link, for example). So only a repository without any commit object is read from its index alone. Its reference, reflog and object folders are checked first, because git skips reference, reflog and pack files it cannot read, and packs without their own index, mostly without a warning; folder links there are not followed, because links that point back up would make the walk run without end. git runs without the inherited `GIT_*` variables, without replace references (`--no-replace-objects`) and without fetching the objects a partial clone lacks (`GIT_NO_LAZY_FETCH`; git older than 2.44 ignores it and fetches them), so a folder in a partial clone that never fetched `HEAD`'s trees is refused; folders outside any git checkout are checked without calling git. Folders inside a checkout need git 2.12 or newer, whose `git show-ref --verify HEAD` reads `HEAD` itself; with older git they are all refused, with a message that says so. So the committed traces stay a read-only baseline. The check finds a committed folder only through a `.git` above the folder's resolved path and, inside this repository, through the name of that resolved path. So it misses a committed folder reached through another mount (a bind mount, a container volume, a network mount; this includes this repository's own `eval/` or `eval/runs` mounted at another path, while a mount of the whole checkout is recognised through its `.git`), a folder of another checkout reached through a path that differs only in letter case on a case-insensitive file system (the macOS default), one in a work tree that has no `.git` file or folder of its own (one that finds its repository through `GIT_DIR`, for example), a committed folder that has been moved away and replaced by a symbolic link (the check follows the link and judges the folder the files now live in, outside the checkout or under `eval/out/`; only an analysis script's own committed folder is checked for such a link), and one in a checkout that has lost its references, its reflogs and its index, and whose commit objects are lost as well, remain only, unreadable, in another repository whose objects it borrows (git alternates), or remain only in a pack whose index is corrupt (git reads objects through the index without checking it; `git verify-pack` reports it). Such a checkout looks like a repository with no commits.

`rca.trace.read_traces`, which the analysis scripts and `eval/shapley.py` use, reads the `*.jsonl` files directly in a folder, not its subfolders (also not a subfolder whose name ends in `.jsonl`). It returns only the lines of finished attempts: the lines one query wrote, ending in a `_run` line that has a verdict. An attempt that ended in an exception or Ctrl-C (a `_run` line without a verdict), the steps a killed process left without a `_run` line, and a line cut off mid-write (not JSON, or not UTF-8) are left out and reported as broken lines; the runners rerun those items when resumed with the same `--out`, and a runner closes a cut last line before it appends. When one condition has two finished attempts for the same item (two runs mixed in one file or folder), `read_traces` stops, and so does a runner before it loads models. Item-set checks look at every readable line, finished or not (`rca.trace.all_qids`). `rca.trace.out_dir` also stops a runner, before it loads models, when one of those files holds qids outside the runner's item set, when `--out` ends in `.jsonl`, or when the folder holds a subfolder named `<condition>.jsonl`, so runners with different item sets need separate folders; `eval/run_eval.py` and `eval/shapley.py` run the same 60 items and can share a folder (`shapley.py` reuses `proposed` and `loo_*`). `eval/shapley.py --dry` checks the folder but does not create it.

The analysis scripts that go with them (`eval/analyze_eval.py`, `eval/analyze_confirmation.py`, `eval/go_no_go/analyze_heldout_v1.py --runs`, `eval/trigger_ablation.py`, `eval/refusal_causes.py`) take a trace folder and read the committed one when given none. Those that write a JSON file write it to the committed path when they read the committed folder (also when the path goes through `..` or a symbolic link; a path that differs only in letter case is refused; when the committed folder itself has been replaced by a link to another folder, they stop) and into the given folder otherwise, so that folder must pass the same check (`rca.trace.analysis_paths`). They do not check the committed JSON file itself: if it has been replaced by a link, writing it changes the file the link points to, even a committed trace (`git status` shows the link as `T`); every script that rewrites a committed file (`eval/make_results.py` too) writes through such a link. To analyse another committed folder, copy it under `eval/out/` first, and do not resume a runner in that copy: it would add rows from the current code to the old traces.

CI (`.github/workflows/checks.yml`) runs `eval/check_paper_numbers.py`, `eval/make_results.py --check`, the self-checks of `state.py`, `trace.py` and `tools/sql.py`, and a byte-compile of `src/`, `eval/` and `scripts/` on every push and pull request. It installs only pydantic. The checks that need the store, the document chunks or the raw CSVs report themselves as skipped, because those files are not committed (they are gitignored) and CI neither downloads nor builds them.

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
| Orchestration | LangGraph `StateGraph` (`src/rca/workflow.py`, the default engine), ported from the plain Python loop `run_query` (`src/rca/orchestrator.py`, kept as the reference engine `loop`); a fixed plan per route | Explicit control of abstention: the gates are deterministic code nodes. The two engines give the same verdicts and trace lines on all 7,130 committed evaluation runs (document hits replayed from the traces, SQL and graph run for real), on 3,480 scripted gate combinations (`python -m rca.workflow`) and on a live run of the 60 items. Only the deadline is enforced: a 180-second elapsed-time check before each leg, for evaluation and API alike; it does not interrupt a running leg. `recursion_limit` (25) is a safety net for the graph's step count, not a budget. There are no retries |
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
  - Aggregate SQL adds the `-1` rows into sums: 매독(선천성) (congenital syphilis), nationwide 2015–2026, returns 22 instead of 31. A nationwide single-year question about a `-1` year gets −1 back, which passes the evidence gate (it treats only no rows, or rows whose counts are all zero or null, as missing), so the system answers instead of abstaining: with abstention on, 6 of the 7 sentinel items of the stress set (`eval/qa/confirmation.jsonl`, c050–c055) are answered this way.
  - A disease name that the query parser does not know is dropped. Before the query runs, the SQL leg stops with `OUT_OF_SCHEMA` if the question names no known disease and no grade (제1급–제4급) and contains two or more Hangul syllables, ASCII letters or digits followed, with or without spaces, by a disease suffix (감염병·감염증·바이러스·병·열·증) and then a character other than a letter, digit or underscore, or the end of the question (so 폐병 does not trigger this check, while 지카 바이러스 does). Otherwise the unknown name is ignored and, if the question names no other disease, the figures are summed over all diseases. With abstention on, the unanswerable items g034 (코로나19) and g041 (결핵) are answered this way (all-disease counts by province), and so is a disease that the store spells differently (엠폭스 is stored as `@엠폭스`; c049 in the stress set). The parser never sets a grade either, so "2023년 제2급감염병 발생 건수" also returns the total over all diseases. (Validation in the same leg returns `OUT_OF_SCHEMA` for other reasons too, whatever disease is named: a year outside 2015–2026, as in g035, and the four 매독 stages, 1기·2기·3기·잠복, that the graph's disease list has but the store lacks.)
  - By-province results leave out `전남광주`, which carries its own counts in 2026 for 19 of the 64 diseases (e.g. 수두 197), so for those diseases the 2026 by-province rows sum to less than the nationwide figure. A question that names `전남광주` is matched to `전남` and `광주` separately.
  - A place name that is not one of the 17 provinces (e.g. 강남구, 읍면동) is ignored, so the query returns the nationwide figure: the unanswerable items g036 and g037 are answered this way.
  - The privacy patterns (`PII_PATTERNS` in `src/rca/tools/sql.py`) match surface strings, so they also refuse statistics and definition questions: two to four Hangul syllables followed by 환자, 씨 or 님 ("2023년 수두 환자 수"); any of the strings 이름·주소·성명·연락처·전화번호·주민등록번호·주민번호, even inside a longer word; 개인 followed by 정보·식별·이력 (so a question about the Act's 제76조의3 "개인정보처리 보고서 작성 및 공개" is refused); or two to four Hangul syllables, optionally followed by 씨·님·이·가, then 확진·양성·감염 and then 여부·인지·받·됐·되었 ("수두 감염 여부 통계"). Two answerable items of the 60 are refused this way (g015, g049). The SQL tool runs the same patterns again before every query, whatever the gates, so with the privacy gate off a matching question still gets no SQL result.
  - An article longer than 1,200 characters is split into one chunk per 호 (subparagraph), and the split drops its 항 (paragraph) text: 37 paragraphs (5,156 characters) of 제42조, 제49조, 제60조의2 and 제76조의2 are not indexed.
  - The step, token and per-tool budget limits are never given the executed steps, so only the deadline can trigger `BUDGET_EXCEEDED`.
  - An exception raised by the document or graph tool is not mapped to a reason code: it propagates, and the API returns HTTP 500.
- Three labels of `eval/qa/heldout_v1.jsonl` rest on quirks of the stores, so fixing the store or the parser would score a correct fix as an error: h130 (지카바이러스 감염증 is labelled out of schema because the statute spaces the name and the store does not; the store has 2019 rows), h141 (labelled `GRAPH_PATH_NOT_FOUND` because the graph does not expand the range '법 제45조부터 제47조까지' in Decree 제32조의3) and h087 (labelled answerable on a single edge from Decree 제20조, whose '같은 법 제43조제2항' cites the Medical Service Act). Before/after comparisons on heldout_v1 leave these three items out.
  - The cluster bootstraps (`eval/shapley_cluster_bootstrap.py`, `eval/cluster_bootstrap_main.py`) use a hand-made pairing of variant items that matches `twin_of` in `eval/qa/gold.jsonl` for 2 of its 6 pairs (g035, g036).
- This is planned orchestration, not autonomous multi-agent (ReAct is the v0.2 baseline).
- Decree-to-Act links (`DELEGATES_TO`) are the largest edge type (125 of 260). The rule takes every string of the form "법 제N조" in the text, paragraphs (항) and subparagraphs (호) of a Decree article; item (목) text is not read. It does not check that a citation delegates (Decree 제32조의3, for example, is about processing sensitive information) or that it names this Act: two edges come from other acts. 시행령 제20조's "같은 법 제43조" (의료법 제43조) becomes an edge to the Act's 제43조, and 시행령 제21조의2's "고용산재보험료징수법 제21조" becomes an edge to the Act's 제21조. The rule does not expand lists or ranges, so an article number written without its own "법" gets no edge: of "법 제11조부터 제13조까지 및 제15조" in 시행령 제32조의3, only 제11조 is linked. Citations within one statute are not extracted.
- The evaluation covers routing and abstention metrics only. Answer content is not scored: the evaluation generates no answer text, and there is no EM/F1 or manual scoring yet.
- Every committed trace directory except `eval/go_no_go/runs_v1/` (`eval/runs/`, `eval/runs_confirmation/`, and the older `eval/runs_before/`, `eval/runs_confirmation_legacy/`, `eval/runs_legacy_oldstore/`) carries two wrong metadata labels (`backbone`, and `kind` on route steps); see [eval/runs/README.md](../eval/runs/README.md). The three older directories are read by no script; `eval/runs_legacy_oldstore/` and `eval/runs_confirmation_legacy/` hold runs on the store built from the retired portal view, replaced on 2026-08-07. `eval/runs_before/loo_graph_path_not_found.jsonl` stops after 32 of the 60 items, and three of their files repeat a route step for one item, as a killed and resumed run leaves it.
- Domain independence is "claimed" from a single domain; empirical validation on a second domain is v0.2.
- LLM answer generation is slow on the shared GPU (~20 s/item). For demos, pre-caching plus a parallel video recording is recommended.
