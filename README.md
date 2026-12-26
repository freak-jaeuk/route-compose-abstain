# Route–Compose–Abstain (RCA)

> A multi-source question-answering platform that **selectively routes and composes**, per query,
> knowledge scattered across structured statistics · legal documents · a knowledge graph, and **abstains** when evidence is insufficient.

The domain is **infectious disease** (KDCA incidence statistics + 감염병예방법 (the Infectious Disease Control and Prevention Act) + a knowledge graph of the articles of the Act and its Enforcement Decree, and of disease grades). The orchestration is not tied to this domain in principle, but the shipped rules (router patterns, query parser, graph templates) are written for it, and no second domain has been tried.

## Why

Ordinary RAG sends every query through the same vector search. On numeric/aggregation queries, relational queries, and queries the data has no answer to,
this produces wasted computation and plausible-sounding wrong answers. RCA calls only the sources a given query needs,
checks the evidence per route, and then either answers (`ANSWER`) or abstains with a reason code (`ABSTAIN`).
A third outcome, `CLARIFY`, is defined in the state model but not implemented.

## Components

| Route | Backend | Queries handled | Example |
|---|---|---|---|
| SQL | SQLite (read-only) | numbers · aggregation · trends | "2023년 시도별 수두 발생 건수" (2023 chickenpox case counts by province) |
| Document | dense (BGE-m3-ko, in-memory NumPy) + BM25(kiwi) + reranker; an article asked for by its number is looked up in the Act's own article list, without a model | definitions · descriptions | "제2급감염병 신고 기한은?" (what is the reporting deadline for a Class 2 infectious disease?) |
| Graph | Ladybug (openCypher) | relations · hierarchy | "제8조의2가 시행령에 위임한 규정" (the provisions Article 8-2 delegates to the Enforcement Decree) |
| Composite | the question split into a document clause and a statistics clause, one leg each | compound | "제2급감염병의 신고 기한을 설명하고 2023년 수두 발생 건수도 알려줘" (explain the Class 2 reporting deadline + the number of chickenpox cases in 2023) |
| Abstain | — | no evidence | "김철수 확진 여부" (whether a named individual is a confirmed case — PII) · "2030년 전망" (2030 outlook — out of range) |

The pipeline runs as a LangGraph `StateGraph` (`src/rca/workflow.py`). The abstention gates are deterministic code nodes, not LLM decisions, and every leg checks the 180-second deadline before it starts. When an LLM writes the answer, as in the demo, it can refuse on top of them by reporting that the evidence does not support one. The plain loop it was ported from (`run_query` in `src/rca/orchestrator.py`) stays as the reference engine (`--engine loop` for the runners, `RCA_ENGINE=loop` for the demo server); the two gave the same verdicts and the same trace lines on the 7,130 runs in `eval/runs/`, `eval/runs_confirmation/` and `eval/go_no_go/runs_v1/` when the port was made, and give them on 3,828 scripted runs (174 scripts × 11 gate sets × answer generation on and off, `python -m rca.workflow`).

Two more engines, `multi` and `single` (`src/rca/multi.py`), let an LLM call the tools for questions with several parts. In `multi` a supervisor agent hands the parts to three specialist agents (statistics, law, relations); `single` is one agent with all three tools, the baseline; whether the team does better than it is open ([limits](docs/IMPLEMENTATION.md#7-limitations-honestly)). The privacy screen, the look-ups, the check that every part has its evidence, and the limits stay in code that the LLM cannot skip: if one part has no evidence, the whole question is refused ([how it works](docs/IMPLEMENTATION.md#35-llm-agents-multipy)). The demo server uses both: the pipeline answers first, and a question that it refuses, except for privacy, goes to `multi`. The committed evaluation below does not cover the agents.

The pipeline (engine `graph`):

```mermaid
graph TD;
	__start__([start]) --> privacy_gate;
	privacy_gate -.-> abstain;
	privacy_gate -.-> router;
	router -.-> abstain;
	router -.-> sql;
	router -.-> document;
	router -.-> graph;
	document -.-> sql;
	document -.-> evidence_gate;
	document -.-> abstain;
	sql -.-> evidence_gate;
	sql -.-> abstain;
	graph -.-> evidence_gate;
	graph -.-> abstain;
	evidence_gate -.-> compose;
	evidence_gate -.-> abstain;
	compose -.-> abstain;
	compose -.-> __end__([end]);
	abstain --> __end__;
```

In the committed evaluation, which predates the composite split, with abstention on all 6 composite items abstain: the document leg, searched with the whole question, returns no chunk above the reranker's score floor, so the SQL leg never runs. With abstention off all 6 get an `ANSWER` verdict: four with SQL evidence and two with no evidence at all.

## Data (all public)

| Store | Scale | Source |
|---|---|---|
| Structured | 15,360 rows (64 diseases × 2015~2026 × 20 regions), of which 600 are `-1`, a value the portal exports instead of a count for 30 disease-years (all 20 regions at once); the store has no counts for those years. Queries leave them out of every sum, and a question that covers such a cell is not answered | [KDCA Infectious Disease Portal](https://dportal.kdca.go.kr) |
| Document | 213 chunks of 감염병예방법 (the Act; long articles split by paragraph — the committed evaluation used an earlier 202-chunk build that dropped the paragraph text of 4 long articles). The Enforcement Decree is fetched too and feeds the graph; the Enforcement Rules are fetched but not used yet | [Korean Law Information Center](https://www.law.go.kr) |
| Graph | 285 nodes (213 articles · 68 diseases · 4 grades) · 303 edges: 168 Decree-to-Act citation links (`DELEGATES_TO`), 67 grade links, 68 links to Article 2 (the committed evaluation used an earlier build with 125 citation links) | articles parsed from the statutes above; Decree-to-Act links from "법 제N조" citations and the list and range members that follow them, found by regular expression (no LLM; citations, not checked to be delegations, see [known limitations](docs/IMPLEMENTATION.md#7-limitations-honestly)); disease records and grade assignments from the join hub (the 4 grade nodes are fixed in code) |
| Join hub | 67 of the 68 statistical disease types matched to a statutory grade (98.5%) | `data/disease_hub.csv` |

## Running

```bash
pip install -r requirements.txt

# 1) Build the data (collect from public APIs → build the stores)
python scripts/fetch_kdca_edw.py        # collect incidence statistics (current EDW view; sequential, ~15 min)
LAW_OC=YOUR_OC_KEY python scripts/fetch_law.py  # 3 statutes; LAW_OC is your law.go.kr Open API key (without it, the script uses "test"); --selftest checks its rules offline
# The join hub data/disease_hub.csv is committed. scripts/build_disease_hub.py rebuilds it from
# data/law/law_grade_diseases.json, which no script in this repository produces.
python scripts/build_sqlite.py          # structured store
python scripts/build_document_chunks.py # document chunking
python scripts/build_graph.py           # knowledge graph (builds next to the old graph and swaps it in when done;
                                        # a graph folder left by an old Kùzu build at that path must be removed by hand)
# These write into data/. The committed traces and the heldout_v2 "before" run use the stores already there, so to
# rebuild next to them, build into another folder and point RCA_DATA_DIR at it (all three stores must be there;
# the agents stop at start when one is missing):
#   python scripts/build_document_chunks.py --out data_v2/documents/law_chunks.jsonl
#   python scripts/build_graph.py --out data_v2/graph/idc.kuzu        # a file path, not a folder
#   (--out must name a file called law_chunks.jsonl or idc.kuzu, otherwise nothing is written. build_graph.py
#   also refuses an existing folder or link; build_document_chunks.py follows a link and checks and rewrites its target)
#   mkdir -p data_v2/structured && cp data/structured/kdca.db data_v2/structured/
#   RCA_DATA_DIR=data_v2 PYTHONPATH=src python eval/run_eval.py --out eval/out/run_v2
# First run only: download the embedding and reranker models through the document agent's self-check.
# Later runs load them from the Hugging Face cache (src/rca/tools/docs.py sets HF_HUB_OFFLINE=1 unless it is set).
HF_HUB_OFFLINE=0 PYTHONPATH=src python -m rca.tools.docs

# 2) Demo server (the LLM is an OpenAI-compatible endpoint, default http://localhost:30070/v1)
#    The pipeline answers first. A question that it refuses, except for privacy, goes to the agent team (`multi`), which needs a
#    server with tool calling, for example
#      vllm serve openai/gpt-oss-20b --reasoning-parser openai_gptoss --enable-auto-tool-choice --tool-call-parser openai
#    The response names the engine that answered ("engine").
#    Without a reachable LLM the router falls back to rules, and an answer is its evidence list, not generated text;
#    the response marks such an answer with "degraded": true. Only JSON requests (Content-Type: application/json) from this site are accepted,
#    and the Host must be in RCA_ALLOWED_HOSTS (comma-separated host names without a port, default localhost,127.0.0.1).
#    A question longer than 1,000 characters gets HTTP 422.
#    A refusal says in Korean why and what to do next ("message"), names the cause when it is known ("abstain_detail"),
#    and every reply has a "qid" to find its lines in the log. An internal error gives HTTP 500 with that qid and no answer.
#    Every reply and /health name the statute's effective date and the day the statistics were fetched ("sources"): neither renews itself.
PYTHONPATH=src uvicorn rca.api:app --port 8000 --workers 1
#   → http://localhost:8000  (single-page UI)
#    RCA_ENGINE=graph, loop, multi or single runs one engine only. multi and single do not fall back to rules: without the
#    LLM server a question gets HTTP 503.

# 3) Evaluation: 60 items × 6 conditions (abstention ON/OFF + 4 leave-one-out).
#    No LLM is called: rule router, answer generation off.
#    The committed traces (eval/runs/ and the other trace folders under eval/) are a read-only baseline.
#    run_eval.py writes only to the folder given by --out (relative paths start at the repository root).
#    Inside this repository it accepts only folders under eval/out/ (ignored by git); it also refuses a
#    folder of another checkout that holds committed files and a folder with a linked file directly in it
#    (docs/IMPLEMENTATION.md lists the rules and the paths they miss; inside a git checkout it needs git 2.12 or newer).
#    Within its --out folder it resumes per item
#    (eval/shapley.py can share the folder; the other runners need their own). It first loads the document
#    chunks and the graph from step 1 (and the embedding model if the chunk embeddings are not cached yet).
PYTHONPATH=src python eval/run_eval.py --out eval/out/run1
python eval/analyze_eval.py eval/out/run1   # with no argument it reads the committed eval/runs/

# 4) Rule engine, one LLM agent and the agent team on multi-part questions (needs the same server; not part of the committed evaluation).
PYTHONPATH=src python eval/run_multi.py --out eval/out/multi1

# check_paper_numbers.py needs only committed files (traces, gold labels, analysis JSONs). Checks that
# need locally built data (the structured store and document chunks, the raw statistics CSVs) are
# reported as skipped when those files are absent. CI (.github/workflows/checks.yml) runs it on every
# push and pull request, together with make_results.py --check, the self-checks of src/rca/state.py,
# src/rca/trace.py, src/rca/tools/sql.py, src/rca/tools/statute.py, eval/score_multi.py and eval/run_multi.py, the self-tests of three analysis scripts, and a byte-compile
# of src/, eval/ and scripts/. A second job runs the pipeline's own self-checks (parsing, gates, both engines, API, agents)
# with scripted tools and a fake LLM.
python eval/check_paper_numbers.py
```

The LLM endpoint is set with `RCA_LLM_BASE` (the base URL including `/v1`; default `http://localhost:30070/v1`) and `RCA_LLM_MODEL`. It must serve OpenAI-style `GET /models` and `POST /chat/completions` without an API key (none is sent). The server checks `GET /models` (HTTP 200, 5-second timeout) before LLM routing and, separately, before answer generation: a failed check before routing means rule routing, and a failed check before generation means the answer is the evidence list. With the default engine it checks once more (1-second timeout) before a refused question goes to the agent team; if that check or a call of the team fails, the refusal stands (when only the call that writes the answer fails, the answer is the team's evidence list, as below). A chat call has a 60-second timeout, and its reply must contain a JSON object within the call's token limit (1,024 tokens for routing, 2,000 for an answer, 4,000 when more than three chunks of the Act are the evidence; a reasoning model such as the default gpt-oss-20b can spend them before answering). The routing call also sends a JSON schema for its reply (`response_format`, which vLLM and SGLang enforce); a server that rejects this field counts as a failed call. A routing call that fails (HTTP, timeout or JSON error) or whose reply has no numeric `conf` (missing, a string or a boolean) falls back to the rules; a reply whose `route` is missing or unknown means ABSTAIN. An answer call that fails, or whose reply lacks a non-empty string `answer`, a boolean `supported` (or the string `"true"` or `"false"`) or a numeric `confidence` between 0 and 1, gives the evidence list instead, marked `"degraded": true` in the response and in the trace. `supported` false, or a confidence of 0.1 or less, refuses the question (`INSUFFICIENT_EVIDENCE`). So does a wording check on answers from statistics alone when it finds people counted who are not called patients; it does not find every such answer. Embedding and reranking run on CPU by default (`RCA_DEVICE` overrides).

## Evaluation — does abstention prevent answers to unanswerable questions?

The numbers in this section and the next come from the committed traces (`eval/runs/`), made by the code and stores before the fixes listed in [docs/IMPLEMENTATION.md §7](docs/IMPLEMENTATION.md#7-limitations-honestly) (for example, the current code refuses the four unanswerable items that the committed run answers). The fixes are measured on a separate set built and frozen before them (`eval/qa/heldout_v2.jsonl`), except the changes to the LLM answer prompt and to how its reply is read, because the held-out runs make no LLM calls, the later widening of the privacy screen's bracket rule, and the fixes found while the agent engines were built and while the LLM router was tested. The last two fixes have a set of their own, `eval/qa/heldout_v3.jsonl`, also frozen before them: refusing composite questions that get only half an answer when the failing part's own guard is switched off (the default configuration already refused these), and statute lookup by article number. Those results are not reported here.

Evaluation conditions: rule router, answer generation off, no LLM calls. **Risk** is the share of
answered items whose gold label is unanswerable; answer text is neither generated nor scored. With
generation off, confidence is a heuristic: it grows with the evidence count for answers, and
abstentions get a fixed low value or the router's score. All conditions run the same router and
retriever code; only the set of enabled abstention gates differs. An enabled gate that fires ends the
run with `ABSTAIN`; a disabled gate lets the query continue. 60 items (44 answerable + 16 unanswerable;
6 of the unanswerable items are written as variants of answerable ones, marked by the `twin_of` field of
`eval/qa/gold.jsonl`). The metrics below are read from [eval/RESULTS.md](eval/RESULTS.md) (risk 0.098 is
its 4 of 41), which `eval/make_results.py` generates from the traces, the gold labels and the analysis
JSON files in `eval/`.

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

- **On these 60 items, the shipped configuration is dominated.** The evidence gate alone answers 41 of 60 at
  risk 0.098 (4 of 41) — six more answered items than the full five-gate policy, and *the same four*
  unanswerable items answered (g034, g036, g037, g041: each names a disease or place that the store does not
  have, and the query parser of the committed run dropped the name; the current parser refuses all four, see
  [docs/IMPLEMENTATION.md §7](docs/IMPLEMENTATION.md#7-limitations-honestly)).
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
([`eval/shapley.py --game 5`](eval/shapley.py); traces in `eval/runs/`: the 26 `shap5_*` files plus `proposed`
and the five `loo_*` runs). The other three
codes were enabled in all 32 reruns and fired in none, so they are dummy players with φ = 0.
They stay silent for different reasons: `SOURCE_CONFLICT` has no code path that emits it;
`BUDGET_EXCEEDED` can come only from the 180-second deadline (the step and token limits are never
given the executed steps), and no query reached it; `SQL_EXECUTION_FAILURE` has an emitter that this
workload never triggers.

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
For those three, removing the trigger does not stop its queries from being abstained; it only changes
*which* gate catches them. Drop `PRIVACY_RESTRICTED` and all of its items fall through to
`LOW_ROUTER_CONFIDENCE`; drop `OUT_OF_SCHEMA` or `GRAPH_PATH_NOT_FOUND` and they fall through to
`INSUFFICIENT_EVIDENCE`. The answered sets come back byte-identical, which forces LOO = 0
exactly. Abstention triggers **cascade**, so one-at-a-time ablation measures a contribution
only when nothing downstream catches the query.

The evidence gate carries **48% of the total risk reduction** (φ = −0.074) while
leave-one-out gives it the opposite sign (+0.014).

## Documentation

| Document | Contents |
|---|---|
| [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) | What actually runs today, and known limitations |
| [docs/TECHNICAL_OVERVIEW.md](docs/TECHNICAL_OVERVIEW.md) | Narrative overview of what is built — flow · components · stack — with the designed-but-unbuilt parts marked |
| [ARCHITECTURE_v1.md](ARCHITECTURE_v1.md) | System design written before the agents were built — trace schema · security boundary · ADRs (parts not built; see its banner) |
| [docs/RESEARCH_PLAN_v2.md](docs/RESEARCH_PLAN_v2.md) | Research design as planned — evaluation set · labeling · metrics (the shipped evaluation is smaller; see its banner) |
| [eval/RESULTS.md](eval/RESULTS.md) | Measured results |

## Design points

- **Instrumentation first** — 1 tool call = 1 JSONL line. The routing and abstention metrics are computed from this log joined with the gold labels.
- **A successful tool call ≠ sufficient evidence** — even when retrieval returns results, an answer is given only after the evidence gate is passed.
- **The graph is built without an LLM** — articles come from the statute JSON, citations of the form "법 제N조" ("Article N of the Act") in the Enforcement Decree, with the list and range members that follow them, are matched by regular expression (reproducible; citations, not checked to be delegations), and the disease grades come from the join hub.
- **Security is not negotiable** — SQL is read-only · SELECT-only · parameter-bound · whitelisted; questions that match person-identifying patterns are refused before routing (a pattern list, run after masking disease names and article titles: it can miss person-identifying questions and refuse some others).

## Notice

The output of this repository is **not medical or legal advice**; it is reference material grounded in public statistics and statutes. The source data contain no personal records. Questions that pass the privacy screen are logged in full in `data/runs/api.jsonl` in this repository, wherever the server was started (the folder is ignored by git, and only the user who started the server can read the file); a question refused as person-identifying leaves only a summary line (time, verdict and reason code) without its text, and the reply does not repeat it. Nothing is sent to a tracing service: the LangGraph engine ignores LangSmith settings in the environment. When an LLM endpoint is reachable, a question that passes the privacy screen is sent to it for routing unless the request sets `use_llm` to false, and a question that the gates do not refuse is also sent to it, with its evidence, for answer generation, whatever `use_llm` is. With the default engine, a question that the pipeline refuses can then be sent again, with its parts and what the tools found, unless it was refused for privacy or `use_llm` is false; the engines `multi` and `single` can send this for any question that passes the privacy screen.
Statute full texts are not redistributed but reproduced via `scripts/fetch_law.py` (source: 법제처 / Ministry of Government Legislation, KOGL).

## License

MIT (code) / data follows the license of each source.
