# Execution traces

One JSONL per condition. One tool call = one line; one query ends with a `_run` line
carrying `verdict`, `answer_confidence`, `abstain_reason`, `route_pred`, `route_conf`, `cited`.
Every quantitative result in the paper is derived from these files.

- `proposed` — all five gates enabled (the deployed policy)
- `no_abstain` — every refusal gate disabled
- `loo_<code>` — that one gate disabled, the rest enabled
- `shap5_<letters>` — exactly the listed gates enabled
  (`E` evidence, `P` privacy, `S` schema, `G` graph, `R` router; `shap5_none` = none)

33 files × 60 queries. `eval/check_paper_numbers.py` re-derives every printed number from them.

## Known mislabel in these files

Two metadata fields in the **shipped** traces are wrong. They do not affect any decision,
verdict, count or metric — every analysis script ignores them — but they are wrong and we
have not rewritten the files, because the traces are the experimental record.

| field | what it says | what actually ran |
|---|---|---|
| `backbone` | `"gpt-oss-20b"` | no LLM. Both runners call `run_query(..., use_llm=False, generate=False)`. |
| `kind` on the 54 `route` steps | `"llm"` | rules. The same line records `via: "rules"` and `tokens_in`/`tokens_out` = 0. |

`backbone` was passed as a constant to `Tracer` regardless of configuration, and `kind` was
fixed at `"llm"` when the step opened, before the router fell back to rules. The step's own
output already contradicts it, which is how it was caught.

`generate_answer` appears **zero** times across all 33 files, so the paper's claim that
generation is disabled holds as stated.

Both bugs are fixed at the source (`src/rca/orchestrator.py`, `eval/run_eval.py`,
`eval/shapley.py`); any future run records what actually ran. Re-running all 33 conditions
purely to correct two labels would cost ~4.5 h and change no result, so it has not been done.
