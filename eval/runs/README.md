# Execution traces

One JSONL per condition. One tool call = one line; one query ends with a `_run` line
carrying `verdict`, `answer_confidence`, `abstain_reason`, `route_pred`, `route_conf`, `cited`.
The routing and abstention metrics are computed from these files joined with the gold labels; the other
printed numbers come from the analysis JSON files in `eval/` and from the data files.

- `proposed` — all five gates enabled (the deployed policy)
- `no_abstain` — every refusal gate disabled
- `loo_<code>` — that one gate disabled, the rest enabled
- `shap5_<letters>` — of the five gates, exactly the listed ones enabled
  (`E` evidence, `P` privacy, `S` schema, `G` graph, `R` router; `shap5_none` = none of the five;
  the three triggers that never fire on these 60 items stay enabled, see `eval/shapley.py`)

33 files × 60 queries. `eval/check_paper_numbers.py` checks a fixed list of printed numbers against these traces,
the gold labels and the analysis JSON files in `eval/` (and, when they are built locally, the store, the
document chunks and the raw CSVs).

These files are a read-only baseline: the evaluation runners refuse to write into this folder or a folder
inside it, and write new traces to the folder given by `--out` (for example `eval/out/<name>`; see
`rca.trace.check_out`). This holds for the runners of this checkout and of other checkouts, except in the
cases docs/IMPLEMENTATION.md lists (for example this folder reached through another mount, such as a bind
mount or a container volume, or this folder moved away and replaced by a symbolic link).

## Known mislabel in these files

Two metadata fields in the **shipped** traces are wrong. They do not affect any decision,
verdict, count or metric — every analysis script ignores them — but they are wrong and we
have not rewritten the files, because the traces are the experimental record.

| field | what it says | what actually ran |
|---|---|---|
| `backbone` | `"gpt-oss-20b"` | no LLM. Both runners call `run_query(..., use_llm=False, generate=False)`. |
| `kind` on every `route` step (1,884 across the 33 files) | `"llm"` | rules. The same line records `via: "rules"` and `tokens_in`/`tokens_out` = 0. |

`backbone` was passed as a constant to `Tracer` regardless of configuration, and `kind` was
fixed at `"llm"` when the step opened, before the router fell back to rules. The step's own
output already contradicts it, which is how it was caught.

`generate_answer` appears **zero** times across all 33 files, so the paper's claim that
generation is disabled holds as stated.

Both bugs are fixed at the source (`src/rca/orchestrator.py`, `eval/run_eval.py`,
`eval/shapley.py`, `eval/run_confirmation.py`): these runners now write `backbone: null`, and a `route` step
records `kind: "rules"` when the rule router ran. Rows already in these files keep the old values. The runners
no longer write into this folder, and they refuse to resume in an `--out` folder whose finished rows lack the
`engine` and `data` fields that runners now write (a copy of these files, for example) or name another engine or
store; `eval/shapley.py` still computes from such a copy when every condition in it is complete. The demo server (`src/rca/api.py`) also writes
`backbone: null` to `data/runs/api.jsonl`; its `route` and `generate_answer` lines name the model that the LLM reply
reported (`model`) when an LLM ran. Re-running all 33 conditions
purely to correct two labels would cost ~4.5 h and change no result, so it has not been done.
