# Project guide for AI assistants

ai-jlu holds proofs of concept, benchmarks and tests around AI inference and tooling. Today it holds one study, `llm-moe-bench/`: the data and lab notebook behind the pepitedata.com series.

Work directly: read the relevant code or notebook entry, make the change, prove it, and commit only when asked, with a message that matches recent history. No automated workflow system manages this project.

## Layout

| Path | What |
|---|---|
| `README.md` | Index of this repo's folders |
| `llm-moe-bench/README.md` | Hardware, method, run status, reproduce steps, data dictionary |
| `llm-moe-bench/NOTEBOOK.md` | Dated lab notebook: predictions, results, corrections |
| `llm-moe-bench/data/` | One folder per run: trials, per-request records, cache stats, derived files |
| `llm-moe-bench/scripts/` | Job files that produced each run, plus analysis and figure code |
| `llm-moe-bench/figures/` | Charts from `scripts/`, and Grafana captures from `grafana_shots.py` |

## Done means proven

Show each change working on the artifact it touches before calling it done.

- An analysis or figure script: re-run it on the inputs in `data/` (commands in the README "Reproduce" section), read the output, and view any figure it regenerates. Telemetry and Grafana captures also need the Prometheus and Grafana stack.
- A number in the README or notebook comes from a script or a `data/` file you can name. Re-derive it before you write it.
- A change to `tune.py` or to a job file in `scripts/` is proven only by a run on gaia. That waits for the owner's go-ahead; report the change as unproven until then.
- There is no test suite yet.

## Measurement

A speed number is only as good as its setup. The notebook records these traps:

- **Unique prompt per request.** When AIPerf reused warmup prompts, the server answered from its prompt cache and inflated output throughput by 3–6 tok/s (notebook, 2026-12-08 11:05). `tune.py` sizes `--num-conversations` from the request count and warmup, so the prompts do not wrap around.
- **One test at a time, with an idle gap.** The `-r2` reruns wait 90 s between tests, because some Grafana windows overlapped another test.
- **Headline metrics come from the helpers, never from raw records by hand.** Part 1: `clean()` in `make_figures.py`, which drops requests whose prompt was read from the cache. Parts 2 and 3 measure follow-up turns, which read most of their prompt from the cache on purpose: `read_turn_metrics()` and `read_agent_metrics()` in `tune.py`.

## Benchmark runs

- Runs execute on gaia, the RTX 5070 laptop in the README hardware table. A run heats the GPU and loads the CPU, so start one only when the owner asks.
- Before a run, write the prediction in `NOTEBOOK.md`. Check that nothing else loads the GPU or CPU: the first search launch was discarded for CPU contention. For a cold run, start with the GPU at 50 °C or less (README "Method").
- After a run, `scripts/sync_runs.sh <run>` copies its records from gaia into `data/<run>/` and compresses them (see Rules). Record the result in the notebook next to the prediction.

## Rules

Nothing here is enforced by CI or a script yet; review enforces it. With the owner's agreement, a correction given twice becomes a lever: fix it at the highest level that holds (structure, then a check whose error names the fix, then a test, then this file).

- **Run folders are not edited by hand.** A superseded run keeps its folder. Its status changes in the README "Runs and their status" table, and a rerun gets a new folder with a suffix such as `-r2`.
- **Data is stored gzip-compressed.** Records are `.jsonl.gz`, tables are `.csv.gz`, and nothing else is committed under `data/`. New files there are written as gzip (`write_jsonl()` in `scripts/store.py`) or converted with `python3 scripts/store.py data/<run>`, which checks each gzip file against its source and deletes the source only when they match. Readers open the `.gz` files directly.
- **Notebook history stays.** Entries use dated headings, `### YYYY-MM-DD HH:MM: title`, in time order. A correction is a new dated entry, and it also fixes every place that states the wrong thing: notebook text, scripts, figure legends and the README.
- **Canonical docs update in place.** The README holds the method, run status and data dictionary. Change them there when they change.
- **Reuse before adding.** Search `llm-moe-bench/scripts/` for an existing helper (for example `clean()` in `make_figures.py` or `read_turn_metrics()` in `tune.py`) before writing one. Extract a value that two or more places define.
- **Repoint when a name moves.** When a script, function, flag or folder is renamed, `grep -rn` the old name in the README, notebook and scripts, and update every current mention. Docs cite a file and symbol, never a line number.
- **Clean up before committing.** Remove session-only debug output, dead code and warning suppressions.
- **No comments in code** unless the owner asks. Carry meaning in names and structure. Shebangs and tool directives such as `# type: ignore` are not comments.

## Commit authorship (required)

Every commit's author is the human developer. Leave the repo's configured `user.name` and `user.email` as they are. Commits carry no `Co-Authored-By:` trailer naming a model, no assistant or bot identity, and no "Generated by AI" or "Co-authored by AI" note.

The subject names the folder it changes, as in recent history: `llm-moe-bench: ...`.
