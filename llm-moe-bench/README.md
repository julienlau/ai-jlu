# llm-moe-bench: llama.cpp and Strata on an 8 GB laptop GPU

Raw data, scripts, figures and lab notebook behind the article series "Tuning a 35B MoE Model on an 8 GB NVIDIA Laptop
GPU" on pepitedata.com. Part 1: both engines at 32k context, single requests. Part 2: a constrained multi-objective
Bayesian search over both engines' settings at 128k context, on multi-turn code-review sessions. One model file, two
inference engines, one laptop, December 2026.

## Hardware and software

| Item | Value |
|---|---|
| Laptop | ASUS ROG Strix G16 (G615LP), Intel Core Ultra 9 275HX (24 cores), 96 GB RAM |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU, 8 GB, PCIe 5.0 x16, CUDA 13.5 |
| Model | `Qwen4-35B-A3B-abliterated-UD-IQ2_XS` (Hugging Face `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`); 32k context in part 1, 128k in part 2 |
| Engines | llama.cpp commit `307ffd874`; Strata 0.2.29 (https://github.com/Niko1221/Strata) |
| Load generator | NVIDIA AIPerf 0.14.0 |
| Search | Optuna 5.1 with its BoTorch sampler (BoTorch 0.18.1; for two objectives with a constraint its default acquisition is qLogEHVI) |
| Profiler | NVIDIA Nsight Systems 2026.6.1 |
| Telemetry | Prometheus (15 s) with `nvidia_gpu_exporter` and node exporter; Grafana; `nvidia-smi` at 0.5 s for the thermal check |

## Method

- `scripts/tune.py` starts one server (llama.cpp, Strata or Basalt) with the flags under test, waits for health, runs one
  AIPerf workload, stops the server and appends one line to `trials.jsonl`.
- Workloads: 4,096 tokens in / 256 out (8 measured requests, 2 warmup) and 28,672 in / 256 out (4 + 1); concurrency 1;
  temperature 0; natural end of sequence. Three server restarts per setting in the supporting experiments; the final
  matrix (`scripts/final-matrix.sh`) runs each of 4 configurations 5 times per workload under two thermal protocols:
  cold (GPU cooled to 50 C or less before every run) and sustained (back to back after one discarded warm-up run).
- Metrics, computed by `clean()` in `scripts/make_figures.py` from the per-request records, prompt-cache hits removed:
  decode = 1 / median inter-token latency; TTFT median; output tok/s = all output tokens / all request time.
- A prediction is written in `NOTEBOOK.md` before each run; results are recorded next to it.
- Nsight Systems traces are split per request into prefill and decode, GPU kernels, copies and idle time by
  `scripts/nsys_phases.py` (`data/<run>/phases.jsonl.gz`).

## Runs and their status

| Run (folder in `data/`) | What | Status |
|---|---|---|
| `smoke*`, `phase1-*`, `search-botorch-4k` | first smoke tests, automatic-fit baseline and a 25-trial BoTorch search on an older Q2_K_XL file | history only: AIPerf reused warmup prompts (prompt-cache hits), no MoE cache |
| `base-{strata,llama}-iq2-{4k,28k}` | both engines, default configuration | superseded by `-r2` |
| `base-{strata,llama}-iq2-{4k,28k}-r2` | same, unique prompt per request, 90 s idle between tests | superseded by the final matrix for the headline |
| `strata-suffix-draft{,-r2}` | Strata's suffix drafter on and off, three prompts, output compared by hash | used |
| `strata-nodraft-iq2-4k{,-r2}`, `strata-nodraft-iq2-28k` | Strata with the drafter off (like-for-like with llama.cpp) | `-r2` and `28k` used |
| `pcie-iq2-4k{,-r2}`, `pcie-iq2-4k-nsys{,-r2}` | llama.cpp prompt processing: `-ub`, pinned memory, op offload, with and without Nsight | `-r2` used |
| `probe-moecache`, `moecache-iq2-{4k,28k}{,-r2}` | llama.cpp `--moe-cache-mib` arms | `-r2` used (identical to the originals) |
| `moecache-iq2-4k-nsys`, `strata-nsys-iq2-4k` | Nsight traces, tuned llama.cpp against Strata | used |
| `thermal-{strata,llama}-4k`, `thermal-check/smi.csv.gz` | decode against GPU starting temperature, 0.5 s `nvidia-smi` log | first thermal check; see the notebook for a protocol bug in the cool-down step |
| `final-cold`, `final-sustained`, `final-heatsoak`, `final-matrix-logs` | final matrix: llama.cpp `--fit on`, llama.cpp tuned, Strata default, Strata drafter off, 4k and 28k, 5 runs each, cold and sustained protocols; the heat-soak run is discarded | **headline data of the article** |

Why the `-r2` reruns: the first runs reused warmup prompts and some Grafana windows overlapped another test. The
reruns use one prompt per request and an idle gap around each test. `NOTEBOOK.md` compares every rerun with its
original.

## Part 2: Pareto search on review sessions at 128k

- Workload: `scripts/build_review_sessions.py` builds 4 code-review conversations from public llama.cpp commits: turn 1
  is the source of the directories the commit touches plus its diff and a review request (51k to 55k tokens), turns 2
  to 4 are short follow-ups. Session 1 is the warmup. AIPerf custom dataset `multi_turn`, the model's real answers are
  sent back as history, so follow-ups reuse the prompt cache.
- Objectives: follow-up output tok/s (up) and first-turn TTFT (down); constraint: every follow-up TTFT at most 5 s.
  Per-turn metrics come from `read_turn_metrics()` in `tune.py`.
- `scripts/repeat-check.sh` (run-to-run noise), `scripts/p2-search.sh` (Bayesian 25 and random 15 trials per engine,
  same start setting), `scripts/p2_analysis.py` (fronts, hypervolume, candidates, generates `scripts/p2-confirm.sh`),
  `scripts/p2_confirm_table.py` (repeats of the candidates), `scripts/p2-think-budget.sh` (thinking on, same per-turn
  thinking budget on both engines).

| Run (folder in `data/`) | What | Status |
|---|---|---|
| `mt-trial`, `mt128-trial` | first synthetic multi-turn tries at 256k and 128k | design history |
| `p2-repeat` | each start setting 3 times on the review sessions | noise reference |
| `p2-{strata,llama}-{botorch,random}` | the search: 24 Bayesian and 14 random trials per engine | used |
| `p2-candidates.jsonl.gz`, `p2-confirm` | front points, start and best MTP-on settings, 3 repeats each, then thinking on | **headline data of part 2** |

## Part 3: Basalt against Strata at 256k

- Basalt v0.7.2 with Qwen's official NVFP4 pack against Strata 0.2.29 with an abliterated IQ4_XS GGUF; decision rule
  in `NOTEBOOK.md` (2026-12-09 14:56 entry): speed only, quality not measured. `tune.py --backend basalt` runs Basalt;
  `scripts/p3-smoke.sh` is the smoke run's job file. `scripts/p3-strata-setup.sh` installs arm S on Strata
  (`tune.py --backend strata --model iq4`) and runs its load check; `scripts/p3-strata-probe.sh` runs arm S's probes
  (MTP's first-turn cost, suffix drafter off, the top of `--expert-cache`) and `scripts/p3-strata-kvload.sh` its load
  check of `--kv-resident`; `scripts/p3-calibration.sh` and `scripts/p3-agent-check.sh` the calibration and the
  workload checks; `scripts/p3-search.sh` the search; `scripts/p3-final.sh` the final run (abliterated NVFP4 pack
  with two slots and one, official pack, at trial t036's setting; `tune.py --model <file>.basalt`, `run --max-running`).
- Workload: `scripts/build_review_sessions.py --mode agent --rev 279ba5e94 --think-budget --cap-scale 2 --out
  p3-sessions.jsonl --agent-out p3-agent.jsonl` builds a warmup session and part 2's three review sessions (multi_turn,
  `--dataset`, `--warmup 4 --requests 16`) and a coding-agent session of 28 turns that grows to about 206,000 tokens
  (mooncake_trace, `--agent-dataset`). The agent session's history is fixed: every turn carries the earlier turns with
  written answers (an excerpt of a real llama.cpp patch and the next tool call), so both engines read the same
  conversation and only the last answer is their own (NOTEBOOK.md, 2026-12-09 14:34, 16:50, 18:20 and 18:51
  entries). `tune.py` runs the agent file as a second AIPerf pass on the same server start. `read_turn_metrics()`
  reads the review sessions as in part 2, plus each session's own figures; `read_agent_metrics()` the agent session's
  decode, pooled, on the turns whose prompt is 150k to 200k tokens (`AGENT_WINDOW`), with its output and reasoning tokens.
  The warmup session, which AIPerf replays in its profiling phase, is left out. `tune.py --min-ceiling` skips the
  workload of a Basalt start whose KV ceiling is below the agent session's final context.
- Search (decision 6, NOTEBOOK.md 2026-12-09 16:59): `tune.py search --part3`, the same two objectives as part 2
  with qNEHVI, under two constraints: review follow-up TTFT at most 5 s, and agent decode at most 10% below the
  start trial's (`--agent-drop-max`). No confirmation runs (NOTEBOOK.md 2026-12-10 12:56): the result is the median
  of the setting each search repeated. `scripts/p3_analysis.py` draws `figures/p3-pareto.png` and prints the
  figures, then each arm of the final run. A failed trial carries only the constraint; a Strata start that dropped
  the MTP draft layer counts as failed. Spaces and start settings: `suggest_part3()` and `PART3_SEEDS` (Strata 6 variables,
  Basalt 9; Basalt's settings that change the answers stay out, NOTEBOOK.md 2026-12-09 17:13).

| Run (folder in `data/`) | What | Status |
|---|---|---|
| `p3-smoke-basalt` | smoke run of the Basalt backend: part 2's review sessions at 262,144, thinking off, greedy, the running config and MTP 4 | superseded by `-r2` (load time lost, engine log held earlier starts) |
| `p3-smoke-basalt-r2` | the same after the two fixes | backend check only, not a tuned result |
| `p3-load-strata-iq4` | load check of arm S (Strata, SC117 UD-IQ4_XS): the same workload, the run config setup wrote and MTP 3 | setup and load check only, not a tuned result; no idle gap between the two trials |
| `p3-probe-strata-iq4` | arm S probes: MTP's first-turn cost (1,428 experts with MTP off), MTP 3 with the suffix drafter off, the top of `--expert-cache` with MTP off and on (4-request probes) | probes only, not a tuned result; follow-up figures of the 4-request probes are single-session and noisy |
| `p3-kvload-strata-iq4` | arm S load check: `--kv-resident` 32,768 to 262,144, MTP off and 3, `--load-only` (no workload) | range check only: expert slots and prompt chunk per value; Strata drops MTP at 196,608 cells and above |
| `p3-calibration` | calibration (Strata at part 2's best flags, IQ2_XS and IQ4_XS, 3 each) and one part 3 trial per engine at its start setting | calibration used; the two part 3 trials stopped at agent turn 24 (`--requests 40`) and their recorded metrics counted the warmup session: recomputed in NOTEBOOK.md 2026-12-09 18:20 |
| `p3-agent-check` | one part 3 trial per engine at its start setting, with the fixed agent history (`p3-sessions.jsonl`, `p3-agent.jsonl`) | check of the workload; the agent session is the same work on both engines (NOTEBOOK.md 2026-12-09 19:38) |
| `p3-search-basalt` | part 3 search, Basalt, stopped at trial 22 of 40 | superseded by `p3-search-basalt-r2`: 13 trials skipped by a ceiling-reading fault, agent decode read as a median (NOTEBOOK.md 2026-12-09 21:54) |
| `p3-search-basalt-r2` | part 3 search, Basalt: 40 trials, start setting then 12 Sobol points then 27 guided | **headline data of part 3**; front in NOTEBOOK.md 2026-12-10 04:22, median of the repeated setting 2026-12-10 12:56 |
| `p3-search-strata` | part 3 search, Strata: 40 trials, two start settings then 12 Sobol points then 26 guided | **headline data of part 3**; front in NOTEBOOK.md 2026-12-10 12:29, median of the repeated setting 2026-12-10 12:56 |
| `p3-final-basalt-abl` | Basalt at t036's setting, three arms three times each: abliterated pack with `--max-running 2`, abliterated, official | **final setting of part 3**; prediction NOTEBOOK.md 2026-12-10 13:17, result 16:18; the two-slot arm repeats its output lengths in its three trials (16:30) |

## Reproduce

1. Build llama.cpp at commit `307ffd874` with CUDA; install Strata 0.2.29 and run
   `strata install --gguf-dir <dir>` on the same GGUF (command in `NOTEBOOK.md`, 09:50 entry).
2. `python -m venv .venv && .venv/bin/pip install "aiperf[botorch]==0.14.0"`.
3. Run a setting, e.g. tuned llama.cpp:
   `tune.py --backend llama --model iq2 --ctx 32768 --isl 4096 --osl 256 --requests 8 --warmup 2 --out runs/x run
   --kv-type q8_0 --threads 8 --threads-batch 8 --ubatch-log2 11 --load-mode none --n-cpu-moe 40 --moe-cache-mib 3800`.
   The shell scripts in `scripts/` are the exact job files that produced each run. Paths to the binaries and model
   files at the top of `tune.py` need adjusting.
4. Figures: `python3 scripts/make_figures.py` from this folder (the `telemetry-*` charts need a Prometheus with the
   same exporters). Final matrix table with the GPU and CPU state of each run: `python3 scripts/final_analysis.py --runs`.
   Part 3: `python3 scripts/p3_analysis.py`.

## Data dictionary

Every file under `data/` is gzip-compressed: JSON Lines as `.jsonl.gz`, tables as `.csv.gz`. A text log (`grep -H` output) is a CSV with `source,text` columns, `source` being the file the line came from. `scripts/store.py` writes these files and `read_jsonl()` in it reads them.

| File | Content |
|---|---|
| `data/<run>/trials.jsonl.gz` | one line per server start: tag, engine, flags, server command, host state before, `t_start`/`t_end` (Unix s), AIPerf summary metrics, VRAM; from part 3 on, `engine_used` (what the start log says the engine ran with: expert cache slots, Strata's prompt chunk, KV cells in VRAM and `mtp_dropped` when it started without the MTP draft layer, Basalt's KV ceiling over all slots, its `slots`, their KV and state in GiB `slot_state_gib_all`, the VRAM the extra slots take `slots_vram_gib`, `kv_cells_backed`, `kv_elastic_gib` and the KV pool size `kv_pool_gib`) and `ceiling_violation` when `--min-ceiling` skipped the workload; `reason` is `load only` for `--load-only` starts |
| `data/<run>/requests-<tag>.jsonl.gz` | AIPerf per-request records (`profile_export.jsonl`): TTFT, inter-token latency, token counts, prompt-cache tokens; from part 3 on, `requests-<tag>-agent.jsonl.gz` holds the agent pass |
| `data/<run>/moecache-stats.csv.gz` | llama.cpp MoE cache counters at server shutdown (hits, misses, hit rate, MiB uploaded) |
| `data/<run>/expert-cache-stats.csv.gz` | Strata's per-request log line: tok/s, expert cache hit rate, share of experts read over PCIe; from part 3 on, also from each trial's `engine.log` (its slice of Strata's own log) the `strata serve:` request lines (prompt read rate, draft acceptance, suffix drafts), the `KV streaming` line and the line saying it started without the MTP draft layer. Basalt: its per-request `done` line (same fields plus draft acceptance), the KV `ceiling=` at start, and from `engine.log` the expert cache size at start and its decode hit rate per request |
| `data/<run>/phases.jsonl.gz` | Nsight Systems split per request and phase: wall, kernels, host-to-GPU bytes and time, GPU busy |
| `data/<run>/results.jsonl.gz` | drafter check: prompt, drafter on/off, drafted and accepted tokens, decode, text hash |
| `data/final-matrix-logs/gpu.csv.gz`, `cpu.csv.gz` | final matrix: `nvidia-smi` every 0.5 s (temperature, power, SM and memory clock, utilization, clock event reasons) and CPU package temperature and mean core clock every 1 s |
| `data/thermal-check/smi.csv.gz` | `nvidia-smi` every 0.5 s: temperature, power, SM and memory clock, utilization, clock event reasons |
| `figures/` | charts (`make_figures.py`) and Grafana dashboard captures (`grafana_shots.py`, one window per test) |

