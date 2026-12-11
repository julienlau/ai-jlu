# Bench notebook: llama.cpp and Strata on gaia (Qwen4-35B-A3B, RTX 5070 Laptop 8 GB)

One entry per step, newest last. Each entry: what was done, the command or file, the outcome, and the figures that go
with it, so the article can be written from this file. Raw results: `data/<run>/trials.jsonl.gz` (copied from `gaia:~/src/llm-tuning/runs/`).
Scripts: `scripts/` (copies of what ran on gaia). Figures: `figures/`.

Purpose (decided 2026-12-08): a blog article, not daily-use tuning. Both tools at 32k
context with the same model file; tuning for real use at 256k is a later, separate study. Target: 50 tok/s decode.

## Hardware and software

| Item | Value |
|---|---|
| Host | gaia: ASUS ROG Strix G16 (G615LP) laptop; Intel Core Ultra 9 275HX (8 P-cores + 16 E-cores, 24 threads), 96 GB RAM installed (91 GiB visible to Linux), NVMe |
| GPU | NVIDIA GeForce RTX 5070 Laptop, 8 GB (7,619 MiB free at start), sm_120, driver with CUDA 13.5 |
| llama.cpp | commit 307ffd874 (build 13084), built 2026-12-07 with CUDA 13.5, `-DCMAKE_CUDA_ARCHITECTURES=120` |
| Strata | 0.2.29 (engine 0.1.73, Control 0.1.77) after `strata update` on 2026-12-08; Qwen4 engine `strata-q4-lite` 0.1.77 |
| Model files | `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, UD-IQ2_XS, revision `adc42b50ad` (2026-12-07 17:53 UTC). **Includes the official Qwen4 MTP update of 2026-12-07**: Qwen pushed new MTP weights (`Qwen/Qwen4-35B-A3B` commit `e45bb9529f`, 2026-12-07 12:22 UTC), Unsloth announced it the same day ([r/unsloth, 2026-12-07 14:17 UTC](https://www.reddit.com/r/unsloth/comments/1yf4ajl/qwen4_mtp_official_update_1520_faster/): MTP lives in shard 1; draft acceptance and speed up 15 to 20% with MTP drafting), and SC117 re-synced UD-IQ2_XS at 17:32 UTC (commit `baf349ada5`: part 1 changed `6a87c51d…` to `e26fdebd…`, part 2 unchanged). Downloads (Europe/Paris): part 2 on 2026-12-07 23:39, part 1 on 2026-12-08 09:43; part 1 SHA-256 checked at 09:57 = `e26fdebdf2c17325…`, the post-update file. Strata pack `SC117/Qwen4-35B-A3B-abliterated-Strata` downloaded 2026-12-08 09:25 to 09:56; its MTP sidecar `Qwen4-35B-A3B-MTP.strata` came at 09:25, two minutes before SC117 added the updated sidecar `…-MTP-ptq-e45bb9529f2e.strata` (08:27 UTC), so the local one is the legacy MTP. Qwen's next commit (`c93e56b887`, 2026-12-08 06:25 UTC), also titled "Update MTP weights (1207)", changed only `README.md` (corrected 2026-12-09 16:45). **MTP is not used anywhere in this study** (llama-server skips the `blk.40.nextn.*` tensors; Strata installed with `--mtp off`), so neither the update nor the legacy Strata sidecar affects these numbers. MTP drafting is a part 2 candidate. |
| Load generator | NVIDIA AIPerf 0.14.0 (with the `botorch` extra: BoTorch 0.18.1, GPyTorch 1.15.2, Optuna 5.1, PyTorch 2.15 CPU) |
| Profilers | Nsight Systems 2026.6.1, Nsight Compute 2026.4.1 |
| Monitoring | Prometheus (localhost:9090, 15 s scrape) with `nvidia_gpu_exporter` (gaia:9835) and node exporter (gaia:9100); Grafana dashboard "NVIDIA GPU Metrics" |

## Steps

### 2026-12-07 evening: tools

- Upgraded llama.cpp from 4413a19 to 307ffd874 (old build kept in `build-4413a19`). `llama-server.service` untouched.
- Installed AIPerf in `~/src/llm-tuning/.venv`. Nsight Systems and Compute were already installed.
- `kernel.perf_event_paranoid` lowered from 4 (Ubuntu 26.04 default) to 2 until reboot, so Nsight Systems can sample
  CPU call stacks of the profiled process. Nsight Compute still needs sudo (`RmProfilingAdminOnly=1`).
- Wrote `scripts/tune.py`: starts llama-server with given flags, waits for health, runs one AIPerf workload, stops it;
  `run`, `baseline`, `search --sampler botorch|random`. AIPerf takes token counts from the server
  (`--use-server-token-count`), `ignore_eos` forces the output length, thinking off.

### 2026-12-07 23:40: first smoke test (UD-IQ4_XS, 256k context)

All paths work (manual flags, automatic fit, Nsight capture). 26.4 tok/s with every expert on the CPU. Run `smoke`.

### 2026-12-08 07:23: switch to UD-Q2_K_XL, VRAM budget at 256k

Part 2 of every SC117 GGUF tier is the same 11.5 GB file (one table, `per_layer_token_embd`), hard-linked instead of
downloaded again. At 256k the GPU holds 2.0 GB of dense weights, 2.7 GB of KV (q8_0), 0.7 GB of indexer cache and
1.1 GB of compute buffer: only 2–6 expert layers fit. The automatic fit was half as fast because it keeps an f16 KV
cache, moves 20 dense layers to the CPU and uses 4 threads. Runs `smoke-q2`.

### 2026-12-08 07:39: context 16k, then 32k

At 16k the expert offload pays (22.7 → 31.2 tok/s from 0 to 15 expert layers on the GPU); one step further loads and
then crashes with CUDA out-of-memory on the first request. 32k chosen as the study context. Runs `smoke-q2-16k`,
`smoke-q2-32k`.

### 2026-12-08 08:12: baseline (automatic fit), predictions written first

4k in / 256 out: 22.1–23.9 output tok/s, TTFT 4.8 s, decode
34–37 tok/s. 28k in: 7.6–8.0 tok/s, TTFT 33 s (prediction was too pessimistic). Runs `phase1-4k`, `phase1-28k`.

Figures: `figures/telemetry-phase1-4k.png`, `telemetry-phase1-28k.png`, `grafana-gpu-phase1-*.png`, `grafana-node-phase1-*.png`.

### 2026-12-08 08:28: BoTorch search, 25 trials (Q2_K_XL, 32k, 4k workload)

Best 27.4 tok/s (+20%), all of it from prompt processing (`-ub 2048` halves TTFT). Decode did not move. Same settings
measured twice gave 27.4 and 21.7: one run per trial is too noisy. 18–24 generation threads collapse decode. Run
`search-botorch-4k`.

Figures: `figures/search-progress.png`, `search-prompt-vs-decode.png`, `search-noise.png`, `telemetry-search-botorch-4k.png`, `grafana-*-search-botorch-4k.png`.

### 2026-12-08 09:25: Strata update, model choice for the comparison

- `strata update --yes`: 0.2.24 → 0.2.29, test-started, rollback kept.
- Strata's fit rule for gaia: Compact build, PLE Q8. Downloaded SC117's abliterated Compact `.strata`, PLE Q8_0, MTP,
  Loop and tokenizer to `~/src/strata-data/models/qwen4-35b-a3b-abliterated/` (SHA-256 check at the end of the
  download script).
- Decided: the **same UD-IQ2_XS GGUF in both tools** (more room on the 8 GB card; closest to Compact). Part 1 checked
  against its SHA-256. Strata takes it as a custom build "run as UD-IQ3_XXS" (`--gguf-file shard1=… shard2=…`) and
  re-lays it into its own prepared files.

### 2026-12-08 09:50: Strata set up on the same UD-IQ2_XS file

- Downloads finished 09:56 and every file matches SC117's `SHA256SUMS.txt` (Compact `.strata`, PLE Q8_0, MTP, Loop,
  tokenizer). The IQ2_XS GGUF part 1 matches its Hugging Face SHA-256.
- First Strata setup on IQ4_XS stopped on the file name (Strata expects Unsloth's official names); abandoned when we
  switched to IQ2_XS.
- Command (log `gaia:~/src/llm-tuning/runs/strata-setup-iq2.log`):
  `strata install --family qwen4-35b-a3b --model UD-IQ3_XXS --gguf-dir ~/src/strata-data/models/sc117-ud-iq2_xs
  --gguf-file shard1=… --gguf-file shard2=… --custom-label sc117-abliterated-UD-IQ2_XS --context 32768 --kv int8
  --mtp off --loop off --vision no --effort off --yes --no-start`
- It downloaded the Qwen4 engine `strata-q4-lite` 0.1.77 (718 MB) and wrote 12 GB of prepared files (a 40-layer trunk
  view and an expert profile) under `prepared/UD-IQ3_XXS/`. It warned that sm_120 has "not run with this model yet".
- Run config `~/src/strata/strata-qwen4-35b-a3b-custom-sc117-abliterated-ud-iq2-xs.json`, start script
  `run-qwen4-35b-a3b-custom-sc117-abliterated-ud-iq2-xs.sh`, port 8080. Engine arguments Strata chose:
  `--expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --spec 2 --max-context 32768`, PLE read from
  the same GGUF part 2 as llama.cpp. Thinking, drafting, Loop off.
- Strata's own tuning knobs to look at: `--expert-cache`, `--prefill`, `--vram-reserve-mib`, `--kv`, `--spec`, and
  its built-in `strata tune` (bounded configuration search): a natural comparison with the BoTorch loop.

### 2026-12-08 10:25: llama.cpp memory edge with UD-IQ2_XS at 32k

Same probe as for Q2_K_XL: q8_0 KV, 8 threads, `-ub 2048`, 512 in / 64 out, 3 requests, `ignore_eos`. Run
`smoke-iq2-32k`.

| Setting | VRAM after load | Output tok/s | TTFT p50 | Decode (1/ITL p50) |
|---|---|---|---|---|
| automatic fit (`--fit on`) | 6,727 MiB | 32.1 | 611 ms | 42 tok/s |
| all experts on CPU (`--n-cpu-moe 40`) | 3,219 MiB | 28.3 | 821 ms | 39 tok/s |
| `--n-cpu-moe 30` | 5,839 MiB | 29.0 | 705 ms | 37 tok/s |
| `--n-cpu-moe 27` | 6,625 MiB | 29.9 | 657 ms | 36 tok/s |
| `--n-cpu-moe 25` | 7,149 MiB | 32.9 | 607 ms | 45 tok/s |
| `--n-cpu-moe 23` | 7,641 MiB | loads, then CUDA out of memory on the first request | | |

IQ2_XS leaves room for 15 expert layers on the GPU at 32k (Q2_K_XL: same 15 at 16k). With 3 requests of 64 tokens
the decode column is noisy and not monotonic; it only says that whole-layer offload moves decode by a few tok/s.

### 2026-12-08 10:30: Strata backend in the bench script, parity smoke

- `tune.py --backend strata` writes a copy of Strata's run config into the trial folder (engine flags under test
  replaced in its `args`) and starts `strata serve --profile <copy> --host 127.0.0.1 --port 8790 --offline`.
  Baseline = the run config as `strata install` wrote it, the counterpart of llama.cpp's `--fit on`.
- Strata's chat API has no `ignore_eos`, so comparisons now use the same rule on both tools: `temperature: 0`, the
  model stops at end of sequence or at `--osl`, and the actual output length is reported (`--eos natural`, the
  default). `--eos ignore` keeps the old forced length for llama.cpp-only runs.
- Strata answers `/health` with 200 only once the model is loaded (`"loaded": true`), so the harness wait works
  unchanged. Load: 12–25 s (experts read into RAM at 6 GB/s, then 3,806 of the 10,240 experts, 3.52 GiB, copied into
  the GPU expert cache).
- Parity smoke, 512 in / 64 out, 3 requests, natural stop (run `smoke-parity-iq2-32k`):

| Tool, own configuration | VRAM after load | Input tokens | Output tokens | Output tok/s | TTFT p50 | Decode (1/ITL p50) |
|---|---|---|---|---|---|---|
| Strata (run config from `strata install`) | 7,129 MiB | 537 | 64 | 73.3 | 338 ms | 103 tok/s |
| llama.cpp (`--fit on`) | 6,727 MiB | 537 | 64 | 32.2 | 610 ms | 42 tok/s |

Same token counts on both sides, so the workload is identical. Strata's decode is 2.5× llama.cpp's on the same file.
The difference in method: llama.cpp places whole layers (all 256 experts of a layer on the GPU or none), Strata
caches the most-used individual experts on the GPU (86% of routed experts hit the cache on the first request, 1.4%
crossed PCIe). Strata's timings also show `draft_n: 16, draft_n_accepted: 0` with drafting off in the run config:
to check, it gave nothing here.

### 2026-12-08 10:33: predictions for the two-tool baselines (written before running)

Workloads as in phase 1: 4k in / 256 out (8 requests, 2 warmup) and 28k in / 256 out (4 requests, 1 warmup),
3 server restarts each, concurrency 1, natural stop.

| | Decode | TTFT p50 | Output tok/s |
|---|---|---|---|
| Strata, 4k | 90–100 tok/s | 2.5–3 s | 40–50 |
| llama.cpp fit, 4k | 38–44 tok/s | 3.5–4.5 s | 23–27 |
| Strata, 28k | 75–90 tok/s | 15–25 s | 9–13 |
| llama.cpp fit, 28k | 33–40 tok/s | 25–33 s | 6.5–8.5 |

Reasoning: decode from the smoke, a little slower with a longer KV. TTFT scales with the prompt (Strata prefilled
537 tokens in 0.34 s; llama.cpp's Q2 baseline took 4.8 s for 4k). Risk: at 4k, 50 tok/s *output* throughput needs
TTFT under about 2.4 s, so the target is met on decode for Strata but probably not on end-to-end throughput.

### 2026-12-08 10:50: Strata's `draft_n` with drafting off

The smoke reply carried `"draft_n": 16, "draft_n_accepted": 0` although the run config says `"drafting": "off"`.
From Strata Control's source (`strata_control/drafting.py`, `strata_cli/launch/adopt.py`, `qwen4_family.py`):

- `"drafting": "off"` only removes the *model* drafters (MTP draft layer, DFlash2). The engine also has a **suffix
  drafter** (`suffix_drafter.cpp` in `strata-q4-lite`): it proposes tokens by matching the recent output against text
  already in the context, like llama.cpp's n-gram lookup. It stays on unless the engine gets `--suffix-draft 0`.
- `--spec 2` is mandatory for a native pack ("the engine refuses a native pack without a spec window, T >= 2"): a
  2-token verify window. With `--suffix-draft 0` that is plain decode, one token per step.
- Control writes `--suffix-draft 0` only for some Intel Arc installs, where its own notes say speculation with an
  IQ2_XS pack was not bit-equal to plain decode ("near-tie flips from token 56 to 185 with spec 2"). Our CUDA install
  did not get it, so **Strata's baseline runs with the suffix drafter on**; llama.cpp's baseline has no drafting.
- On AIPerf's synthetic prompts (random token text) the drafter should rarely match, so its effect on this benchmark
  should be small; on real use (code edits, quoting) it could matter. To measure, not assume.

Queued after the baselines (`gaia:~/src/llm-tuning/strata_draft_check.py`, run `strata-suffix-draft`): the same
three prompts (counting, a code rewrite, prose) on Strata with the drafter on and off, temperature 0, recording
`draft_n`, accepted drafts, decode speed and a hash of the text (is the output identical?); then the 4k workload with
`--suffix-draft 0`, 3 restarts (run `strata-nodraft-iq2-4k`), to put a parity number next to the baseline.
`tune.py` takes `--suffix-draft` for Strata.

### 2026-12-08 11:00: prompt processing over PCIe in llama.cpp: mechanism, test, predictions

The telemetry hypothesis (9 GB/s host→GPU during prefill, CPU nearly idle) matches what the code does:

- `ggml_backend_cuda_device_offload_op` (`ggml/src/ggml-cuda/ggml-cuda.cu`) returns true for any op whose batch is
  at least `GGML_OP_OFFLOAD_MIN_BATCH` tokens (default 32). The scheduler then runs that op on the GPU even when its
  weights sit in host memory, copying the weights over first. Decode (1 token) stays on the CPU. `--no-op-offload`
  turns this off.
- What crosses the bus: the whole expert tensors of every CPU-held layer, all 256 experts, once per physical batch
  (`-ub`). In the UD-IQ2_XS file, expert weights are 10.18 GB for the 40 layers; with `--n-cpu-moe 25`, 6.06 GB sit in
  host memory.
- A 4,096-token prompt is about 4,122 tokens after the chat template. With `-ub 512`: 8 full batches plus a
  26-token remainder (under 32, so it runs on the CPU), so 8 × 6.06 = 48.5 GB copied. With `-ub 2048`: 2 full
  batches, 12.1 GB. At the observed ~9 GB/s that is about 5.4 s against 1.3 s of copying: the halved TTFT.
- The link is PCIe 5.0 x16 (`nvidia-smi`: gen 5 max and current, width 16), good for ~50 GB/s in practice, so 9 GB/s
  is far below the bus. Likely reason: with `mmap` the expert weights are ordinary pageable memory, and CUDA copies
  pageable memory through a staging buffer. llama-server itself warns "tensor overrides to CPU are used with mmap
  enabled - consider using --load-mode none for better performance": without mmap the host weights can go to pinned
  (page-locked) memory, which the GPU reads by DMA directly.

Test (`gaia:~/src/llm-tuning/after-baselines.sh`, runs `pcie-iq2-4k` and `pcie-iq2-4k-nsys`): UD-IQ2_XS, 32k,
`--n-cpu-moe 25`, q8_0 KV, 8 threads, 4k in / 64 out, 3 requests; first without the profiler, then the three main
arms under Nsight Systems (CUDA API and memcpy trace, OS runtime, CPU sampling) to count the bytes and time of every
host→device copy during prefill and decode.

| Arm | Prediction: TTFT | Prediction: host→GPU during one prefill |
|---|---|---|
| `-ub 512`, mmap | 5–7 s | ~48 GB at ~9 GB/s |
| `-ub 2048`, mmap | 1.5–2.5 s | ~12 GB at ~9 GB/s |
| `-ub 512`, `--no-op-offload` | 15–30 s (experts computed by 8 CPU threads) | ~0 |
| `-ub 512`, pinned (`--load-mode none`) | 2.5–4 s | ~48 GB at 20–25 GB/s |
| `-ub 2048`, pinned | 1–1.5 s | ~12 GB at 20–25 GB/s |

Decode should be the same in every arm (batch of 1, never offloaded). If the pinned arms are not faster, the
bandwidth limit is elsewhere (the copy engine, or llama.cpp copying tensor by tensor with sync points), and the trace
will show which.

### 2026-12-08 11:00: two-tool baselines (results)

Runs `base-{strata,llama}-iq2-{4k,28k}`, 10:32–10:52. Numbers below are **cache misses only** (see the next entry):
median over 3 server restarts, 6 requests per restart at 4k and 3 at 28k.

| | Decode, predicted | Decode | TTFT, predicted | TTFT | Output tok/s, predicted | Output tok/s |
|---|---|---|---|---|---|---|
| Strata, 4k | 90–100 | 94–103 | 2.5–3 s | 1.35–1.38 s | 40–50 | 62–63 |
| llama.cpp fit, 4k | 38–44 | 33–39 | 3.5–4.5 s | 3.79–3.88 s | 23–27 | 20.5–22.5 |
| Strata, 28k | 75–90 | 88–90 | 15–25 s | 8.4–8.5 s | 9–13 | 18.5–21 |
| llama.cpp fit, 28k | 33–40 | 42 | 25–33 s | 26.8–26.9 s | 6.5–8.5 | 7.0 |

- Strata meets the 50 tok/s target at 4k on both decode and end-to-end throughput; llama.cpp's automatic fit meets
  neither. Decode: Strata 2.5× (4k) and 2.1× (28k). Prompt processing: Strata 3,000 (4k) and 3,400 (28k) tokens/s,
  llama.cpp 1,070–1,080, a factor of 2.8–3.2.
- My predictions for Strata's prompt processing were far too pessimistic (I scaled from a 537-token prompt, which is
  dominated by fixed costs). llama.cpp's were right.
- Output lengths differ (natural stop, temperature 0): llama.cpp 210–223 tokens, Strata 198–256. Same prompts, so
  the two tools do not produce the same text; decode tok/s is the comparable metric, end-to-end throughput is
  slightly favoured by longer outputs.
- Power and heat (Prometheus): no throttling worth mentioning (0–0.2 s of power-cap or thermal slowdown per run).
  Strata pulls up to 114–116 W (the limit is 115 W) and reaches 84–87 °C; llama.cpp stays under 78 W and 83 °C.

Figures: `figures/tools-baseline.png`, `telemetry-base-*.png`, `grafana-{gpu,node}-base-*.png`.

### 2026-12-08 11:05: correction, AIPerf reused the warmup prompts (prompt-cache hits)

In every run so far, the last *warmup-count* measured requests (2 of 8 at 4k, 1 of 4 at 28k) came back in
0.1–0.4 s. AIPerf generated only as many prompts as `--request-count` and wrapped around after the warmup, so those
requests repeated a warmup prompt and the server answered from its prompt cache (`usage_prompt_cache_read_tokens`
equals the prompt length in the per-request records). Both tools have a prompt cache, so both were affected.

- Effect: medians (TTFT, ITL) barely move; AIPerf's `output_token_throughput_avg` is inflated by 3–6 tok/s (llama.cpp
  4k: 24.5 reported vs 21.6 clean; Strata 4k: 66.1 vs 62.6). This also applies to phase 1 and to the BoTorch search
  (8 requests, 2 warmup: 2 hits per trial), whose ranking it can bias towards slow-prefill settings.
- Fix: `tune.py` now passes `--num-conversations <requests + warmup>` (checked: 6 requests, 6 distinct prompts, no
  hits). Earlier runs are re-scored from the per-request records copied to `data/<run>/requests-<tag>.jsonl.gz`;
  `make_figures.py` has `clean(run, tag)`, which drops requests whose prompt was read from the cache.

### 2026-12-08 11:05: Strata's suffix drafter (results)

`strata_draft_check.py`, temperature 0, 400 tokens max, two runs per prompt (`data/strata-suffix-draft/`):

| Prompt | Drafter on: decode | drafted / accepted | Drafter off: decode | Same text on and off? |
|---|---|---|---|---|
| count to 120 | 102–107 tok/s | 16 / 0, then 0 / 0 | 99–101 tok/s | yes |
| rewrite code with type hints | **144–145 tok/s** | 201 / 152, 235 / 158 | 84–88 tok/s | yes |
| 200 words of prose | 79–89 tok/s | 9 / 2, 2 / 1 | 83–90 tok/s | no, but it also differs between two runs with the drafter off |

- The drafter is a free +65% when the answer copies the prompt (code edits) and neutral elsewhere. On these prompts
  it did not change the text; the prose answer varies from run to run even with the drafter off, so Strata at
  temperature 0 is not bit-reproducible run to run (not checked yet for llama.cpp).
- On the AIPerf workload, drafter off (`strata-nodraft-iq2-4k`): decode 85–87 tok/s, TTFT 1.41–1.43 s, output
  58–58.5 tok/s, against 94–103 / 1.35–1.38 / 62–63 with the drafter on. **For the like-for-like comparison with
  llama.cpp (no drafting) use the drafter-off numbers**: Strata is still 2.3× llama.cpp's decode at 4k.

### 2026-12-08 11:10: PCIe hypothesis, tested with Nsight Systems (results)

Runs `pcie-iq2-4k` (no profiler) and `pcie-iq2-4k-nsys` (Nsight Systems; per-request breakdown by
`scripts/nsys_phases.py`, output `data/pcie-iq2-4k-nsys/phases.jsonl.gz`). UD-IQ2_XS, `--n-cpu-moe 25`, q8_0 KV,
8 threads, 4,122-token prompts, cache misses only.

| Arm | TTFT predicted | TTFT | Host→GPU per prefill | Copy-engine time | GPU kernels | GPU idle | Host time in `cudaMemcpyAsync` |
|---|---|---|---|---|---|---|---|
| `-ub 512`, mmap | 5–7 s | 3.78 s | 24 GB, pageable | 0.95 s (25 GB/s) | 1.52 s | 1.26 s | 1.89 s |
| `-ub 2048`, mmap | 1.5–2.5 s | 2.23 s | 8 GB, pageable | 0.35 s (23 GB/s) | 1.31 s | 0.56 s | 0.63 s |
| `-ub 512`, pinned (`--load-mode none`) | 2.5–4 s | 2.70 s | 24 GB, pinned | 0.90 s (27 GB/s) | 1.51 s | 0.40 s | 0.07 s |
| `-ub 2048`, pinned | 1–1.5 s | 1.89 s | (not traced) | | | | |
| `-ub 512`, `--no-op-offload` | 15–30 s | 20.9 s | ~0 | | | | |

What holds and what does not:

1. **Holds: prompt processing ships CPU-held expert weights to the GPU.** 24 GB per 4k prompt at `-ub 512`. Turning
   it off (`--no-op-offload`) makes the CPU do the experts and prefill 5.5× slower, so the copies are worth it.
2. **Wrong: "only 9 GB/s" and "bound by PCIe".** While copying, the bus runs at 23–27 GB/s; the 9 GB/s came from
   nvidia-smi's coarse samples. Copies take 0.95 s of a 3.78 s prefill (25%); kernels take 1.5 s.
3. **Wrong: "all 256 experts per batch".** This llama.cpp build has a copy callback that ships only the experts
   the batch routes to (`llama-context.h`: "copies only the experts used by MUL_MAT_ID"): 24 GB instead of the 48 GB
   I predicted. A 512-token batch touches about half of the experts of a layer, a 2,048-token batch about two thirds.
4. **New: the biggest loss is host-side staging.** With mmap the weights are pageable memory; each `cudaMemcpyAsync`
   first copies them on the CPU into a pinned staging buffer, and the GPU sits idle meanwhile (1.26 s). Pinned host
   memory (`--load-mode none`) removes it: −1.1 s of TTFT (−29%) for the same 24 GB. This is what llama-server's
   startup warning ("consider using --load-mode none") is about.
5. **Why `-ub 2048` halved TTFT, corrected:** bigger batches share experts, so 3× fewer bytes (24 → 8 GB), hence less
   copy-engine time *and* less staging. Fewer, larger kernels also save 0.2 s.
6. **Copies and kernels do not overlap** (GPU busy ≈ kernels + copies in every arm). Overlapping them would hide up to
   0.9 s more; that is the next lever after pinning.
7. **Decode, as hypothesised, is not about PCIe**: 0.11 GB of activations per 64 tokens, no weights. Per token
   (23.6 ms with this config) the GPU is busy 10.6 ms and waits 13 ms for the CPU to compute the experts of the 25
   host layers. That is the gap to Strata, which keeps the most-used experts of *every* layer on the GPU instead.

Figure: `figures/pcie-breakdown.png` (stacked bars: kernels, copies, idle per prefill; decode split per token).

Found on the way: **llama.cpp has a GPU cache for CPU-held experts**, `--moe-cache-mib N` (default 0, off), plus
`--moe-cache-cpu-share F` (share of cache misses the CPU computes instead of uploading). It is the same idea as
Strata's expert cache, it is off in the baseline, and the BoTorch search never saw it. The fair "tuned llama.cpp"
arm has to include it.

### 2026-12-08 11:40: llama.cpp MoE cache, mechanism, probe, predictions

How it works (`src/llama-moe-cache.{h,cpp}`): a VRAM cache of individual experts of the layers whose experts sit in
host memory (whole layers only, so it pairs with `--n-cpu-moe`). Eviction is LRU within frequency classes (decayed use
count, "CRF"). Only ubatches of at most 32 tokens (decode) put experts in the cache; a miss is uploaded over PCIe and
then read from VRAM (or, with `--moe-cache-cpu-share F`, a share F of the misses is computed on the CPU instead).
Prompt batches only *read* the cache, so a prompt does not evict the experts that generation uses; for them the
op-offload copies of the previous entry take the experts that are cached from VRAM instead of over PCIe. The server
logs the hit rate at shutdown (needs `-lv 4`). One expert of this file is about 1 MB (256 experts per layer).

Probe, seen **before** these predictions (one run, `runs/probe-moecache`, 4k in / 64 out, 2 requests):
`--n-cpu-moe 40` (all experts on the host, which frees VRAM for the cache), `--moe-cache-mib 3800` (39% of the
9.7 GB of host experts), `-ub 2048`, pinned: decode hit rate **92%**, ITL p50 13.4 ms (~75 tok/s), TTFT 1.94 s, VRAM
7.3 GB of 8 GB after the run. So the cache roughly doubles llama.cpp's decode speed.

Full runs, written before launching (`runs/moecache-iq2-4k`, `runs/moecache-iq2-28k`; same workloads as the
baselines: 4,096 in / 256 out with 8 requests + 2 warmup, and 28,672 in / 256 out with 4 + 1; unique prompts;
every arm `-ub 2048`, pinned, q8_0 KV, 8 threads; 3 repeats, arms interleaved inside each repeat):

| Arm | Decode tok/s | TTFT | Output tok/s | Why |
|---|---|---|---|---|
| 4k, `-ncmoe 25`, no cache ("tuned, no cache") | 40–45 | 1.8–2.0 s | 28–33 | the PCIe-test config with 256 tokens out |
| 4k, `-ncmoe 40`, cache 3,800 MiB | 70–78 | 1.9–2.1 s | 44–50 | the probe; longer outputs keep the hit rate |
| 4k, `-ncmoe 40`, cache 2,000 MiB | 55–68 | 1.9–2.1 s | 38–46 | 20% of the experts cached, hit rate ~75–85%, more uploads per token |
| 4k, `-ncmoe 32`, cache 1,900 MiB | 60–70 | 1.8–2.0 s | 40–47 | 8 whole layers on the GPU + 24% of the other experts cached |
| 4k, `-ncmoe 40`, cache 3,800, CPU share 0.25 | probe ±3 | same | same | at 92% hits there are few misses to move to the CPU |
| 28k, `-ncmoe 25`, no cache | 35–42 | 13–16 s | 10–12 | longer attention; baseline (`-ub 512`, mmap) was 42 / 26.9 s / 7.0 |
| 28k, `-ncmoe 40`, cache 3,800 MiB | 60–70 | 13–16 s | 13–15 | |

Expectation against Strata (drafter off: decode 85–87, TTFT 1.41–1.43 s at 4k): the cache closes most of the decode
gap but not all of it; Strata's TTFT stays ahead.

### 2026-12-08 13:20–13:58: llama.cpp MoE cache (results)

Runs `moecache-iq2-4k` and `moecache-iq2-28k`: 23 runs, all loaded and finished. Ranges are min–max over the 3
restarts, cache misses only (8 requests per restart at 4k, 4 at 28k; with unique prompts nothing was filtered).
Cache hit rates come from the server log at shutdown (`data/<run>/moecache-stats.csv.gz`).

| Arm | Decode, predicted | Decode | TTFT, predicted | TTFT | Output tok/s, predicted | Output tok/s | Decode hit rate | VRAM after |
|---|---|---|---|---|---|---|---|---|
| 4k, `--fit on` (baseline, `-ub 512`, mmap) | | 33–39 | | 3.79–3.88 s | | 20.5–22.5 | no cache | 6.9 GB |
| 4k, ncmoe 25, no cache | 40–45 | 38.5–42.5 | 1.8–2.0 s | 1.84–1.85 s | 28–33 | 29.3–32.3 | no cache | 7.4 GB |
| 4k, ncmoe 32, cache 1.9 GB | 60–70 | **74.1–74.2** | 1.8–2.0 s | 1.86–1.87 s | 40–47 | 45.9 | 90.1% | 7.5 GB |
| 4k, ncmoe 40, cache 2.0 GB | 55–68 | **70.8–70.9** | 1.9–2.1 s | 1.99–2.00 s | 38–46 | 43.4 | 87.1% | 5.5 GB |
| 4k, ncmoe 40, cache 3.8 GB | 70–78 | 76.2–76.3 | 1.9–2.1 s | 1.92 s | 44–50 | 46.2 | 96.2% | 7.3 GB |
| 4k, ncmoe 40, cache 3.8 GB, CPU share 0.25 | probe ±3 (73–79) | **68.2–68.6** | same | 1.93–1.95 s | same | 44.5–44.8 | 95.5% | 7.3 GB |
| 28k, `--fit on` (baseline) | | 42 | | 26.8–26.9 s | | 7.0 | no cache | 6.9 GB |
| 28k, ncmoe 25, no cache | 35–42 | 35.9–38.0 | 13–16 s | 13.02–13.04 s | 10–12 | 10.9–11.2 | no cache | 7.4 GB |
| 28k, ncmoe 40, cache 3.8 GB | 60–70 | **74.3** | 13–16 s | 13.90–13.92 s | 13–15 | 13.7 | 95.5% | 7.3 GB |
| Strata, 4k, drafter off (for reference) | | 85.1–87.2 | | 1.41–1.43 s | | 58.0–58.5 | | 7.1 GB |
| Strata, 28k, default (for reference) | | 88.1–90.2 | | 8.43–8.54 s | | 18.5–20.8 | | 7.2 GB |

What this says:

1. **The MoE cache doubles llama.cpp's decode speed** (38–42 → 76 tok/s at 4k, 36–38 → 74 at 28k). Decode clears
   the 50 tok/s target. End-to-end output throughput does not (46 at 4k): with 222 tokens out, the 1.9 s TTFT is 40%
   of each request.
2. **The cache size matters less than predicted.** 2.0 GB of cache (20% of the host experts) still hits 87%, and
   decode only loses 5 tok/s against 3.8 GB. The experts used in generation are concentrated: few experts carry most
   of the routing.
3. **Whole layers on the GPU + a smaller cache (ncmoe 32, 1.9 GB) is as good as all-cache**: 74 vs 76 tok/s, and the
   fastest TTFT of the cache arms.
4. **Moving cache misses to the CPU hurts** (CPU share 0.25: −8 tok/s). At 96% hits a token has about 13 misses over
   40 layers; uploading one 1 MB expert costs ~40 µs on the bus, while a CPU expert computation makes the GPU wait for
   the CPU. Prediction wrong in direction.
5. **The cache does not help prompt processing at 4k** (TTFT 1.84 s without vs 1.92 s with): prompt batches only read
   it. With ncmoe 40 more expert bytes live on the host, and the cache serves part of them from VRAM (6.8 GB of
   device-to-device copies per prompt in the Nsight trace below) instead of PCIe, which roughly cancels out.
6. **Decode barely slows from 4k to 28k context** (76 → 74): the expert weights, not attention, dominate a token's
   cost at this size.
7. **The runs are deterministic.** With temperature 0 and AIPerf's fixed seed, each arm's three restarts produced the
   same cache counters to the unit, and decode varies by under 0.2 tok/s. The `--fit on` baseline still spreads
   33–39 across restarts after removing cache hits; not investigated.
8. Output length differs between arms (222–247 tokens median, natural EOS): different kernels and batch sizes change
   the floating-point results enough to change where the model stops. Decode speed and TTFT are not affected by this;
   output tok/s slightly is.

**Tuned llama.cpp against Strata, same file, similar expert-cache size** (llama.cpp 3,798 MiB = 3.71 GiB, Strata
3.52 GiB = 3,797 experts): Strata is ahead by 13% in decode at 4k with its drafter off (86 vs 76) and by 20% at 28k with
its drafter on (89 vs 74); its TTFT is 26% lower at 4k (1.42 vs 1.92 s) and 39% lower at 28k (8.5 vs 13.9 s). Tuning
took llama.cpp from the `--fit on` baseline 2× in decode (36 → 76 at 4k, 42 → 74 at 28k) and 2× in TTFT (3.8 → 1.9 s,
26.9 → 13.9 s). So most of the gap in the earlier baselines was llama.cpp's defaults, not the engine.

### 2026-12-08 13:58: Nsight Systems, tuned llama.cpp against Strata

Runs `moecache-iq2-4k-nsys` (llama.cpp ncmoe 25 no cache, and ncmoe 40 + 3.8 GB cache; `-ub 2048`, pinned) and
`strata-nsys-iq2-4k` (Strata default and drafter off), all 4k in / 64 out, 3 requests + 1 warmup. Breakdown by
`scripts/nsys_phases.py` (now also counts device-to-device copies), means over the 3 measured requests. Strata ran
under `nsys` like llama-server; the profile follows the process tree, so its engine was traced.

| | Prefill wall | GPU kernels | Host→GPU | GPU busy | GPU idle | Decode per token | GPU kernels per token | Host→GPU per token |
|---|---|---|---|---|---|---|---|---|
| llama.cpp, ncmoe 25, no cache | 1.87 s | 1.31 s | 8.0 GB, 0.30 s | 1.60 s | 0.27 s | 24.6 ms | 10.6 ms | 2 MB |
| llama.cpp, ncmoe 40, cache 3.8 GB | 1.92 s | 1.33 s | 7.1 GB (+6.8 GB VRAM→VRAM), 0.28 s | 1.61 s | 0.31 s | 13.7 ms | 11.6 ms | 14 MB |
| Strata, drafter off | 1.41 s | 1.27 s | 10.5 GB, 0.39 s | 1.34 s | 0.06 s | 10.9 ms | 10.1 ms | 4 MB |

1. **Prefill: Strata overlaps its weight copies with compute; llama.cpp does not.** Strata moves *more* bytes (10.5 vs
   7–8 GB) but its GPU is busy 1.34 s for 1.27 s of kernels + 0.39 s of copies: 0.32 s of copies run under kernels.
   In llama.cpp busy = kernels + copies, and the GPU also idles 0.3 s between them. Kernel time is close (1.27 vs
   1.31–1.33 s). That accounts for the 0.5 s TTFT gap.
2. **Decode: both are now GPU-bound, Strata's kernels are 1.5 ms/token faster** (10.1 vs 11.6 ms), and llama.cpp
   still has ~2 ms per token of uploads and idle time (14 MB/token of cache misses vs Strata's 4 MB). Without the
   cache, llama.cpp's GPU worked 10.6 ms and waited 14 ms for the CPU.
3. Strata's own log per request (`data/strata-nsys-iq2-4k/expert-cache-stats.csv.gz`): 88–94% of expert lookups served
   from VRAM after the first request (77–78% on the first), plus 0.4–3% "of the routed experts over PCIe". By the
   comment in Strata's `server.py` (#588), the hit rate is the VRAM share and the PCIe share is experts the GPU read
   over the bus; I have not checked where the remaining 5–10% are computed (likely the CPU).
4. With AIPerf's synthetic prompts Strata's drafter makes no difference in this trace (decode 0.64–0.70 s per 64
   tokens both ways), consistent with the drafter results at 11:05: it pays on code edits, not on random text.

Figures: `figures/moe-cache.png`, `figures/tools-tuned.png`, `figures/nsight-llama-vs-strata.png`.

### 2026-12-08 14:16–15:38: clean reruns (unique prompts, one test at a time, 90 s idle between tests)

Why: some Grafana windows overlapped another test (the drafter check sat inside `pcie-iq2-4k-nsys` and
`strata-nodraft-iq2-4k`; the 4k and 28k MoE-cache arms were interleaved), and the two-tool baselines and the
no-profiler PCIe arms still had AIPerf's warmup-prompt reuse (filtered, but with fewer requests). Scripts
`scripts/clean-reruns.sh` and `scripts/clean-reruns-2.sh`; every rerun lands in `<run>-r2`, originals untouched;
48 runs, none failed. New: `strata-nodraft-iq2-28k` (Strata at 28k with the drafter off, the like-for-like 28k row).
Ranges are min to max over restarts, cache misses only (now 8 of 8 requests at 4k, 4 of 4 at 28k).

| Run | Decode, original | Decode, rerun | TTFT, original | TTFT, rerun | Output tok/s, original | Output tok/s, rerun |
|---|---|---|---|---|---|---|
| llama.cpp ncmoe 40 + 3.8 GB cache, 4k | 76.2–76.3 | 76.3–76.5 | 1.92 s | 1.91–1.92 s | 46.2 | 46.2–46.3 |
| llama.cpp ncmoe 32 + 1.9 GB cache, 4k | 74.1–74.2 | 74.2 | 1.86–1.87 s | 1.86–1.87 s | 45.9 | 45.8–45.9 |
| llama.cpp ncmoe 40 + 2.0 GB cache, 4k | 70.8–70.9 | 70.8–70.9 | 1.99–2.00 s | 1.99 s | 43.4 | 43.4–43.5 |
| llama.cpp 3.8 GB cache, CPU share 0.25, 4k | 68.2–68.6 | 68.3–68.6 | 1.93–1.95 s | 1.92–1.93 s | 44.5–44.8 | 44.8–44.9 |
| llama.cpp ncmoe 25, no cache, 4k | 38.5–42.5 | 35.8–42.3 | 1.84–1.85 s | 1.84–1.85 s | 29.3–32.3 | 25.4–31.6 |
| llama.cpp ncmoe 40 + 3.8 GB cache, 28k | 74.3 | 74.3 | 13.90–13.92 s | 13.92–13.93 s | 13.7 | 13.6 |
| llama.cpp ncmoe 25, no cache, 28k | 35.9–38.0 | 36.0–42.5 | 13.02–13.04 s | 13.01–13.10 s | 10.9–11.2 | 11.1–11.5 |
| llama.cpp `--fit on`, 4k | 33.2–39.4 | 33.9–35.3 | 3.79–3.88 s | 3.81–3.88 s | 20.5–22.5 | 21.1–22.3 |
| llama.cpp `--fit on`, 28k | 41.7–42.2 | 36.4–42.1 | 26.83–26.93 s | 26.69–26.75 s | 6.9–7.0 | 7.1–7.3 |
| Strata default, 4k | 94.0–102.9 | 91.9–98.6 | 1.35–1.38 s | 1.40–1.46 s | 62.1–62.9 | 60.4–62.3 |
| Strata drafter off, 4k | 85.1–87.2 | 87.8–97.3 | 1.41–1.43 s | 1.40–1.43 s | 58.0–58.5 | 58.8–63.3 |
| Strata default, 28k | 88.1–90.2 | 91.5–100.6 | 8.43–8.54 s | 8.38–8.44 s | 18.5–20.8 | 18.4–22.0 |
| Strata drafter off, 28k | (new) | 88.6–95.1 | | 8.39–8.48 s | | 19.1–21.0 |

PCIe arms without the profiler (`pcie-iq2-4k-r2`, 1 restart, 3 requests of 64 tokens): TTFT 3.66 s (`-ub 512` mmap,
was 3.78), 2.19 s (`-ub 2048` mmap, was 2.23), 2.70 s (`-ub 512` pinned, same), 1.87 s (`-ub 2048` pinned, was 1.89),
**16.3 s with `--no-op-offload` (was 20.9 s)**. Decode in these short runs moved by up to ±20% (34 to 48 tok/s).

What this says:

1. **GPU-bound llama.cpp is reproducible to the unit**: every MoE-cache arm gives the same cache counters and decode
   within 0.2 tok/s, hours apart.
2. **Work that runs on the CPU is not**: decode without the cache (CPU computes 25 layers of experts) spreads by ±10
   to 20% between restarts, and CPU-only prompt processing (`--no-op-offload`) changed by 22%. On a laptop the CPU and
   GPU share one cooling system; the CPU's turbo depends on what ran before. Not measured directly (no CPU clock log).
3. **Strata varies by about ±5 to 10% with the GPU's starting temperature**: in every set, the first run after idle
   (GPU at 48 to 51 C) is the fastest (102.9, 97.3, 98.6, 100.6 tok/s) and runs starting at 59 to 70 C are slower. The
   original drafter-off runs all started at 70 C (right after other tests), hence 85 to 87. Strata's expert-cache hit
   rates were not higher in the faster runs. Strata draws up to the 115 W limit; tuned llama.cpp stays near 90 W.
   Hypothesis: clocks drop with temperature and power (not flagged as throttling by NVML). Prometheus at 15 s is too
   coarse to show it; tested next with a 0.5 s `nvidia-smi` log (`scripts/thermal-check.sh`).
4. Conclusions unchanged: the MoE cache doubles llama.cpp's decode; Strata stays ahead (decode 88 to 97 drafter off
   at 4k vs 76; 89 to 95 vs 74 at 28k); TTFT gap unchanged (1.4 vs 1.9 s, 8.4 vs 13.9 s).
5. Protocol for the article: compare engines under the same thermal conditions and say which; report ranges over
   restarts, not single runs.

### 2026-12-08 15:38–15:50: thermal check (results), and the Nsight reruns

Prediction (written at 15:30, in the handoff): if Strata's spread is a thermal or power clock reduction, runs that
start cold are faster *and* show a higher SM clock than runs that start hot; llama.cpp tuned does not move.

`scripts/thermal-check.sh`, runs `thermal-strata-4k` (drafter off) and `thermal-llama-4k` (`-ncmoe 40` + 3.8 GB
cache), 4k workload, `nvidia-smi` every 0.5 s (`data/thermal-check/smi.csv.gz`). **Protocol bug:** nvidia-smi on this
driver prints the temperature with decimals (`62.94`), so the integer test in `cool()` failed and only the first
Strata run started cold; every "cold" run after it started at 62 to 68 C without waiting. The six runs per engine are
therefore one cold start plus five warm ones. Busy samples = GPU utilization of 50% or more.

| Run | GPU at start | Decode | TTFT | Mean SM clock (busy) | Mean power (busy) | Mean temp (busy) |
|---|---|---|---|---|---|---|
| Strata cold-0 | 47.0 C | 96.7 | 1.46 s | 2,460 MHz | 90.4 W | 72.2 C |
| Strata cold-1, cold-2, hot-0..2 | 62.5 to 68.0 C | 88.3 to 90.3 | 1.41 to 1.45 s | 2,455 to 2,504 MHz | 91.0 to 93.7 W | 78.4 to 81.8 C |
| llama.cpp, all six | 63.6 to 68.2 C | 76.2 to 76.3 | 1.92 to 1.93 s | 2,592 to 2,626 MHz | 89.6 to 91.3 W | 78.0 to 80.4 C |

1. **The effect holds**: the run from idle is 8% faster (96.7 vs 88.3 to 90.3), the same pattern as every earlier set
   (first runs after idle: 102.9, 97.3, 98.6, 100.6). Warm runs are stable among themselves (88 to 90).
2. **The mechanism I predicted is wrong**: the mean SM clock is the same in the fast and slow Strata runs, and mean
   power is about 91 W, well under the 115 W limit. Strata hits the software power cap reason (`0x4`) in 13 to 25 of
   about 80 busy samples per run, llama.cpp never; the cold run shows no `0x20` samples, the warm ones 2 to 8. Neither
   is large enough to explain 8%.
3. CPU side (Prometheus, 15 s): CPU package temperature averaged 83 C in the cold run against 96 to 99 C in the warm
   ones, but the mean CPU frequency does not order the runs. Strata's log leaves 5 to 10% of expert lookups neither in
   VRAM nor over PCIe (likely computed on the CPU), which would make it sensitive to the CPU's thermal state. Not
   proven: no per-core clock log at sub-second resolution.
4. **For the article**: compare on a warm machine (Strata drafter off 88 to 90 at 4k, 89 to 92 at 28k; llama.cpp tuned
   76.3 and 74.3: Strata ahead by 15 to 24%), and state the first-run effect and that its cause is not identified.
5. A fixed cold-start rerun (`thermal-check-2.sh`) was queued at 15:44 and stopped at 15:51 before any request ran
   (another process was active on gaia at the same time); its partial `runs/thermal-check-2/smi.csv` holds only idle
   samples.

Nsight reruns (`pcie-iq2-4k-nsys-r2`, exported at 15:55, `data/pcie-iq2-4k-nsys-r2/phases.jsonl.gz`, 3 requests per arm
instead of 2) reproduce the original trace: 23.9 GB per prompt at `-ub 512` and 8.0 GB at `-ub 2048`, copy bandwidth
23.2 to 26.7 GB/s, kernels 1.30 to 1.51 s, GPU idle 1.15 s with mmap against 0.33 s pinned (was 1.27 and 0.40).
Decode 24.5 to 26.9 ms per token, GPU busy 10.6 to 10.7 ms. `pcie-breakdown.png` now reads the rerun.

### 2026-12-08 15:54–18:21: final matrix, cold vs sustained (headline data for part 1)

Prediction (15:30, before the run): Strata is slower when it starts hot, tuned llama.cpp does not move.

`scripts/final-matrix.sh`: 4 configs (llama.cpp `--fit on`; llama.cpp tuned = `-ncmoe 40` + `--moe-cache-mib 3800`,
`-ub 2048`, `--load-mode none`, q8_0 KV, 8 threads; Strata default; Strata `--suffix-draft 0`) x 2 workloads (4k and
28k, same AIPerf scenario as the baselines) x 5 rounds, order rotated per round. `cold`: GPU cooled to 50 C or less
before every run (fixed integer test), into `runs/final-cold` (15:54 to 17:20). `sustained`: one discarded Strata
heat-soak run (`runs/final-heatsoak`), then the same 40 runs back to back into `runs/final-sustained` (17:21 to
18:20). 80/80 ok. Logs `runs/final-matrix-logs/{gpu,cpu}.csv` (0.5 s and 1 s). Busy = GPU utilization 50% or more.

Median over 5 runs [min to max]; decode = 1000 / ITL p50; TTFT p50; output = AIPerf output token throughput.

| Config | Protocol | Decode tok/s | TTFT | Output tok/s | GPU at start | SM clock (busy, median) | Power (busy) | CPU pkg | CPU MHz |
|---|---|---|---|---|---|---|---|---|---|
| llama `--fit`, 4k | cold | 36.5 [35.1 to 38.8] | 3.78 s | 22.5 | 44 to 51 C | 2,175 | 59 W | 95 C | 2,249 |
| | sustained | 36.1 [32.8 to 36.8] | 3.81 s | 21.9 | 67 to 68 C | 2,160 | 60 W | 96 C | 2,226 |
| llama `--fit`, 28k | cold | 38.7 [32.8 to 41.9] | 26.65 s | 7.2 | 50 to 51 C | 2,205 | 66 W | 92 C | 2,052 |
| | sustained | 35.8 [30.3 to 40.3] | 26.74 s | 6.8 | 61 to 63 C | 2,197 | 67 W | 94 C | 2,031 |
| llama tuned, 4k | cold | 76.4 [76.3 to 76.5] | 1.91 s | 46.2 | 50 to 51 C | 2,640 | 89 W | 91 C | 2,003 |
| | sustained | 76.3 [76.2 to 76.3] | 1.92 s | 46.1 | 61 to 68 C | 2,632 | 90 W | 94 C | 1,997 |
| llama tuned, 28k | cold | 74.4 [74.3 to 74.4] | 13.89 s | 13.7 | 51 C | 2,670 | 103 W | 92 C | 1,919 |
| | sustained | 74.3 [74.2 to 74.4] | 13.93 s | 13.6 | 63 to 66 C | 2,647 | 104 W | 95 C | 1,944 |
| Strata default, 4k | cold | 100.6 [98.7 to 103.2] | 1.38 s | 64.9 | 50 to 51 C | 2,572 | 97 W | 91 C | 2,942 |
| | sustained | 90.3 [88.2 to 93.5] | 1.40 s | 59.2 | 62 to 66 C | 2,580 | 94 W | 95 C | 2,773 |
| Strata default, 28k | cold | 99.1 [97.8 to 100.7] | 8.39 s | 18.5 | 50 to 51 C | 2,482 | 113 W | 91 C | 2,181 |
| | sustained | 91.7 [91.6 to 92.4] | 8.55 s | 21.0 | 68 C | 2,415 | 104 W | 96 C | 2,224 |
| Strata no draft, 4k | cold | 95.3 [92.0 to 96.1] | 1.41 s | 61.8 | 50 to 51 C | 2,572 | 94 W | 92 C | 2,970 |
| | sustained | 88.9 [87.2 to 89.0] | 1.43 s | 58.9 | 66 to 68 C | 2,572 | 92 W | 95 C | 2,791 |
| Strata no draft, 28k | cold | 96.9 [95.7 to 97.1] | 8.41 s | 21.0 | 50 to 51 C | 2,475 | 113 W | 91 C | 2,229 |
| | sustained | 88.1 [85.4 to 89.4] | 8.62 s | 19.4 | 68 to 69 C | 2,392 | 102 W | 96 C | 2,257 |

1. **Prediction confirmed.** Strata loses 7 to 10% decode when the machine is hot, in all four Strata cells, and the
   cold and sustained ranges do not overlap. Tuned llama.cpp moves by 0.1 tok/s. TTFT barely moves for anyone
   (Strata +1 to 2%).
2. **Mechanism, still not identified, and different per workload.** At 28k the sustained Strata runs have a lower SM
   clock (2,415 vs 2,482 MHz, -3%) and lower power (103 vs 113 W); the dominant throttle reason changes from software
   power cap (`0x4`) cold to software thermal slowdown (`0x20`) sustained. At 4k the SM clock is identical (2,572 to
   2,580) and power is under the limit, yet decode drops 7 to 10%; the mean CPU clock is 6% lower (2,942 to 2,773 MHz)
   with the CPU package at 95 vs 91 C. Strata runs the CPU harder than llama.cpp tuned (about 2,950 vs 2,000 MHz
   mean). Consistent with the 15:38 entry: a CPU-side or memory-side share of Strata's decode slows when the shared
   cooling is saturated. Not proven; GPU memory clock is fixed at 12,001 MHz in all runs.
3. **The CPU is hot in every run** (91 to 96 C package mean), even "cold" ones: the cold protocol cools the GPU, not
   the CPU. The laptop shares one cooling system.
4. **Drafter:** +5% at 4k cold (100.6 vs 95.3), +2% at 4k sustained, +2 to 4% at 28k. Small; output tok/s at 28k is
   not ordered (18.5 vs 21.0 cold).
5. **Headline for the article**: Strata 89 to 101 tok/s decode vs tuned llama.cpp 74 to 76 vs `--fit` 36 to 39.
   Strata leads tuned llama.cpp by 16 to 32% depending on heat; tuned llama.cpp is 1.9 to 2.1x `--fit` and does not care
   about heat. Report both protocols.

### 2026-12-08 20:45: UD-IQ4_XS file check (prep for part 3: Strata only, 256k, code review; part 2 stays the BoTorch search over both engines)

Part 2 candidate quant: UD-IQ4_XS, which Strata's Qwen4 catalog runs as a GGUF build
(`qwen4_family.GGUF_BUILDS`: UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS, Q5/Q6/Q8). UD-Q3_K_XL is not in that list, and SC117
publishes no UD-IQ3_XXS, so "Q3" on Strata would be an untested custom build.

| Shard (`~/gguf` on gaia) | Size | Downloaded (Paris) | Local SHA-256 = Hub `main` (`adc42b50ad`) | Last Hub change |
|---|---|---|---|---|
| `UD-IQ4_XS-00001-of-00002` | 20.52 GB | 2026-12-07 23:31 | `7cfc30e5159a6734…` yes | `d1875049ba`, 2026-12-07 16:59 UTC, "Sync official 2026-12-07 Qwen4 MTP weights (UD-IQ4_XS)" |
| `UD-IQ4_XS-00002-of-00002` | 11.52 GB | 2026-12-07 23:39 | `419b93856e79a6f2…` yes | `ea2d97abe1`, 2026-12-05 (tier added); same bytes as every tier's part 2 |

The local shard 1 is the post-MTP-update file (downloaded 6.5 h after the sync). Qwen's next commit (`c93e56b887`,
2026-12-08 06:25 UTC), titled like the update, changed only `README.md`: `e45bb9529f` is the only MTP update
(corrected 2026-12-09 16:45).

SC117's model card quality figures do not rank the quants: its "KLD" and "ΔPPL" compare each abliterated tier with the
official file of the *same* quant (the abliteration's cost, 0.035 to 0.040 for all tiers), on a 4-chunk 5-domain
corpus. Its code PPL even orders UD-Q3_K_XL (3.669) behind UD-IQ2_XS (3.630) and UD-Q2_K_XL (3.614), which on 4
chunks is noise. IQ2_XS vs IQ4_XS quality has to be measured here: KLD against UD-Q8_K_XL (`llama-perplexity
--kl-divergence`) on a code corpus, plus a planted-bug review set.

MTP on Strata 0.2.29 for a UD GGUF build does not read the draft layer from shard 1: setup builds it from Qwen's own
BF16 MTP tensors (`tools/mtp_fetch.py` → `mtp_pack.py` → `mtp_rt.py`, about 1.7 GB fetched) pinned at
`Qwen/Qwen4-35B-A3B@e45bb9529f` (`qwen4_family.HF_REVISION`), Qwen's 2026-12-07 update and the current MTP weights
(`c93e56b887` changed only `README.md`; corrected 2026-12-09 16:45). The drafter is the official, not abliterated, head: every draft is verified, so
text is unchanged, but acceptance (and so the speedup) may be a little lower than on the official model. Our IQ2_XS
install has no drafter (`--mtp off`); turning MTP on means re-running setup with the fetch.

### 2026-12-08 21:30: where Strata keeps the PLE table (probe)

Question for part 3: can the PLE table (`per_layer_token_embd`, GGUF part 2, 11.5 GB) be read from the NVMe instead of
RAM, to free memory? Probe (`ple_probe.sh`, IQ2_XS 32k profile, one 42-token prompt, 128 tokens out): the engine
process (`strata-host`) maps part 2 with `mmap`; it is file-backed page cache, not copied, not locked (`VmLck` 0,
`VmPin` 0, smaps `Locked` 0). After evicting the file from the page cache (`posix_fadvise DONTNEED`, `fincore` 0 B),
the whole 10.7 GiB is resident again by the time the server is ready (14 s): the engine reads the full table at
load. Engine RSS 26.8 GB = 14.7 GB anonymous (host experts and buffers) + 11.6 GB file (the PLE) + 0.55 GB shmem.
The CUDA build has no switch for it: `--ple-io` (direct reads through `PleReader`/`DirectFile`) is passed only on
Strix Halo (`STRATA_HALO_Q4=1`), `--ple-ram` is in the ignored-flag list.

So "PLE from NVMe" means capping the engine's memory (a cgroup `MemoryHigh` under `systemd-run --user --scope`) so the
kernel evicts PLE pages and faults rows back in from the NVMe on demand. A token touches one row of the table, so the
working set is the rows of the tokens a workload uses, a small share of the table. Prediction: about 9 to 10 GB of
RAM freed at a cap of anonymous + 1 to 2 GB, decode unchanged once warm, and TTFT of a long cold prompt a little
higher (host-side PLE gather waits on page faults). Risk: readahead or the load-time full read fighting the cap.

### 2026-12-08 21:50–22:15: part 2 design, first multi-turn try at 256k then 128k

Part 2 design (agreed): constrained BoTorch search over both engines, UD-IQ2_XS, same settings on both sides where
they exist (context, 8-bit KV, one slot, prompt cache on, MTP weights of the same 2026-12-07 update, greedy, thinking
off), workload close to daily coding use: multi-turn conversations whose later turns reuse the prompt cache. Context
first 256k, then **131072 (128k)** after llama.cpp failed to load at 256k (compute buffer of 2.6 GB with `-ub 2048`,
out of VRAM even with no MoE cache).

Setup: Strata re-installed with `--mtp on` (log `runs/strata-setup-iq2-mtp.log`): it fetched Qwen's BF16 MTP tensors
(1.72 GB) and built `prepared/UD-IQ3_XXS/mtp-rt`; the run config gains `qwen4_mtp`, `qwen4_mtp_mode`,
`qwen4_mtp_spec` (default 3), engine args unchanged; the MTP-off config is kept as `*.mtp-off.json`. `tune.py` gains
`--turns N` (AIPerf `--conversation-turn-mean N --conversation-turn-stddev 0`), `--mtp-spec N` (llama.cpp
`--spec-type draft-mtp --spec-draft-n-max N`; Strata `qwen4_mtp_mode/spec`) and passes `--ctx` to Strata as
`--max-context`. Script `scripts/multiturn-trial.sh`, per-turn table `scripts/turns.py`.

Workload: `--turns 4 --isl 16000 --osl 256 --requests 8 --warmup 1` (2 measured conversations growing 16k → 65k;
AIPerf sends the model's real answers back as history). Both engines reuse the cache: each turn processes only its
~16k new tokens (`usage_prompt_cache_read_tokens` = the previous turns). AIPerf rejects `--warmup 0` (my first fit
probe failed on that, so the first llama.cpp runs had no MoE cache and are discarded).

llama.cpp at 128k, part-1 settings (`--n-cpu-moe 40`, q8_0, `-ub 2048`, `--load-mode none`, 8 threads): the largest
MoE cache that answers is 2000 MiB (2400 loads at 7.7 GB, then cuBLAS fails on the first request). With MTP (3 draft
tokens) the draft context takes about 2 GB, so no MoE cache fits at all.

| 128k, 4 turns × 16k (2 conversations) | VRAM after load | TTFT per 16k turn | Decode, tok/s |
|---|---|---|---|
| llama.cpp, MoE cache 2000 MiB, MTP off | 7.3 GB | 7.6 to 8.6 s | 66 to 71 |
| llama.cpp, no MoE cache, MTP 3 | 7.3 GB | 8.2 to 9.3 s | 29 to 53 (acceptance 0.52 to 1.0) |
| Strata, MTP off | 7.1 GB | 4.6 to 5.4 s | 70 to 99 |
| Strata, MTP 3 | 7.1 GB | 5.6 to 6.3 s | 88 to 107 |
| (Strata, 256k, MTP off) | | 5.6 to 6.2 s | 66 to 85, one turn 152 |

Readings: (1) decode barely moves with depth (16k → 65k) on either engine. (2) Strata MTP adds 10 to 20% decode and
about 1 s of TTFT per 16k turn (the draft layer reads the prompt too). (3) llama.cpp MTP at 128k on 8 GB is a trade
against the MoE cache; the search needs the draft's own settings (`-ctkd/-ctvd q8_0`, `--spec-draft-n-ubatch`) to
make it fit. (4) Draft acceptance on AIPerf's synthetic prose ranges 0.52 to 1.0 and one Strata turn ran at 152
tok/s: synthetic text is not code, an argument for a coding dataset in the real search.

### 2026-12-08 22:40: part 2 protocol (review sessions, Pareto search), predictions written before the runs

Workload: `scripts/build_review_sessions.py` builds 4 code-review conversations from llama.cpp commits (public, MIT):
turn 1 = the source files of the directories the commit touches, at its parent, plus the diff and "review this pull
request" (53 to 55k tokens, counted with the model's vocabulary through `llama-tokenize`); turns 2 to 4 = short
follow-ups (corrected code, a test, a 6-bullet summary) with output caps 768, 768, 384 (turn 1: 1024). Session 1
(`c56be864f`) is the warmup; measured: `951d465f5` (moe-cache code move), `108f73adf` (grammar left factoring),
`d8c8cc4d9` (server MCP cancel). AIPerf `--custom-dataset-type multi_turn --dataset-sampling-strategy sequential`,
`--requests 12 --warmup 1`, greedy, natural end of sequence.

`tune.py` additions: `--dataset`, per-turn metrics from `profile_export.jsonl` (`first_ttft_p50_s`,
`followup_ttft_max_s`, `followup_out_tps`, `session_out_tps`, `decode_p50`, `followup_cached_share`), and
`search --pareto`: two objectives, follow-up output tok/s (up) and first-turn TTFT (down), constraint follow-up TTFT
<= 5 s, Optuna's BoTorch sampler (qLogEHVI with constraints, see the 2026-12-09 correction) after 8 startup trials (the
known-good setting, then 7 Sobol points).
Spaces (held equal: 128k, 8-bit KV, one slot, prompt cache, greedy, thinking off, same MTP weights):

| llama.cpp | Strata |
|---|---|
| `--n-cpu-moe` 36 to 40; `--moe-cache-mib` 0 to 2800 (step 200); `--moe-cache-cpu-share` 0 to 0.5; `-ub` 512 to 2048; load mode mmap / none; MTP draft tokens 0 to 4; draft KV f16 / q8_0; draft `-ub` 256 to 2048. Fixed: q8_0 KV, 8 threads | `--expert-cache` 1000 to 3400 experts (auto: 2615 without MTP, 1504 with); prompt chunk 1024 to 8192; CPU pool workers 0 (default) to 23; suffix drafter on / off; MTP draft tokens 0 to 4. Fixed: int8 KV |
| seed: part 1 tuned with a 2000 MiB cache (the largest that fits 128k) | seed: 2600 experts, chunk 4096, defaults |

Budget: Bayesian 25 trials per engine, random control 15 per engine (same seed trial), engines alternating
(`scripts/p2-search.sh`). Repeatability first (`scripts/repeat-check.sh`: each seed 3 times, interleaved).

Predictions:
1. Both engines clear 50 tok/s of follow-up output; Strata 85 to 105 (MTP 2 or 3 on the front), llama.cpp 65 to 85.
2. First-turn TTFT (54k): Strata 15 to 20 s, llama.cpp 25 to 30 s; Strata's MTP adds 2 to 4 s to it.
3. llama.cpp's front is MoE cache vs MTP: with q8_0 draft KV and a small draft `-ub`, MTP 2 to 3 fits beside a
   1000 to 1400 MiB cache and beats MTP off by 5 to 15%. Without those draft settings MTP loses (as at 22:15).
4. The Bayesian search reaches a larger hypervolume than random on llama.cpp (larger, constrained space, many OOM
   points); on Strata the two are close, because Strata's defaults are already near the front.

### 2026-12-08 22:45–23:20: repeatability on the review sessions (results)

Each seed setting 3 times, engines interleaved (`runs/p2-repeat`; llama.cpp: `--n-cpu-moe 40`, MoE cache 2000 MiB,
`-ub 2048`, `--load-mode none`; Strata: 2600 experts, chunk 4096; both MTP off, 128k, int8/q8_0 KV):

| Run | First-turn TTFT (54k) | Follow-up TTFT max | Follow-up output tok/s | Session output tok/s | Decode p50 | Mean output tokens |
|---|---|---|---|---|---|---|
| llama.cpp 1 / 2 / 3 | 29.47 / 29.52 / 29.58 s | 0.28 s | 61.7 / 61.8 / 61.8 | 37.0 / 36.9 / 36.9 | 64.2 / 64.3 / 64.2 | 663.6 (identical) |
| Strata 1 / 2 / 3 | 16.24 / 16.71 / 16.82 s | 0.26 / 0.61 / 0.25 s | 97.0 / 91.6 / 97.6 | 58.8 / 58.6 / 59.0 | 103.6 / 100.7 / 101.8 | 624 / 674 / 648 |

Readings: (1) llama.cpp is deterministic here too: the same text every run, every metric within 0.4%. (2) Strata's
greedy text changes from run to run (mean output 624 to 674 tokens; its CPU share and prompt-chunk paths are not
bit-exact, per its own `nv_defaults.cpp` notes), so its metrics spread 3 to 6%. (3) In Strata run 2, two follow-ups
re-read the previous answer (1,058 to 1,060 new tokens instead of about 32): TTFT 0.6 s, still far under the 5 s
limit. (4) Both engines read 99.9% of follow-up prompts from the cache. (5) Seeds before tuning: Strata leads by 57%
on follow-up output and needs 45% less first-turn TTFT. Decision: no repeats inside the search (Optuna's GP infers the
noise; settings effects such as MTP are expected at 10 to 20%); the top Pareto points of each engine get 3 repeats in
the confirmation step.

### 2026-12-08 22:57–23:10: first search launch discarded (CPU contention)

The first launch of `p2-search.sh` overlapped with a CPU-only dry run of the BoTorch sampler that I started on gaia to
check the code path (load average 31 to 34). Strata's seed trial measured 16.2 tok/s of follow-up output against 91.6
to 97.6 in the three clean repeats of the same setting: its CPU expert pool was starved. First-turn TTFT (GPU-bound)
was normal, 16.5 s. The search was stopped after 2 trials, kept as `runs/p2-strata-botorch-contaminated`, and
relaunched at 23:10 on an idle machine. Rule for the rest of the study: nothing CPU-heavy on gaia while a search runs.

### 2026-12-08 23:10 to 2026-12-09 03:09: the search (results)

`scripts/p2-search.sh`, idle machine, engines in turn: Strata Bayesian 23:10 to 00:24, llama.cpp Bayesian 00:24 to
02:01, Strata random 02:01 to 02:33, llama.cpp random 02:33 to 03:09. Data: `data/p2-{strata,llama}-{botorch,random}`;
analysis `scripts/p2_analysis.py` (figures `p2-pareto.png`, `p2-hypervolume.png`, candidates `data/p2-candidates.jsonl.gz`).
Each study ran one trial short of its budget (24 and 14): the enqueued start trial counted as done before it ran. Same
for every study, so the comparison holds; fixed in `tune.py` since.

| Study | Trials | Feasible | Failed | Hypervolume (above 50 tok/s, under 60 s) | Best follow-up output | Its first-turn TTFT |
|---|---|---|---|---|---|---|
| Strata, Bayesian | 24 | 24 | 0 | 2624 | 109.6 tok/s | 16.1 s |
| Strata, random | 14 | 10 | 4 | 2436 | 107.6 tok/s (MTP 4) | 21.0 s |
| llama.cpp, Bayesian | 24 | 19 | 5 | 360 | 61.8 tok/s (the start setting) | 29.5 s |
| llama.cpp, random | 14 | 5 | 9 | 357 | 61.8 tok/s (the start setting) | 29.6 s |

Strata:
- All 16 model-guided Bayesian trials (trials 8 to 23) have MTP off; 14 of them have a prompt chunk of 8192, an
  expert cache of 2900 to 3400 and 1 to 10 CPU pool workers (the other two tried 1800 experts and a chunk of 2048). Its front sits inside 15.9 to 16.1 s of first-turn TTFT, 93 to 110 tok/s of follow-up
  output: one setting family, with differences inside the run-to-run spread measured at 22:45 (91.6 to 97.6 tok/s for
  one setting). The confirmation step settles whether 109.6 beats the start's 97.3.
- The prompt chunk drives first-turn TTFT: 16 s at 8192, 20.6 s at 2048 (MTP off); the two trials at 1024 also had
  MTP on and took 29 s.
- MTP (2 to 4 draft tokens) gives about the same follow-up output as the best MTP-off settings in single trials (96
  to 108 tok/s against up to 110) and adds 4 to 6 s to the first turn (20.7 to 22.4 s). The repeats below revise
  this: MTP 4 is 4% faster on follow-ups. Unverified hypothesis for the TTFT cost: the drafter also prefills the 54k
  prompt.
- 22 or 23 CPU pool workers gave 63 to 81 tok/s in 3 of 4 trials, against about 105 for the best settings; the
  24-core CPU is then oversubscribed.
- The 4 random failures all have MTP 1: a native IQ pack needs `--spec` of at least 2 (the engine says so and exits).
  My search space allowed 1; the Bayesian study never drew it. A design error, not a memory limit.

llama.cpp:
- The feasible top is a single point, part 1's setting carried to 128k (`--n-cpu-moe 40`, MoE cache 2000 MiB, `-ub
  2048`). Above 2000 MiB the context fails to allocate (2600) or the first prefill runs out of CUDA memory (2200 with a
  CPU share of 0.2). MTP never fits beside a 2000 MiB cache (2 draft tokens: the draft KV cache fails to allocate);
  the MTP settings that load have a cache of 0 to 1200 MiB and lose on both axes (best: 50.2 tok/s at 81.6 s).
- After its 8 startup trials (the start setting, then 7 Sobol points: 4 failed, 3 feasible and worse), the Bayesian
  search proposed the start setting or its 1800 MiB
  neighbour in 15 of 16 trials (one more try at 2600 failed). The side effect is 12 repeats of the start setting:
  61.4 to 61.8 tok/s, 29.5 to 29.6 s.
- The other feasible settings take 41 to 85 s on the first turn. Each mixes a small micro-batch (`-ub` 512 or 1024),
  mmap loading, a small cache or MTP; 6 trials cannot separate those causes, so I do not split the blame.

Predictions (22:40) against results:
1. Partly right. Strata clears 50 tok/s with room to spare (93 to 110 on the front, above my 85 to 105, and with MTP
   off rather than on). llama.cpp reaches 61.8, under my 65 to 85: no setting beats part 1's.
2. Right on first-turn TTFT (Strata 15.9 to 16.8 s, llama.cpp 29.5 s). Strata's MTP costs 4 to 6 s, more than my 2 to 4.
3. Wrong. MTP does not fit beside a useful MoE cache on 8 GB at 128k, with any draft KV type or draft micro-batch tried.
4. Not shown. On llama.cpp both searches end at the start setting (360 vs 357). On Strata the Bayesian search ends 8%
   higher (2624 vs 2436), but the start setting alone measured 97.3 and 94.6 tok/s in the two studies, worth about
   100 of hypervolume. With 24 and 14 noisy trials, this budget cannot separate the two samplers.

### 2026-12-09 03:14–04:59: confirmation (results)

`scripts/p2-confirm.sh` (generated by `p2_analysis.py`): each engine's front points, its start setting and its best
MTP-on setting, 3 repeats each, round-robin over all candidates so drift spreads evenly; greedy, thinking off, same
review sessions. Identical settings run once (llama.cpp's front is its start setting). Table:
`scripts/p2_confirm_table.py`, data `data/p2-confirm`. Mean, then range over the repeats:

| Setting | First-turn TTFT (54k) | Follow-up output tok/s | Session output tok/s | Decode p50 | Follow-up TTFT max |
|---|---|---|---|---|---|
| Strata, front "max output" (3100 experts, chunk 8192, 4 pool workers) | 15.60 s (15.13 to 15.85) | **105.6** (103.7 to 108.8) | **64.7** (63.2 to 65.7) | 105.3 | 0.22 s |
| Strata, front "knee" (2900, 8192, 2 workers) | 15.80 s (15.67 to 15.93) | 102.4 (101.4 to 103.0) | 61.2 | 102.3 | 0.22 s |
| Strata, front "min TTFT" (3400, 8192, 1 worker) | 15.91 s (15.45 to 16.44) | 95.7 (95.0 to 97.1) | 60.1 | 94.5 | 0.59 s |
| Strata, start (2600, chunk 4096, default pool) | 16.83 s (16.76 to 16.93) | 99.1 (98.3 to 99.7) | 59.8 | 104.0 | 0.63 s |
| Strata, best MTP on (2400, 8192, 1 worker, 4 draft tokens) | 20.80 s (20.77 to 20.85) | **110.2** (107.5 to 112.5) | 58.5 | 113.8 | 0.24 s |
| llama.cpp, start = front (`--n-cpu-moe 40`, cache 2000 MiB, `-ub 2048`) | 29.58 s (29.55 to 29.61) | 61.7 (61.7 to 61.8) | 36.9 | 64.2 | 0.30 s |
| llama.cpp, best MTP on (`--n-cpu-moe 38`, cache 1200 MiB, mmap, `-ub 512`, 3 draft tokens) | 81.84 s (81.66 to 82.08) | 50.4 (47.8 to 53.9) | 18.7 | 54.3 | 0.67 s |

Readings:
1. The search's gain on Strata is real but smaller than its best single trial: 105.6 against 99.1 tok/s of follow-up
   output (+7%, ranges do not overlap) and 1.2 s less on the first turn (-7%). The trial that won the search measured
   109.6; its repeats average 105.6. The best of 24 noisy trials overstates its setting.
2. Strata's confirmed front has two ends. MTP off (15.6 s, 105.6 tok/s) and MTP 4 (20.8 s, 110.2 tok/s): MTP buys 4%
   on follow-ups for 5.2 s more on the first turn. Over a whole 4-turn session MTP off is faster (64.7 against 58.5
   tok/s of output), because the first turn dominates. For review sessions I would keep MTP off.
3. Among the MTP-off front points, 4 pool workers with 3100 experts beat 1 worker with 3400 experts by 10%. Cache
   size and workers change together here, so this does not isolate the pool.
4. llama.cpp's best is part 1's setting; MTP on it costs 18% of follow-up output and 2.8 times the first-turn TTFT.
5. Tuned against tuned at 128k: Strata gives 71% more follow-up output (105.6 against 61.7 tok/s), 75% more session
   output, and needs 47% less first-turn TTFT (15.6 against 29.6 s). Both keep follow-up TTFT under 0.7 s from the
   prompt cache.

### 2026-12-09 04:35–05:45: thinking on (results, and two fairness fixes)

Each engine's best setting (Strata: 3100 experts, chunk 8192, 4 pool workers, MTP off; llama.cpp: part 1's setting),
2 runs each, thinking on (`reasoning_effort` high), Qwen4's sampling (temperature 1.0, top_p 0.95, top_k 20, seed 42),
output caps doubled (2048, 1536, 1536, 768), same review sessions.

First attempt (04:35, `review-sessions-think.jsonl`): not comparable. Strata, by default, cuts its thinking to leave an
answer reserve of max(512, cap/4) tokens under `max_tokens` (`ANSWER_RESERVE_MIN`, `server_parts/base.py`); llama.cpp
has no such rule and thought until the cap on every turn, so it never answered. AIPerf then replays the reasoning as
the assistant turn (its fallback when a reply holds only reasoning, `base_endpoint.py`), and llama.cpp's follow-ups
carried about 2,080 new tokens each against about 530 on Strata (follow-up TTFT 1.45 s against about 0.5 s). A rerun with
`--no-reasoning-preserve` (05:02, now in `tune.py` with thinking on: drop past reasoning from the history, as the
Qwen template and Strata do) changed nothing, which pointed to the missing answer rather than the template. A direct
request confirmed llama.cpp splits `reasoning_content` from `content` correctly; its `usage` has no reasoning-token
count, so AIPerf's reasoning share reads 0 for llama.cpp whatever it does.

Fix (05:19, `scripts/p2-think-budget.sh`): `build_review_sessions.py --think-budget` adds a per-turn AIPerf `extra`
field `reasoning_budget_tokens` = cap less Strata's own reserve (1536, 1024, 1024, 384). Both engines read that field,
so both stop thinking at the same point and answer. Same texts as the first attempt (checked). History growth per
follow-up is now the same on both (about 540 tokens).

| Setting | First-turn TTFT | Follow-up TTFT max | Follow-up output tok/s | Session output tok/s | Decode p50 | Reasoning share (Strata's count) |
|---|---|---|---|---|---|---|
| Strata, thinking off (greedy, confirmation above) | 15.60 s | 0.22 s | 105.6 | 64.7 | 105.3 | |
| Strata, thinking on, budgeted | 15.49 s (15.21 to 15.76) | 0.45 s | 98.9 (98.6 to 99.3) | 78.5 | 100.0 | 0.67 |
| llama.cpp, thinking off (greedy) | 29.58 s | 0.30 s | 61.7 | 36.9 | 64.2 | |
| llama.cpp, thinking on, budgeted | 29.65 s (29.56 to 29.73) | 0.75 s | 62.8 (62.7 to 62.8) | 48.3 | 65.7 | not reported |

Readings:
1. Thinking does not change first-turn TTFT (prefill is the same prompt) and changes follow-up output by -6%
   (Strata) and +2% (llama.cpp). The sampling also changed (greedy to Qwen's), so these small shifts are not thinking
   alone. Session output rises on both because every turn now writes up to its cap.
2. Follow-up TTFT doubles (0.22 to 0.45 s, 0.30 to 0.75 s): each follow-up now carries the previous answer of about
   510 tokens instead of short replies. Still far under the 5 s limit.
3. With thinking on, Strata keeps its lead: 57% more follow-up output (98.9 against 62.8 tok/s), 48% less first-turn
   TTFT.
4. Every turn hit its cap on both engines (mean output 1472 tokens = the mean cap): answers were cut at the reserve.
   This measures speed, not review quality; day-to-day use would need larger caps (part 3).
5. Lesson for the benchmark: "same flags" is not "same work" once thinking is on. An engine default (Strata's answer
   reserve) changed what the other engine was asked to do, and the load generator's fallback hid it as a slower
   follow-up. Per-turn TTFT and history growth caught it.

### 2026-12-09 07:20: correction, the acquisition function was qLogEHVI, not qNEHVI

Checked in `optuna_integration/botorch/botorch.py` (optuna-integration 5.1.0, BoTorch 0.18.1): with 2 objectives,
`BoTorchSampler`'s default `candidates_func` is `qehvi_candidates_func`, which fits one `SingleTaskGP` on the
objectives and the constraint and maximizes `qLogExpectedHypervolumeImprovement` (box decomposition of the observed
feasible front, reference point = the worst observed value of each objective). I wrote qNEHVI in the protocol, the
scripts, the figure legends and the README; all corrected. The startup phase was the enqueued start setting plus 7
Sobol points (`QMCSampler`), then 16 model-guided trials, one at a time, each refitting the GP on every finished trial.

Why it matters: qNEHVI integrates over the noise of the observed points; qLogEHVI takes the observed front as exact.
A noisy lucky trial then defines the front and draws the next proposals to its neighbourhood. That fits both
studies: Strata's best trial (109.6 tok/s) confirmed at 105.6, and llama.cpp's search returned to its start setting 12
times. Failed trials enter the GP as (0 tok/s, 300 s), a cliff next to the only good point, which pushes the same way.
For part 3: pass `candidates_func=qnehvi_candidates_func` explicitly, and give failures a constraint only, not a
fake objective value.

### 2026-12-09 11:58: part 3 design change, Basalt against Strata (decision rule written before any run)

Part 3 is no longer Strata only (20:45 entry). Basalt v0.7.2 (`v0.7.2-6-g36ce9ad1c`, a Blackwell fork of Strata) runs
on gaia with Qwen's official NVFP4 pack (`Qwen4-35B-A3B-NVFP4.basalt`, built from Qwen's BF16 checkpoint, not
abliterated), int8 KV, 256k context, thinking on (effort high), vision on. Part 3 compares it with Strata 0.2.29 on an
abliterated IQ4_XS GGUF, the file I would keep on Strata. IQ4_XS rather than IQ3: closest in bits per weight (NVFP4
experts 4.5 with their scales, IQ4_XS 4.25, IQ3_S 3.44) and in bytes once the n-gram table is left out (pack about
21.3 GiB, Uncensored-AD IQ4_XS 21.1, SC117 UD-IQ4_XS 19.1, Uncensored-AD IQ3_S 18.2). Abliteration stays in the
comparison: it is part of what I would run.

Benchmarks run one request at a time. Basalt's start log at 256k: an expert cache of 2,027 slots (3.34 GiB) at an
empty context, whose last 1,763 slots the KV takes as the context grows; one session reaches about 248,832 positions,
not 262,144.

Decision rule: switch to Basalt only if, at equal review quality (planted-bug hit rates within each other's 95%
interval), it is at least 25% faster on first-turn TTFT or follow-up output tok/s on the review sessions at 256k, and
not slower on the other. Otherwise stay on Strata.

### 2026-12-09 12:48: part 3 decision rule revised (before any run)

The 11:58 rule had three holes, found in a review of the part 3 plan:

- With 25 planted-bug items, each hit rate's 95% interval is about ±18 points, so "within each other's interval" let
  Basalt be about 15 points worse and still count as equal. The quality gate almost could not fail.
- "25% faster" was undefined for a time, and "not slower" had no tolerance, while Strata's greedy output already
  varies 3 to 6% from run to run (22:45 entry).
- The rule looked at review sessions only. Deep agent sessions, where Basalt's KV takes expert-cache slots, were left
  out, although code-agent work is half of what part 3 is for.

Revised rule, replacing the 11:58 one. Switch to Basalt only if all three hold; otherwise stay on Strata.

1. **Quality, non-inferior.** On the planted-bug set, each item's hit share is the mean over its 3 repeats. The 95%
   interval of the paired difference B − S, by bootstrap over items, stays above −10 points. The repeats are not extra
   items.
2. **Faster on one review metric.** On the confirmation means of each engine's chosen setting, review sessions at
   256k: first-turn TTFT of B at most 0.80 × S, or follow-up output tok/s of B at least 1.25 × S.
3. **Not slower elsewhere.** On the other review metric, and on the agent session's decode tok/s at 150k to 200k
   tokens of context, B is within tolerance of S or better. Tolerance per metric: the larger of 5% and the larger
   relative spread ((max − min) / mean) of the two engines' confirmation repeats on that metric.

Planted-bug answers are also scored for false alarms on clean control diffs. That rate is reported but does not enter
the rule.

### 2026-12-09 13:00: correction, two part 2 search readings (23:10 entry)

Re-read from `data/p2-strata-botorch/trials.jsonl.gz` and `data/p2-strata-random/trials.jsonl.gz`:

- "29 s at 1024" credited the prompt chunk alone. Both chunk-1024 trials (`random-s1-t004`, `random-s1-t010`) also had
  MTP 3 and took 29.4 and 28.8 s; the 2048 trial at 20.6 s (`botorch-s0-t013`) had MTP off. Part of the 1024 cost is
  MTP's.
- "cost 25 to 40%" had no stated reference. The three trials with 22 or 23 pool workers gave 63.5, 69.7 and 80.9 tok/s
  of follow-up output (the fourth, `botorch-s0-t007`, 105.0); the best setting confirmed at 105.6 (03:14 entry).

Both bullets of the 23:10 entry now say this.

### 2026-12-09 13:30: part 3 smoke run of `tune.py --backend basalt` (prediction written before the run)

Purpose: prove the Basalt backend (plan step 0), not a result for the article. Job file `scripts/p3-smoke.sh`, run
`p3-smoke-basalt`. Basalt v0.7.2, NVFP4 pack, the running config (int8 KV, `ple-io ram`, vision dynamic), 262,144
context, part 2's review sessions (3 sessions of a 54k first turn and 3 follow-ups, 12 requests, 1 warmup), thinking
off, greedy. Two trials: the config as it is, then the same with `--drafter mtp --spec 4`, to check that engine flags
reach the engine. gaia idle before the run (load 0.16, GPU 37 °C).

Predictions:

- Both trials load through `tune.py` in under 60 s (the 11:31 service start loaded in 13 s), `/health` answers, AIPerf
  finishes, and `read_turn_metrics()` returns first-turn and follow-up figures.
- `basalt.service` is active again after the run; each trial folder holds an `engine.log` with an `expert cache`
  line.
- First-turn TTFT 10 to 25 s; follow-up output 80 to 140 tok/s with the default drafter (DFlash 2, 8). For reference
  only (other engine, file and context): Strata IQ2_XS at 128k, 15.6 s and 105.6 tok/s (03:14 entry).
- The MTP 4 trial: follow-up output within 20% of the default's.
- Unsure, about even odds: whether Basalt's usage reports cached prompt tokens (`followup_cached_share` above 0.9
  if it does, 0 if not). `clean()` needs them.
- Trial time, server load included: 5 to 10 min.

### 2026-12-09 13:37: smoke run results, two backend bugs, rerun `-r2` (prediction)

`p3-smoke-basalt`, 13:31 to 13:35. Both trials ran, AIPerf finished, `basalt.service` was active again after the run.
Scored against the 13:30 predictions (per-turn figures from `read_turn_metrics()`, profiling phase):

| Trial | First-turn TTFT | Follow-up output | Decode p50 | Follow-up TTFT max | Ceiling | Trial time |
|---|---|---|---|---|---|---|
| config (DFlash 2, 8) | 6.13 s | 134.8 tok/s | 141.8 tok/s | 0.26 s | 248,832 | 103 s |
| `--drafter mtp --spec 4` | 6.66 s | 120.7 tok/s | 136.1 tok/s | 0.40 s | 233,472 | 108 s |

- First-turn TTFT: wrong, 6.1 s against 10 to 25 s predicted. The engine log reads the 55k prompt at about 8,800
  tok/s.
- Follow-up output 134.8 tok/s: inside 80 to 140. MTP 4 is 10% slower: inside the 20% predicted. The flags reached
  the engine (`drafter=mtp spec=4` in the start line).
- Cached prompt tokens are reported (`followup_cached_share` 0.999), so `clean()` works on Basalt's records.
- Trial time: wrong, under 2 min against 5 to 10.
- The MTP drafter's head takes VRAM: the ceiling drops from 248,832 to 233,472, so the ceiling depends on the
  drafter too, not only on the start.
- The KV takes expert-cache slots as the context grows: 2,027 slots at start, 1,662 at 55k tokens (engine log).

Two bugs, so this run is superseded:

- `load_s` 1.0: Basalt's `/health` answers 200 while the model loads, with `"loaded": false`. The warmup request
  waited for the load (TTFT 15.6 s against 6.1 for the measured first turns), so the measured requests are clean, but
  the load time is lost. `wait_healthy()` now also waits for `loaded` to be true.
- Basalt appends every start to one `engine.log` per model, so each trial's copy held earlier starts (the 11:31
  service start, and for the second trial the first trial). `keep_engine_log()` now keeps the last start only, from
  its `basalt: system:` line.

Rerun `p3-smoke-basalt-r2` (`scripts/p3-smoke.sh p3-smoke-basalt-r2`), same workload. Predictions: `load_s` 8 to 20 s;
the warmup TTFT close to the measured first turns (5 to 8 s); each `engine.log` holds one start; the metrics within
5% of the table above.

### 2026-12-09 13:41: smoke rerun `-r2` (results)

`p3-smoke-basalt-r2`, 13:37 to 13:41, `basalt.service` active again after it.

| Trial | Load | Warmup TTFT | First-turn TTFT | Follow-up output | Decode p50 | Trial time |
|---|---|---|---|---|---|---|
| config (DFlash 2, 8) | 14 s | 6.05 s | 6.16 s | 132.3 tok/s | 135.9 tok/s | 115 s |
| `--drafter mtp --spec 4` | 15 s | 6.16 s | 6.64 s | 122.7 tok/s | 127.1 tok/s | 116 s |

- Load 14 and 15 s, warmup TTFT 6.1 s, one start per `engine.log` (and none of the 11:31 lines in
  `expert-cache-stats.csv.gz`): the two fixes hold.
- Against the first run: first-turn TTFT and follow-up output within 2%, decode p50 4% lower for the config and 7%
  lower for MTP 4, the last outside the 5% predicted. Two runs of 3 sessions are too few to call it drift or noise.
- The backend works end to end on gaia (plan step 0, item 4). Trial time with this workload: about 2 min, so step
  2c's budget can be set from the agent sessions' own length once they exist.

### 2026-12-09 14:34: part 3 workloads built (no GPU run)

**Arm S file check (shard 2).** `gguf-dump` on gaia: shard 2 of each two-shard GGUF holds one tensor, the n-gram table
`per_layer_token_embd.weight` (128 × 160,003,584). Uncensored-AD IQ4_XS stores it as Q4_1 (12,208 MiB), SC117
UD-IQ4_XS as IQ4_NL and AD IQ3_S as Q4_0 (10,987 MiB each). So the 11:58 sizes without the table hold: AD IQ4_XS
21,582 MiB, SC117 19,566 MiB, against the NVFP4 pack's about 21,830. AD's table is also a different quant from the
other files' (5 bits per weight against 4.5).

**Planted-bug items.** A finder for step 1b (small bug-fix commits reverted, with their lines as ground truth) gave,
at llama.cpp `279ba5e94` after filtering out fixes a reader cannot find, 29 items since 2026-10-01, 44 since
2026-09-01 and 79 since 2026-06-01 (5 since Qwen4's release on 2026-12-03; Qwen publishes no training cutoff). It was
not kept: see the next entry.

**Agent session** (`build_review_sessions.py --mode agent`, llama.cpp `279ba5e94`): a 12k-token preamble (agent instructions, eight tool
descriptions, then llama.cpp's `AGENTS.md`, `CONTRIBUTING.md`, `docs/build.md` and the server README), a task (add a
`--slot-save-limit` option to llama-server), then 27 tool results: file reads cut at 10k tokens, `git grep` results,
real diffs of recent server commits, directory listings, and the server's test files in place of a test log (no
build or test log exists on gaia to take one from). 28 turns, 189,355 input tokens, output caps 300 to 800, so about
200k tokens of context at the end. The file also holds a 4-turn warmup session (39k tokens, its own opening line so
that it shares no cached prefix with the agent session) and part 2's second review session. AIPerf: `--warmup 4
--requests 32`. Built twice, same SHA-256.

Part 2's `review-sessions.jsonl` rebuilds byte for byte after these changes.

### 2026-12-09 14:56: part 3 decision rule without the quality gate (before any run)

My decision: part 3 does not measure review quality. The two engines run near-equivalent 4-bit versions of one
model, so I take quality as about the same and compare speed only. This drops step 1 (1a was already dropped at
13:00 for want of a reference) and the quality clause of the 12:48 rule. Revised rule, replacing the 12:48 one:
switch to Basalt only if both hold; otherwise stay on Strata.

1. **Faster on one review metric.** On the confirmation means of each engine's chosen setting, review sessions at
   256k: first-turn TTFT of B at most 0.80 × S, or follow-up output tok/s of B at least 1.25 × S.
2. **Not slower elsewhere.** On the other review metric, and on the agent session's decode tok/s at 150k to 200k
   tokens of context, B is within tolerance of S or better. Tolerance per metric: the larger of 5% and the larger
   relative spread ((max − min) / mean) of the two engines' confirmation repeats on that metric.

What this leaves unmeasured, to say in the write-up: arm S runs abliterated weights (SC117's card puts abliteration at
KLD 0.035 to 0.040 against the official file, 20:45 entry), and NVFP4 and IQ4_XS round differently.

### 2026-12-09 14:58: arm S file, and thinking on for the speed runs

Arm S runs SC117's abliterated UD-IQ4_XS (`~/gguf/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-0000{1,2}-of-00002.gguf`,
checked against the Hub at 2026-12-08 20:45): the file of parts 1 and 2's family, and a quant in Strata's Qwen4
catalog. Without the n-gram table it is 19,566 MiB against the NVFP4 pack's about 21,830, so Strata moves about 10%
fewer bytes; the write-up states it. Not chosen: Uncensored-AD IQ4_XS (21,582 MiB, not a catalog build).

Speed runs measure realistic use for code, so thinking is on (effort high) with Qwen's sampling (temperature 1.0,
top_p 0.95, top_k 20) and a fixed seed, and every turn carries the same `reasoning_budget_tokens` on both engines
(`build_review_sessions.py --think-budget`), as in part 2's thinking runs (04:35 entry). Greedy decoding with thinking
on tends to loop, which would also inflate draft acceptance. Part 2's thinking-off figures link through the
calibration run only.

### 2026-12-09 15:19: part 3, the chosen setting and Basalt's ceiling (before any run)

The 14:56 rule compares "each engine's chosen setting" without saying how a search picks it, and the search would
optimize the review metrics only, so it could favour a Basalt setting that loses on agent decode. My decision:

- **Agent decode is a search constraint.** A trial's agent-session decode tok/s at 150k to 200k tokens of context
  must be at most 5% below the engine's start trial's. The chosen setting is the confirmed point with the highest
  follow-up output tok/s among those whose confirmation mean meets the same bound against the start setting's
  confirmation mean. Not chosen: agent decode as a third objective (a thin front on 40 trials).
- **Basalt's ceiling is a search constraint.** Basalt's ceiling moves with the start and the drafter (248,832
  with DFlash 2 and 233,472 with MTP in the 13:37 entry), and the search varies settings that take VRAM. A trial whose
  start-log ceiling is below the agent session's final context counts as a constraint violation, and its workload is
  skipped. Not chosen: bounding `kv-resident` and `vram-reserve-mib` by load probes, or shortening the agent session.

### 2026-12-09 15:32: part 3 runs Bayesian search only (before any run)

Part 2's write-up now says the Bayesian search did not clearly beat random search on Strata at 24 trials: the gap was
about the size of run-to-run noise, and the same seed setting gave 97.3 and 94.6 tok/s of follow-up output in the two
studies (`data/p2-strata-botorch`, `data/p2-strata-random`, first trials, started at 63 and 65 °C with no cooldown).
My decision: part 3 runs no random-search control. Its question is which engine, not which optimizer; the rule reads
confirmation means of 3 interleaved repeats, so a lucky search trial does not decide it; and the acquisition is now
qNEHVI (07:20 entry). gaia is free for part 3 at any hour, so the search length follows the measured trial time, and
one discarded trial at the start setting runs before trial 0 so that the agent-decode reference (15:19 entry) is
measured warm.

### 2026-12-09 15:35: part 3 arm S setup and load check at 262,144 (prediction written before the run)

Job file `scripts/p3-strata-setup.sh`, run `p3-load-strata-iq4`. gaia idle before it (load 0.07, GPU 38 °C,
`basalt.service` serving, stopped by `tune.py` for the trials and started again after).

1. Install SC117's UD-IQ4_XS as a custom build (`--model UD-IQ4_XS`, hard links of the two `~/gguf` shards, as the
   IQ2_XS install did), `--context 262144 --kv int8 --mtp on --loop off --vision no --effort off`. The MTP runtime is
   the one the IQ2_XS install built from Qwen's BF16 tensors at the pinned revision (`e45bb9529f`, stamp
   `.strata-drafter-source.json`), copied into the IQ4_XS folder: setup reuses a runtime with a current stamp
   (`setup.qwen4_gguf_mtp_rt`, `drafter_source.state`), so nothing is fetched, and both Strata builds draft with the
   same head.
2. `tune.py --backend strata --model iq4 --ctx 262144`, part 2's review sessions (12 requests, 1 warmup), thinking
   off, greedy, as the Basalt smoke run: the run config as setup wrote it (`--fit`), then the same with MTP 3.

Predictions:

- Setup finishes without a download and writes the run config; under 10 min (the IQ2_XS prepare took about 2 min).
- Both trials load at 262,144 and answer every request (75%). Load 20 to 60 s.
- Expert cache at start, `--expert-cache auto`: 1,300 to 2,000 experts. Basis: IQ2_XS experts take 0.95 MiB each
  (3,806 in 3.52 GiB, 2026-12-08 10:30), NVFP4 1.69 MiB (Basalt, 2,027 in 3.34 GiB at 256k), IQ4_XS about 1.6 MiB.
  MTP 3 takes 0 to 600 more.
- First-turn TTFT 17 to 25 s, follow-up output 65 to 95 tok/s for the run config (IQ2_XS at 128k: 15.6 s,
  105.6 tok/s, 03:14 entry): larger experts, fewer of them on the GPU.
- MTP 3: follow-up output 0 to 20% above the run config, first-turn TTFT about 1 s more (2026-12-08 21:50, reading 2).

### 2026-12-09 15:44: arm S setup and load check (results)

**Setup, first attempt discarded.** With `basalt.service` serving, setup read a 1 GB card ("A card of 1 GB holds
only part of UD-IQ4_XS", log `gaia:~/src/llm-tuning/runs/strata-setup-iq4-mtp-vram1gb.log`): it sizes the card as
the smaller of total and free VRAM, and `gpu_fit.unsloth_kv_resident_default` turned that into `--kv-resident 4096`
(the 4.5 GB tier). That run config is kept on gaia as `*.vram1gb.json` and was not used. The job file now stops
`basalt.service` during the install. The rerun (15:37, 10 s, every prepared file reused) read 8 GB and wrote the
IQ2_XS config's arguments plus `--max-context 262144 --kv-resident 16384`: Strata keeps 16,384 positions of KV on the
card and streams older pages to pinned RAM, from 64k of context up on this tier.

Nothing was fetched for MTP: setup reused the copied runtime ("MTP: on (mtp-rt)"). It looked for the picture reader
(`mmproj-BF16.gguf`) in the GGUF folder despite `--vision no`, did not find it, and left pictures off; with
`--gguf-dir` setup does not download. Prepared trunk: 19,922,402,432 bytes, written 29 s after the first attempt
started (file checks included).

**Load check** (`p3-load-strata-iq4`, 15:37 to 15:43, both trials loaded and answered 12 of 12 requests,
`basalt.service` active again after):

| Trial | Load | Expert cache at start | First-turn TTFT | Follow-up output | Decode p50 | Follow-up TTFT max | GPU at start |
|---|---|---|---|---|---|---|---|
| run config (`--fit`) | 11 s | 2,005 experts, 3.18 GiB | 15.79 s | 78.2 tok/s | 88.0 tok/s | 0.49 s | 41 °C |
| MTP 3 | 10 s | 1,428 experts, 2.27 GiB | 25.20 s | 111.9 tok/s | 119.8 tok/s | 0.66 s | 64 °C |

Scored against the 15:35 predictions:

- Setup without a download, under 10 min: right.
- Loads at 262,144 and answers every request: right. Load 10 to 11 s: wrong, faster than 20 to 60 s.
- Expert cache 2,005: just above 1,300 to 2,000. An IQ4_XS expert takes 1.62 MiB (3.18 GiB / 2,005), as predicted
  (about 1.6). MTP 3 took 577 experts: inside 0 to 600.
- First-turn TTFT 15.8 s: wrong, faster than 17 to 25 s, and about IQ2_XS's 15.6 s at 128k. Follow-up output 78.2
  tok/s: inside 65 to 95.
- MTP 3: wrong on both. Follow-up output +43% (predicted 0 to 20%), first-turn TTFT +9.4 s (predicted about 1 s).
  The slower first turn holds for all four first turns, warmup included (23.2 to 25.7 s against 14.5 to 16.5 s), so
  it is not the trial's start. Two candidate causes, not separated by this run: the 577 experts MTP takes from the
  cache, and the draft layer reading the prompt. The routed experts crossing PCIe rose from 1 to 4.5% to 7.6 to 10.5%
  per request (engine log `done` lines). AIPerf's records carry no draft acceptance for Strata.

Method lapse: the job file had no idle gap between the two trials. The MTP 3 trial started at 64 °C with a 1-minute
load average of 11.7 (the first trial's engine shutting down), against 41 °C and 0.56 for the first. Its numbers are
a load check, not a comparison; part 3's later job files wait 90 s between tests.

For reference only, not a reading of the rule (thinking off, greedy, untuned settings, one run each): Basalt's
running config on the same workload gave 6.16 s and 132.3 tok/s (13:41 entry).

Strata's own log (`~/src/strata/<model>.log` on gaia, one file per model, every start appended) holds per request the
prompt read rate and the draft acceptance. The load check's slices are now in each trial folder as `engine.log`, and
`sync_runs.sh` copies their `strata serve:` and `KV streaming` lines into `expert-cache-stats.csv.gz`. They show that
MTP and the suffix drafter already run together: with MTP 3 the engine has `--suffix-draft` at its default (3,
engine help: "0 = MTP only") and logs suffix windows beside the MTP drafts. Prompt read rate: 3,439 to 3,531 tok/s
without MTP, 2,214 tok/s with it.

### 2026-12-09 15:53: arm S probes: MTP's first-turn cost, suffix drafter off, expert-cache top (prediction)

Job file `scripts/p3-strata-probe.sh`, run `p3-probe-strata-iq4`. `basalt.service` stopped for the whole job, 90 s
idle after every trial, each trial's slice of Strata's log kept as `engine.log`. gaia before it: load 0.19, GPU
40 °C. Context 262,144, part 2's review sessions, thinking off, greedy.

1. Where MTP 3's 9.4 s of first-turn TTFT comes from (12 requests each, the load check's workload): the run config
   (2,005 experts), the run config at 1,428 experts with MTP off, the run config with MTP 3 (1,428 experts).
2. MTP 3 with `--suffix-draft 0` (4 requests): the switch that the search would use for "suffix drafter off".
3. The top of `--expert-cache`: 2,300, 2,600, 2,900 with MTP off, then 1,700, 2,000, 2,300 with MTP 3 (4 requests
   each), each ladder stopping at its first failed trial.

Predictions:

- Fit and MTP 3 reruns within 5% of the load check on first-turn TTFT and follow-up output.
- 1,428 experts, MTP off: first-turn TTFT 17 to 21 s, so most of MTP's 9.4 s comes from the draft layer reading the
  prompt (MTP read the prompt at 2,214 tok/s against 3,439 to 3,531 without). Follow-up output 65 to 75 tok/s.
- MTP 3 with the suffix drafter off: loads, follow-up output within 10% of MTP 3 with it on.
- Ladders: the top that loads and answers is auto plus 200 to 350 experts (setup's `--vram-reserve-mib 512` is
  about 300 experts of 1.62 MiB): 2,300 loads and 2,600 fails without MTP; 1,700 loads and 2,000 fails with MTP 3.
  About even odds that Strata clamps a cache too large for the card instead of failing; the start line's expert
  count says which.
- Job time: 35 to 45 min.

### 2026-12-09 16:30: arm S probes (results)

`p3-probe-strata-iq4`, 15:53 to 16:28 (35 min), 10 trials, all loaded and answered, `basalt.service` active again
after. GPU at trial start 41 °C for the first, 48 to 50 °C for the rest; 1-minute load 2.0 to 4.0 after the first
(the previous engine's shutdown, inside the 90 s gap). Expert counts and prompt chunks from each trial's
`engine.log` (`expert-cache-stats.csv.gz`).

| Trial | Requests | Experts (asked) | Prompt chunk | First-turn TTFT | Follow-up output |
|---|---|---|---|---|---|
| run config | 12 | 2,005 (auto) | 4096 | 15.80 s | 82.7 tok/s |
| MTP off | 12 | 1,428 (1,428) | 4096 → 2048 | 24.97 s | 92.0 tok/s |
| MTP 3 | 12 | 1,428 (auto) | 4096 → 2048 | 24.85 s | 115.0 tok/s |
| MTP 3, `--suffix-draft 0` | 4 | 1,434 (auto) | 4096 → 2048 | 25.34 s | 115.5 tok/s |
| MTP off | 4 | 2,241 / 2,254 / 2,259 (2,300 / 2,600 / 2,900) | 4096 | 15.84 to 15.86 s | 68.7 to 76.1 tok/s |
| MTP 3 | 4 | 1,668 / 1,671 / 1,671 (1,700 / 2,000 / 2,300) | 4096 | 16.08 to 16.09 s | 75.3 to 113.8 tok/s |

Scored against the 15:53 predictions:

- Reruns: first-turn TTFT within 1.4% of the load check; follow-up output +5.8% (run config, just outside 5%) and
  +2.8% (MTP 3).
- 1,428 experts with MTP off: wrong. First-turn TTFT 25.0 s, the same as MTP 3's, not 17 to 21 s. MTP's 9.4 s comes
  from the smaller expert cache, not from the draft layer: below some count between 1,434 and 1,668 the engine logs
  "prompt chunk 4096 -> 2048 tokens so its buffers fit in every expert cache" (`--prefill` auto: "the largest chunk
  up to 8192 whose buffers the expert cache can lend"), and the prompt is read at 2,137 to 2,281 tok/s instead of
  3,374 to 3,517. MTP 3 at 1,668 experts keeps the 4096 chunk and reads the first turn in 16.1 s. The same trials
  also lose the "#4870 mid-coverage expert cache" adaptive defaults (shown at 16.3% of the 10,240 slots and above,
  not at 13.9%). Follow-up output at 1,428 experts, MTP off: 92.0 tok/s, wrong (65 to 75), and above the run
  config's 82.7 with 2,005 experts; this run does not say whether the adaptive defaults or noise did that.
- MTP 3 with the suffix drafter off: right, it loads and runs (no `suffix drafts` lines in its log, 13 in the
  suffix-on trial). Follow-up output 115.5 against 115.0, but on 4 requests against 12, so not a measured effect.
- Ladders: right on the top, wrong on the failure. Strata clamps an expert cache too large for the card instead of
  failing: the top is 2,259 experts without MTP and 1,671 with MTP 3, auto plus 254 and 243 (predicted 200 to 350).
  Nothing failed, so both ladders ran to the end.
- Job time 35 min: right.

Noise. With the same setting and the same requests (MTP 3, 1,671 experts, asked 2,000 and 2,300), the follow-up
requests gave 79.2 and 79.3, 75.3 and 100.8, 82.4 and 122.9 tok/s; draft acceptance moved with them. Strata is not
bit-for-bit repeatable here (its sm_120 start line: `ADAPT_FETCH` "does not give bit-for-bit" results). First-turn
TTFT repeats to 0.1%. A search trial with one review session of 3 follow-ups would see the same spread on its
follow-up output objective.

### 2026-12-09 16:39: part 3 trial workload and confirmation repeats (before any search run)

The noise is not a cache effect. In the two identical MTP 3 probes (1,671 experts), every follow-up reused the whole
earlier prompt, the expert cache hit rate matched within a point per request (70.4 to 80.6%), and draft acceptance
was close (436 of 520 against 440 of 548 on the fourth request); yet the last two requests took 9.8 and 4.7 s in one
run against 7.6 and 3.1 s in the other. AIPerf's GPU telemetry (on gaia, `*/aiperf/gpu_telemetry_export.jsonl`)
shows the GPU less busy in the slow run (SM 51 to 56% against 69 to 80%) at the same temperature (71 to 83 °C) and
with no power throttling: the GPU waited on something outside it, likely the CPU side (missed experts are computed
on the CPU). Not checked further.

My decision: each search trial runs part 2's three review sessions (3 first turns, 9 follow-ups) besides the warmup
and agent sessions, and confirmation runs 5 repeats per point instead of 3. Basis: two runs of the 3-session workload
agreed within 3 to 6% on follow-up output (15:44 and 16:30 entries), single requests within 50%. Estimated trial
time with thinking on: about 13 min, so about 9 h per engine for 40 trials.

Open: the 14:56 rule's tolerance is the range of the confirmation repeats, and the expected range of normal noise is
about 1.7 standard deviations for 3 repeats and 2.3 for 5, so 5 repeats widen the "not slower" tolerance by about
40% for the same noise. Keep it, or define the tolerance from the standard deviation, before any confirmation run.

### 2026-12-09 16:41: part 3 heat protocol, lighter (before any search run)

More requests per trial average random noise, not heat: a hot laptop slows every request the same way. What protects
the comparison is that heat hits both engines alike. My decision, replacing the heat measures of the 15:32 entry:

- The 90 s idle between tests stays (it keeps test windows apart, `AGENTS.md`).
- Before search trial 0, the warmup session runs once and is discarded (about 2 min), instead of a full discarded
  trial. A trial of about 13 min heats the laptop within its first minutes.
- Confirmation alternates the engines (Basalt, Strata, Basalt, ...), with each engine's points interleaved, so a
  drift in heat or room temperature falls on both. Start temperatures are recorded, not waited for. After the 90 s
  gap the probes started at 48 to 50 °C (16:30 entry), and MTP 3 at the run config moved 1.4% (first-turn TTFT) and
  2.8% (follow-up output) between a 64 °C start (15:44 entry) and a 49 °C start (16:30 entry).
- The cold and sustained final pair is optional, for the write-up only; the rule reads the confirmation means.

### 2026-12-09 16:45: correction, Qwen made one MTP update, and both engines draft from it

Hugging Face's file listing of `Qwen/Qwen4-35B-A3B` (API `tree/<revision>?recursive=1`, read 16:40): between
`849378c8db` (2026-12-04) and `e45bb9529f` (2026-12-07 12:22 UTC, "Update MTP weights (1207)") shards 31, 32 and 33
changed (LFS SHA-256 `9e8e75e7…` → `666d902c…`, `8b1e94ae…` → `38bdaf8a…`, `f0a4425c…` → `2d1211f2…`). The next
commit, `c93e56b887` (2026-12-08 06:25 UTC), has the same title but changed only `README.md`: every weight file is
the same as at `e45bb9529f`. I called it a second MTP update in the 2026-12-08 20:45 entry and in the header table;
both now say this.

Arm B's MTP drafter: the pack's card on Hugging Face (`jesdga/Qwen4-35B-A3B-Basalt`, commit `4fb875b2d5`, the one
gaia downloaded at 2026-12-09 11:29 per the download record) says it "carries Qwen's updated MTP weights of
2026-12-07", added in `9d50f2fabe` (2026-12-07 22:08 UTC). Strata's runtime is built from `e45bb9529f`. So both arms
draft from the same Qwen weights. They store them differently: Strata's MTP experts in Q8_0 (`mtp_pack.py --experts
q8_0`), Basalt's in Q2_0 (pack `meta.mtp.expert_format`), which can change acceptance. Basalt's default drafter on one
card is DFlash 2 (RadixArk); Strata's engine help lists `--draft dflash2` for Flash-Next only, so arm S drafts with
MTP or the suffix drafter.

### 2026-12-09 16:50: part 3 workload built; tune.py records what each engine ran with

Workload, built on gaia: `build_review_sessions.py --mode agent --repo ~/src/llama.cpp --rev 279ba5e94 --gguf
<UD-IQ2_XS shard 1> --think-budget --cap-scale 2 --out agent-sessions-think-budget.jsonl` (SHA-256
`d1811e229d80b66d…`; built twice, same bytes). Two builder changes before it:

- The agent session's size estimate counted 80% of each output cap as history. With thinking on, past reasoning is
  dropped from the history, so only the answer goes back: the estimate now adds the cap less the thinking budget
  (`history_growth()`).
- The file holds part 2's three measured review sessions (decided at 16:39), not only the second.

The builder's printout: warmup session 4 turns, 39,312 tokens; agent session 28 turns, 189,355 tokens of its own
text, final context about 202,535 tokens; review first turns 54,069, 53,072 and 55,486 tokens; AIPerf `--warmup 4
--requests 44` (corrected 18:20: the builder printed 40, which misses AIPerf replaying the warmup session). Counted with the same vocabulary, 8 agent turns (turns 19 to 26) start with 150k to 200k tokens of
context: the agent-decode constraint reads those. The real context depends on how long each answer is, so each trial
records it (`agent_isl_max`). Part 2's two review files (`review-sessions.jsonl`, `review-sessions-think-budget.jsonl`)
rebuild byte for byte with the changed builder.

`tune.py`:

- `read_turn_metrics()` keeps the agent session out of the review figures, adds each review session's first-turn TTFT
  and follow-up output, and `agent_decode_p50`, the median decode of the agent turns in `AGENT_WINDOW`. On all 120
  multi-turn trials on gaia every existing figure comes out unchanged; the window was checked on synthetic records.
- `engine_used()` reads from the start log what the engine actually ran with, stored in `trials.jsonl`. On the probe
  logs: `fit-off` 2,005 slots and chunk 4096; `cache1428-off` and `fit-mtp3` 1,428 slots and chunk 2048;
  `cache2300-off` 2,241 slots; KV 16,384 cells in VRAM for all. On the Basalt smoke run: 2,027 slots and ceiling
  248,832 (`basalt-config`), 1,945 and 233,472 (`basalt-mtp4`).
- `tune.py` now copies its slice of Strata's own log into the trial's `engine.log` itself (checked against the log
  tail).
- `--min-ceiling N`: a Basalt start whose KV ceiling is below N runs no workload and is marked `ceiling_violation`
  (decision 8a). The two smoke-run ceilings are both above 202,535.
- Strata's `--kv-resident` is now passed through, for the search space.

The ceiling check and the `--kv-resident` pass-through are unproven until a run on gaia.

### 2026-12-09 16:59: part 3 search objectives (decision 6, before any search run)

The owner keeps two objectives, as proposed: first-turn TTFT of the review sessions (down) and follow-up output tok/s
(up), the two metrics of the decision rule. Agent decode at 150k to 200k stays a constraint (decision 7), not a third
objective.

`tune.py search --part3` implements it:

- the same two objectives as part 2's `--pareto`, with `qnehvi_candidates_func` passed to the BoTorch sampler (07:20
  entry);
- two constraints, each feasible at 0 or below: the longest review follow-up TTFT against `--followup-ttft-max` (5 s,
  as in part 2; the agent session's turns are not in it), and agent decode against the start trial's (trial 0),
  feasible when at most `--agent-drop-max` (5%) lower;
- a failed trial (load failure, out of memory, `ceiling_violation`, or no agent turn in the window) is marked
  infeasible on both constraints, and its two objective values are the median of the trials that ran, so it no longer
  puts a cliff into the model (07:20 entry); it is tagged `failed` and never enters the front;
- if the start trial fails, the search stops, since the agent constraint has no reference.

Checked on gaia's Optuna and BoTorch with a stand-in for `evaluate()` (no engine run): the start trial's agent
constraint is -0.05, trials made 17% and 26% slower on agent decode come out infeasible, a ceiling failure gets the
median values and constraints of 1, and the guided trials then move away from the slow region; a failing start trial
stops the search with its reason. `--pareto` without `--part3` gives part 2's values and single constraint as before.
The search spaces and start settings are not written yet.

### 2026-12-09 17:02: arm S, how much KV Strata can keep on the card (prediction)

The search space needs the top of Strata's `--kv-resident` (KV cells kept in VRAM; the rest streams from pinned
RAM). Load check only, no workload: `scripts/p3-strata-kvload.sh` starts Strata on arm S at 262,144 context with
`tune.py --load-only` (new: start, record `engine_used` and the VRAM after load, stop), expert cache on auto, at
`--kv-resident` 32,768, 65,536, 131,072, 196,608 and 262,144 with MTP off, then 65,536 to 262,144 with MTP 3,
stopping at the first value that fails. `basalt.service` is stopped during the check.

From the probe logs (16:30 entry): all 262,144 cells take 2.58 GiB, so 16,384 cells take about 161 MiB, and one
expert slot takes 1.62 MiB (2,005 slots in 3.18 GiB). Prediction: each extra 16,384 cells costs about 100 expert
slots on auto. MTP off: about 1,900, 1,700, 1,300, 900 and 500 slots; MTP 3 (1,428 at 16,384): about 1,130, 730,
330 slots, and 262,144 fails or drops to almost no expert cache. The prompt chunk halves to 2048 once the slots fall
under about 1,430 (16:30 entry). A start that loads may still run out of memory under a long prompt; this check does
not test that.

### 2026-12-09 17:08: arm S, how much KV Strata can keep on the card (results)

`data/p3-kvload-strata-iq4`, 17:02 to 17:06, load only, about 9 s per start, GPU at 41 to 45 °C. Every start loaded;
VRAM after load 7,135 to 7,141 MiB in all of them (Strata sizes its expert cache to what is left).

| `--kv-resident` | MTP off: expert slots, prompt chunk | MTP 3: expert slots, prompt chunk |
|---|---|---|
| 16,384 (probes, 16:30) | 2,005, 4096 | 1,428, 2048 |
| 32,768 | 1,903, 4096 | |
| 65,536 | 1,699, 4096 | 1,122, 2048 |
| 131,072 | 1,292, 2048 | 715, 1024 |
| 196,608 | 883, 2048 | 883, 2048: **MTP dropped** |
| 262,144 (all of it, nothing streamed) | 487, 1024 | 487, 1024: **MTP dropped** |

The slot counts match the prediction (about 100 slots per 16,384 cells) within 2%. The prediction missed one thing:
asked for MTP 3 at 196,608 or more cells, Strata does not fail, it starts without the draft layer and says so in one
log line ("short of GPU memory ... this start runs without the draft layer"; it needs about 2.92 GiB free for the
draft layer, head and a working cache). Those two starts ran a different setting than asked.

Changes, from this:

- `engine_used()` records `mtp_dropped` from that line; `sync_runs.sh` keeps it in `expert-cache-stats.csv.gz`. No
  earlier part 3 run has it (checked every `engine.log` and `server.log` of `p3-*` on gaia).
- `tune.py search --part3` counts a trial where Strata dropped the draft layer as failed (checked with the stand-in
  `evaluate()`: a dropped-MTP trial with a fake 999 tok/s comes out infeasible with the median values).
- `tune.py --load-only`, used here: start, record, stop, no workload.

For the search space: `--kv-resident` can range from 16,384 to 262,144 without a load failure. With MTP on, the top
that keeps the draft layer is between 131,072 and 196,608. The prompt chunk halves as the expert cache shrinks, so
large values trade expert slots and prompt chunk for KV on the card. Whether that pays at 150k to 200k of context is
what the search measures; this check only bounds the range.

### 2026-12-09 17:13: part 3 search spaces; Basalt's answer-changing settings stay out (owner)

The owner keeps out of Basalt's search every setting that changes the answers: reasoning effort, `answer-room`,
`thinking-max-codeblocks` and the KV format (`kv nvfp4`). Without a quality measure the search would favour whatever
thinks or answers less. The equal-work check before calibration may still fix `answer-room` and
`thinking-max-codeblocks` for the whole part, the same on every trial.

`suggest_part3()` in `tune.py` (part 2's `suggest_part2()` is left as it ran):

- Strata, 6 variables: `--expert-cache` 1,000 to 2,300 (a count; Strata clamps it to what fits and `engine_used`
  records what it ran), prompt chunk 1024 to 8192, CPU pool workers 0 (engine default) to 20, suffix drafter on or
  off, MTP 0, 2, 3 or 4, `--kv-resident` 16,384 to 262,144 in steps of 16,384 (17:08 entry). Start settings: the run
  config (2,005 experts, chunk 4096, MTP off, 16,384 KV cells), then MTP 3 at 1,671 experts.
- Basalt, 9 variables: pool workers 4 to 23, `adapt-every` 1 to 8, `adapt-swaps` 12 to 256, `adapt-decay` 0.6 to
  0.95, `prefill-cpu-share` 0 to 1, drafter none / dflash2 / mtp with `spec` 2 to 8 (0 when none), `kv-resident`
  20,480 (Basalt's minimum) to 262,144 where the top means Basalt's 0 (all of it on the card),
  `vram-reserve-mib` 300 to 1,000. Fixed by its config: int8 KV, `ple-io ram`, vision dynamic. Start setting: the
  running config with its defaults given explicitly (15 workers, adapt 1 / 96 / 0.85, CPU share 0.6, dflash2 spec 8,
  reserve 700).

Basalt's documentation marks the adaptive and prompt flags "Flash-Next only", and states that Flash-Next names the
`qwen4exp` engine, which also runs Qwen4-35B-A3B (`docs/configuration/index.md`); its smoke-run logs show the adaptive
tier at work on this model. The CPU share changes the prompt's arithmetic slightly (Basalt's precision page for
Flash-Next: share 0 against 1, perplexity 2.3046 and 2.3068, a paired difference of +0.0025 whose interval
includes 0); it stays in the
search, like Strata's prompt CPU share, which is on by default and not searched.

Checked on gaia with a stand-in `evaluate()` that builds the real engine command for each proposed setting: the start
settings come first and give the expected flags (Strata's profile and Basalt's command line), drafter none gives
`--spec 0` and no `--drafter`, and Basalt's top KV value gives `--kv-resident 0`. Not checked: whether Basalt loads
at every `kv-resident` value between 20,480 and 258,048; a start that fails counts as a failed trial.

### 2026-12-09 17:16: part 3 calibration and equal-work check (prediction)

`scripts/p3-calibration.sh`, run `p3-calibration`, thinking on (effort high), Qwen sampling, budgeted thinking,
90 s idle between tests, `basalt.service` stopped for the whole job. About 65 min (part 2's budgeted trials took
4.6 min, a part 3 trial is estimated at 13).

1. Calibration, interleaved, 3 times: Strata at part 2's best setting (`--expert-cache 3100 --prefill 8192
   --pool-workers 4`, MTP off) on part 2's budgeted review sessions at 131,072 context, on IQ2_XS as it ran in part 2,
   then on IQ4_XS with the same flags.
2. Equal-work check: one full part 3 trial per engine at its start setting (`PART3_SEEDS`), on
   `agent-sessions-think-budget.jsonl` at 262,144 (Basalt with `--min-ceiling 202535`). The plan asked for one review
   session per engine; a full trial gives the same per-turn reasoning and answer counts on the three review sessions,
   and also the real trial time, a first agent decode figure, and the first real use of `--min-ceiling` and of
   Strata's `--kv-resident` pass-through.

Predictions:

- IQ2_XS at part 2's best: first-turn TTFT 15.2 to 15.8 s and follow-up output 96 to 102 tok/s, part 2's
  15.49 s and 98.9 tok/s within about 3% (the rig has not drifted).
- IQ4_XS with the same flags: Strata clamps 3,100 experts to about 2,240 (`engine_used`), and may halve the 8192
  chunk. First-turn TTFT 15.5 to 18 s (IQ4_XS read 15.8 s at 262,144 with chunk 4096, 16:30 entry); follow-up output
  70 to 80 tok/s (78 to 83 at 262,144 thinking off, less about 6% for thinking on as in part 2).
- Basalt's ceiling is 248,832 as in the smoke run, so `--min-ceiling` lets the workload run. Basalt honours the
  per-turn `reasoning_budget_tokens`: its review turns end at their caps with about the same reasoning and answer
  tokens per turn as Strata's (within 10%). If it ignores the budget, its turns end at the cap inside the thinking and
  the follow-ups carry less history; that is the case the check exists to catch.
- Review sessions at the start settings: Basalt first-turn TTFT 6 to 8 s, follow-up output 115 to 135 tok/s (smoke
  run 6.2 s and 132 tok/s thinking off); Strata 15.5 to 17 s and 72 to 82 tok/s.
- Agent decode at 150k to 200k: Strata keeps 16,384 of the cells on the card and streams the rest, so 50 to 70
  tok/s; Basalt keeps all of them, 90 to 120 tok/s. Low confidence on both: no run has decoded past 60k yet.
- Trial time 10 to 16 min per engine.

### 2026-12-09 18:20: part 3 calibration and equal-work check (results)

`data/p3-calibration`, 17:17 to 18:16, GPU at 40 to 52 °C at each start, nothing else on the GPU (13 MiB in use
before every start). Every trial ran.

**Calibration** (Strata, part 2's best flags, part 2's budgeted review sessions at 131,072):

| Trial | Expert slots, prompt chunk (`engine_used`) | First-turn TTFT | Follow-up output tok/s |
|---|---|---|---|
| IQ2_XS 1, 2, 3 | 2,884 / 3,000 / 2,864; 4096 / 8192 / 4096 | 15.94 / 15.28 / 16.13 s | 98.4 / 94.3 / 97.2 |
| IQ2_XS mean, against part 2 (04:35 entry) | | 15.78 s against 15.49 (+1.9%) | 96.6 against 98.9 (-2.3%) |
| IQ4_XS 1, 2, 3 | 2,284 / 2,281 / 2,284; 8192 | 14.14 / 14.31 / 14.35 s | 83.7 / 88.9 / 85.2 |
| IQ4_XS mean | | 14.27 s | 85.9 |

Readings:

1. The rig has not drifted beyond about 2 to 3%: IQ2_XS lands within 2% of part 2 on first-turn TTFT and 2.3% on
   follow-up output. Two of the three first-turn values are above the predicted 15.2 to 15.8 s.
2. Same flags, same engine build (0.1.77), same empty card, yet not the same start. In part 2 Strata loaded 3,066 to
   3,093 of the 3,100 asked slots with the 8192 chunk, and warned that only 237 MiB stayed free (Strata's own log,
   05:21 and 05:33 starts). Today it loaded 2,864 to 3,000 and halved the chunk in two of three starts, leaving
   423 MiB free. I have not found why. Part 2's figures stand as measured, but "part 2's best setting" was not one
   fixed engine state, and from part 3 on `engine_used` records it per trial.
3. IQ4_XS was faster than predicted on both metrics: 14.27 s first turn (predicted 15.5 to 18) and 85.9 tok/s
   follow-up (predicted 70 to 80). Against IQ2_XS at the same flags: first turn 10% shorter, follow-up output 11%
   lower. Its 2,284 slots kept the 8192 chunk in every start, which IQ2_XS lost in two of three; a likely reason
   for the shorter first turn, not tested.

**Equal-work check**, one part 3 trial per engine at its start setting. Two faults of the trial itself, both fixed
after the run:

- AIPerf runs the warmup session in its warmup phase and then again in the profiling phase (order in both trials:
  the three review sessions, the warmup session, the agent session). With `--requests 40` the profiling phase
  stopped after 24 of the 28 agent turns, at 167,696 (Basalt) and 182,458 (Strata) tokens of context.
  `build_review_sessions.py` now prints `--requests 44` (every turn of the file), and `read_turn_metrics()` leaves
  the warmup session out (`AGENT_WARMUP_SESSION`). Counted in, it had pulled the review follow-up output to 106.0
  (Basalt) and 78.6 (Strata), and the follow-up TTFT limit's reading to 1.65 and 4.47 s. The figures below are
  recomputed without it; the calibration trials have no warmup session and do not change.
- The agent decode window therefore holds 4 (Basalt) and 6 (Strata) turns, not 8.

| Start setting, 262,144 | First-turn TTFT | Follow-up output | Follow-up TTFT max | Agent decode 150k to 200k | Trial time |
|---|---|---|---|---|---|
| Basalt (running config; ceiling 248,832, 2,027 slots) | 6.36 s | 108.9 tok/s | 0.39 s | 107.2 tok/s (4 turns) | 6.6 min |
| Strata (2,005 slots, chunk 4096, 16,384 KV cells) | 15.92 s | 85.9 tok/s | 0.78 s | 121.1 tok/s (6 turns) | 11.7 min |

Review sessions: equal work. Every turn on both engines wrote exactly its cap (2048, 1536, 1536, 768). Basalt reads
the per-turn `reasoning_budget_tokens`: its first turns thought 1,536 tokens, the budget, against Strata's 1,553;
on 2 of 6 follow-ups it thought less (900 and 932 against 1,041), so it answered a little more. Each follow-up's
prompt grew within 160 tokens of Strata's.

Agent session: **not equal work.** Strata wrote to the cap on 22 of 24 agent turns (26,253 tokens, 3,221 of them
reasoning); Basalt on 5 (15,216 tokens, 7,011 reasoning; its log says `end=stop` on the others). The two arms run
different model files (abliterated IQ4_XS, official NVFP4), and the reviews' caps were too small to show the
difference. From agent turn 17 on, Strata's suffix drafter accepted 300 to 650 drafted tokens a turn (Strata's log:
for example 543 of 793 drafts accepted on a 986-token answer at 159,242 tokens of context): its answers repeat long
stretches of text already in the conversation, and those turns decode at 120 to 144 tok/s against 82 to 90 on the
turns without. So Strata's 121.1 tok/s agent decode measures copying, and its context grows faster (163,198 against
150,276 tokens at turn 20).

Against the predictions: Basalt's first turn (6 to 8 s), Strata's first turn (15.5 to 17 s) and Basalt's agent
decode (90 to 120) held; Basalt's follow-up output (predicted 115 to 135) came lower, Strata's (72 to 82) higher,
Strata's agent decode (50 to 70) far higher for the reason above, and Basalt's trial was shorter than 10 min.
`--min-ceiling` let Basalt's start run (ceiling 248,832); Strata's 16,384 KV cells reached the engine.

### 2026-12-09 18:51: part 3 agent session with a fixed history (owner)

The owner chose to make both engines read the same agent conversation (18:20 entry: Strata wrote to the cap and
copied earlier text, so the agent decode compared different work). Only the last answer of each turn is the engine's
own; the earlier answers are written in the file.

`build_review_sessions.py --mode agent` now writes two files, on gaia, same flags as 16:50 plus
`--out p3-sessions.jsonl --agent-out p3-agent.jsonl`:

- `p3-sessions.jsonl` (SHA-256 `6371c0ac…`): the warmup session and the three review sessions, byte for byte the
  sessions that ran at 17:55 and 18:03 (checked). AIPerf `--warmup 4 --requests 16`.
- `p3-agent.jsonl` (SHA-256 `c2757a1f…`, AIPerf `mooncake_trace`): 28 rows, one per turn, each with every earlier
  message. The user turns, output caps and thinking budgets are those of the 16:50 agent session (checked); each
  earlier answer is "Draft of the change, from what I have read so far:" with an excerpt of a real llama.cpp patch to
  `tools/server` or `common` (commits 41 to 440 back from `279ba5e94`, none of them a tool result), then the call
  that fetches the next tool result, sized to the turn's answer room as the builder's estimate assumed. Prompt text
  per turn, counted with the model's vocabulary: 11,127 tokens at turn 1 to 204,993 at turn 28; 9 turns (19 to 27)
  start between 150k and 200k; the last prompt plus its cap is 206,093 tokens, under Basalt's 248,832 ceiling.

`tune.py --agent-dataset p3-agent.jsonl` runs the agent file as a second AIPerf pass on the same server start, after
the review pass, without a warmup phase (AIPerf refuses 0). `read_agent_metrics()` reads the agent pass;
`profiling_records()` is the record reader both functions share. Re-read on every multi-turn trial in `data/`
(111 trials before today): the review figures are unchanged, and today's two part 3 trials give the 18:20 values.
`sync_runs.sh` copies the agent pass as `requests-<tag>-agent.jsonl.gz`.

Checked with AIPerf against a stand-in HTTP server on gaia (no engine, no GPU): the review pass sent all 16 turns;
the agent pass sent 28 requests, turn k with 2k-1 messages of history and the user turn, its own cap
(`max_completion_tokens`), `reasoning_budget_tokens`, Qwen sampling and seed 42, recorded under conversation `agent`,
turn 0 to 27. Not checked on an engine yet.

What changes for the measurement: the agent context no longer depends on what the engine wrote before, so it grows
the same on both engines, and Strata can no longer copy its own earlier answers. It can still copy from the tool
results, as any agent's answer can; that stays part of what is measured. The prompt cache: each turn's prompt extends
the previous one, so the server reuses the previous prompt and reads the written answer and the new tool result,
as it read the real answer and the tool result before.

### 2026-12-09 19:16: part 3 trials with the fixed agent history (prediction)

`scripts/p3-agent-check.sh`, run `p3-agent-check`: one trial per engine at its start setting, as at 17:55 and
18:03, on `p3-sessions.jsonl` (`--warmup 4 --requests 16`) and `p3-agent.jsonl` (`--agent-dataset`), thinking
high, Qwen sampling, 90 s idle between, Basalt with `--min-ceiling 207000`. Code at `6966808`.

Predictions:

- Both trials run every turn: 16 review-pass requests (12 measured) and 28 agent requests.
- The review figures repeat 17:55 and 18:03 within about 5%: Basalt 6.4 s first turn and about 109 tok/s
  follow-up output, Strata 15.9 s and about 86 tok/s.
- The agent prompts are the same size on both engines turn by turn, within 1% (same vocabulary, each engine's own
  chat template), from about 11k to about 205k tokens; 9 turns in the 150k to 200k window.
- Each engine still writes its own last answer: Strata's answers stay longer than Basalt's (the 18:20 entry suggests
  the model files differ in this), but without its own earlier answers in the history, Strata's suffix drafter
  accepts far fewer tokens than the 300 to 650 per turn seen at 18:20.
- Agent decode at 150k to 200k: Strata 80 to 95 tok/s (its turns without copying ran 82 to 90 at 18:20), Basalt
  100 to 115.
- Trial time about 8 min (Basalt) and 13 min (Strata).

### 2026-12-09 19:38: part 3 trials with the fixed agent history (results)

`data/p3-agent-check`, 19:17 to 19:37, GPU at 39 °C (Basalt) and 50 °C (Strata) at the start. Both trials ran
every turn: 16 review-pass requests (12 measured) and 28 agent requests.

| Start setting, 262,144 | First-turn TTFT | Follow-up output | Follow-up TTFT max | Agent decode 150k to 200k (9 turns) | Agent output, reasoning tokens | Trial time |
|---|---|---|---|---|---|---|
| Basalt | 6.20 s | 108.3 tok/s | 0.37 s | 97.8 tok/s | 15,557, 3,363 | 6.8 min |
| Strata | 16.42 s | 87.7 tok/s | 0.70 s | 77.4 tok/s | 16,376, 2,551 | 10.4 min |

Readings:

1. The agent session is now the same work on both engines. The prompt of every agent turn had the same size on
   both, to the token (11,156 to 205,386), so the 150k to 200k window holds the same 9 turns. Strata wrote 5% more
   output in all; each engine hit the cap on 5 (Basalt) and 6 (Strata) of 28 turns, against 5 and 22 with live
   history (18:20 entry).
2. Strata still copies on some turns, now from the tool results: its suffix drafter accepted 486 to 522 tokens on 3
   agent answers and under 200 on the others. Those turns are not in a pattern that grows with the session as at
   18:20. Basalt drafts with DFlash 2 and its per-turn decode spreads as widely (79 to 171 tok/s over the session).
3. The review figures repeat 17:55 and 18:03: Basalt 6.20 s against 6.36 and 108.3 against 108.9 tok/s; Strata
   16.42 s against 15.92 (+3%) and 87.7 against 85.9 tok/s.
4. At the start settings, before any tuning: Basalt's first turn is 62% shorter, its follow-up output 23% higher and
   its agent decode 26% higher than Strata's. This is not the rule's decision, which reads the confirmation means of
   each engine's chosen setting.
5. Trial time 6.8 and 10.4 min: a 40-trial search takes about 6 h on Basalt and 8 h on Strata, with the 90 s gaps.

Against the predictions: every turn ran, the prompts matched (exactly, not within 1%), and the review figures held.
Agent decode came a little under both ranges (97.8 for 100 to 115, 77.4 for 80 to 95). Strata's answers were not
clearly longer than Basalt's (5% more in total), and trials were shorter than predicted.

### 2026-12-09 20:05: part 3 search (prediction)

`scripts/p3-search.sh`: Basalt, then Strata, each `tune.py search --part3 --seed-trial --budget 40 --seed 0
--idle-s 90` on `p3-sessions.jsonl` and `p3-agent.jsonl` at 262,144 (thinking high, Qwen sampling), runs
`p3-search-basalt` and `p3-search-strata`. Before each search, the warmup session once at the engine's start setting
(runs `p3-heat-<engine>`, discarded; decision 11). Trials: Basalt its start setting, 12 Sobol points, 27 guided
(`--startup 13`); Strata its two start settings (MTP off, then MTP 3 at 1,671 experts), 12 Sobol points, 26 guided
(`--startup 14`). `basalt.service` stays stopped for the whole job. About 6 h (Basalt) and 8 h (Strata) from the
19:38 trial times. Code: `tune.py` adds `--idle-s` (the 90 s gap between trials, which the search did not have).

Predictions:

- Basalt: its running config is already its engine's defaults, which `basalt-probe` sets per machine, so the search
  gains little: the best follow-up output 110 to 125 tok/s (start 108.3) and first-turn TTFT 5.5 to 6.5 s (start
  6.2). The MTP drafter does not beat DFlash 2 on follow-ups. Some `kv-resident` and `vram-reserve-mib` corners fail
  to load or fail the ceiling; 0 to 6 failed trials.
- Strata: MTP 3 raises follow-up output to 105 to 120 tok/s (the probes gave 112 to 115 thinking off) at a first-turn
  cost of 0 to 1 s when the expert cache keeps the 4096 chunk (1,671 experts) and about 9 s when it does not (1,428);
  the front runs from the MTP-off start (16.4 s, 88 tok/s) to an MTP setting near 17 s and 110 tok/s. Large
  `--kv-resident` values lose on the review metrics (fewer experts, smaller chunk); whether they win agent decode is
  open. Trials asking MTP with 196,608 or more KV cells fail (MTP dropped, 17:08 entry).
- Agent decode constraint: a few Strata trials fall more than 5% under the start's 77 tok/s (fewer experts); on
  Basalt the constraint binds rarely.
- Single-trial noise: up to about 5% between neighbours on follow-up output (16:39 entry), so the front's ranking
  is provisional until the 5-repeat confirmation.

### 2026-12-09 21:54: part 3 search stopped after 22 Basalt trials, restarted

Run `p3-search-basalt` (stopped at trial 22 of 40, by hand). Two faults, the second one worse:

- Agent decode is too noisy for a 5% limit. The start setting read 108.5 tok/s in trial 0 against 97.8 in
  `p3-agent-check` (19:38 entry), the same setting and the same prompts: 11% apart on the median of 9 turns. Pooled
  over the same turns (their tokens over their decode time, as `followup_out_tps` pools), the two read 113.5 and
  108.4, 5% apart.
- 13 of the 22 trials ran no workload. With `--kv-resident` below 262,144, Basalt keeps a fixed 262,144-token slot
  (rest of the KV in pinned RAM) and its start log prints `slots=1x262144`, not `ceiling=`; `engine_used()` found no
  ceiling and `--min-ceiling` rejected the start ("KV ceiling None"). All 12 Sobol points and guided trial 17 were
  lost this way, so the search learned only that `kv-resident` below "all" fails.
  One real failure besides: trial 18 (237,568 cells in VRAM, 700 MiB reserve) ran out of VRAM capturing the verify
  windows.

The 7 trials that ran with DFlash 2 or no drafter (`data/p3-search-basalt`), agent decode median / pooled, follow-up
output: start 108.5 / 113.5, 110.3; no drafter 66.6 / 66.2, 78.3; five DFlash 2 neighbours 88.0 to 99.0 / 90.1 to
103.2, 106.0 to 110.5.

Changes (owner's go-ahead, 21:50), proven on the stopped run's logs and requests and on a fake search:

- `engine_used()` also reads the ceiling from `slots=1x<n>` (t001 and t018 now read 262,144); `sync_runs.sh` keeps
  that line.
- `read_agent_metrics()` gives `agent_decode_tps`, pooled, in place of the median `agent_decode_p50` (the field in
  the trials files of runs up to `p3-search-basalt`).
- `--agent-drop-max` defaults to 10%, wider than decision 7's 5% because one trial's figure varies by about 5%. The
  final pick keeps 5%, read on the 5-repeat confirmation averages.

Open risk: the limit is relative to trial 0's single reading. Against 113.5, the DFlash 2 neighbours above fail even
at 10%; against 108.4 most pass.

Restart: `scripts/p3-search.sh` as in the 20:05 entry, Basalt into `p3-search-basalt-r2` (heat run
`p3-heat-basalt-r2`), Strata into `p3-search-strata`. Predictions of the 20:05 entry stand, with Basalt's failed
trials now from VRAM only (0 to 6) and the agent constraint binding on a few Basalt trials too.

### 2026-12-09 22:13: part 3 search rerun, first two trials

Run `p3-search-basalt-r2`, on gaia, trials 0 and 1 (read from its `trials.jsonl` there):

- Trial 1 (MTP, `--kv-resident` 114,688, 1,051 experts) reads the ceiling at 262,144 and runs the workload: the
  21:54 fix works on the engine. First-turn TTFT 11.65 s, follow-up output 107.3 tok/s, agent decode 109.1 tok/s.
- Trial 0, the start setting, reads agent decode 94.6 tok/s pooled, against 108.4 (`p3-agent-check`) and 113.5
  (`p3-search-basalt` trial 0): three readings of one setting span 19%, so pooling did not make one trial's figure
  steady. Follow-up output 105.5 against 108.3 and 110.3; first-turn TTFT 6.34 s against 6.20 and 6.25.
- The reference is now low: the 10% limit sits at 85.2 tok/s, so the constraint will reject little and the search
  may keep settings that are truly slower on the agent turns. The final pick still tests 5% on the 5-repeat
  averages, so a loose search constraint costs candidates at confirmation, not a wrong decision.

### 2026-12-10 04:22: part 3 search, Basalt result

Run `p3-search-basalt-r2` (2026-12-09 21:56 to 2026-12-10 04:17), 40 trials, 39 ran. The one failure, trial 37
(MTP, all KV on the card, 1,000 MiB reserve), had a KV ceiling of 201,728, under `--min-ceiling` 207,000. Every
setting with `--kv-resident` below "all" read a 262,144 ceiling and ran (21:54 fix).

Pareto front (the `PARETO` lines of `runs/p3-search.log` on gaia; follow-up output, first-turn TTFT, one trial each):

| Drafter | `kv-resident` | Reserve | Experts on card | Follow-up output | First-turn TTFT |
|---|---|---|---|---|---|
| DFlash 2 (start setting) | all | 700 MiB | 2,027 | 105.5 tok/s | 6.34 s |
| DFlash 2 | all | 300 MiB | 2,264 | 115.6 | 6.51 |
| DFlash 2 | all | 300 MiB | 2,264 | 117.1 | 6.55 |
| MTP, 8 drafts | all | 300 MiB | 2,174 | 133.0 | 6.87 |
| MTP, 8 drafts | all | 300 MiB | 2,174 | 136.3 | 6.87 |

The other pool, adaptive-swap and CPU-share settings differ between front points; full settings in
`data/p3-search-basalt-r2/trials.jsonl.gz`.

- The 17 trials with MTP, 8 drafts and the 300 MiB reserve: follow-up output 115.8 to 136.3 tok/s (median 129.4),
  first-turn TTFT 6.9 to 8.0 s (median 7.3), agent decode 104.1 to 154.0 (median 130.6). Holding most of the KV in
  RAM (`--kv-resident` 20,480) and holding it all on the card give the same follow-up output; all on the card
  answers the first turn about 0.4 s sooner (more experts on the card).
- The five DFlash 2 trials at 300 MiB: 110.9 to 117.1 tok/s. The smaller reserve alone buys about 10 tok/s over the
  start setting (more experts on the card); MTP buys about 15 more.
- Every front point sits at the space's 300 MiB floor for `--vram-reserve-mib`, so a smaller reserve may do better
  still; the search space did not test it.
- Start setting, third reading: 105.5 tok/s follow-up (108.3 and 110.3 before), so the front's gains are larger than
  one trial's noise, but 133.0 against 136.3 is not a difference.

Against the 20:05 prediction: wrong on the size (best 136.3, predicted 110 to 125) and on the drafter (MTP beats
DFlash 2 on follow-ups by about 15 tok/s, predicted not to). Right that the fastest first turn stays near the start
setting (6.34 s; predicted 5.5 to 6.5) and on the failure count (1; predicted 0 to 6). Basalt's per-machine defaults
from `basalt-probe` are not its best on this workload: they keep a 700 MiB reserve and DFlash 2.

Strata search started at 04:17 (heat run first), into `p3-search-strata`.

### 2026-12-10 12:29: part 3 search, Strata result

Run `p3-search-strata` (04:20 to 12:25), 40 trials, all loaded and ran; 4 count as failed because Strata dropped
the MTP draft layer (trials 3, 10, 12 and 13, `--kv-resident` 196,608 and above). Agent decode reference (trial 0)
89.1 tok/s, limit 80.2; two trials fell under it (5 and 6, 73.1 and 78.4).

Pareto front (the `PARETO` lines of `runs/p3-search.log` on gaia; one trial each):

| MTP drafts | `kv-resident` | Prompt chunk | Experts on card | Follow-up output | First-turn TTFT |
|---|---|---|---|---|---|
| off (start setting) | 16,384 | 4,096 | 2,005 asked | 88.6 tok/s | 16.72 s |
| 3 | 16,384 | 4,096 | 1,640 to 1,695 | 103.1 to 106.2 (4 points) | 16.95 to 17.19 |
| 4, suffix drafter off | 32,768 | 2,048 | 1,571 | 108.4 | 24.62 |

- 21 trials share one effective setting: MTP 3, `--kv-resident` 16,384, chunk 4,096, no CPU pool, suffix drafter
  on. They asked for 1,671 to 2,300 experts and Strata clamped every one to 1,640 to 1,695, so above about 1,700 the
  `--expert-cache` value changes nothing. Their spread is one trial's noise: follow-up output 99.0 to 106.2 tok/s
  (median 102.3), first-turn TTFT 16.95 to 17.39 s (median 17.18), agent decode 88.0 to 115.1 (median 102.3). The
  four MTP 3 front points are draws from that spread, not different settings.
- The 15 trials whose chunk was 2,048 (asked, or halved by Strata when the expert cache was 1,591 or fewer, as in
  trial 27) all answered the first turn in 24.2 to 26.0 s: the chunk, not the expert count, sets the first turn.
  The 108.4 tok/s point at 24.6 s is one reading; trial 8 with MTP 4 and the same KV read 94.0.

Against the 20:05 prediction: MTP 3 raised follow-up output to about 102 tok/s (predicted 105 to 120), for 0.5 s on
the first turn while the chunk stays at 4,096 (predicted 0 to 1 s) and about 8 s when it halves (predicted 9 s).
The front runs from the MTP-off start to MTP 3 near 17 s and 106 tok/s (predicted 17 s and 110). Right on large
`--kv-resident` values losing and on MTP dropping at 196,608 cells and above.

Both searches, best settings, one trial each: Basalt 136.3 tok/s at 6.87 s (MTP 8, 300 MiB reserve), Strata about
102 tok/s at 17.2 s (MTP 3). Basalt is ahead on both objectives by more than either engine's single-trial noise. The
decision still waits for the 5-repeat confirmation runs, and their "not slower" tolerance is the owner's to set.

### 2026-12-10 12:56: part 3 without confirmation runs (owner)

The owner dropped the 5-repeat confirmation runs and the "not slower" tolerance: the model runs for one person, one
request at a time, and the repeats would not change the pick. The article reports both searches instead, with the
median of the setting each search kept coming back to, and the spread of those trials as the noise.

`scripts/p3_analysis.py` reads `p3-search-basalt-r2` and `p3-search-strata`, applies the search's constraints, and
writes `figures/p3-pareto.png` (every trial, both fronts, the repeated setting's median). Repeated settings, all of
their trials feasible:

| Engine, setting | Trials | Follow-up output | First-turn TTFT | Agent decode, 150k to 200k | Review session |
|---|---|---|---|---|---|
| Basalt, MTP 8, 300 MiB reserve | 17 | 129.4 (115.8 to 136.3) | 7.29 s (6.87 to 8.00) | 130.6 (104.1 to 154.0) | 112.3 |
| Strata, MTP 3, `--kv-resident` 16,384, chunk 4,096 | 21 | 102.3 (99.0 to 106.2) | 17.18 s (16.95 to 17.39) | 102.3 (88.0 to 115.1) | 76.6 |

Against the 14:56 rule, with these medians in place of the confirmation means: Basalt's first turn is 0.42 of
Strata's (rule: at most 0.80), its follow-up output 1.26 times Strata's (rule: at least 1.25), and it is faster on
agent decode (1.28 times). Both conditions hold: the rule picks Basalt. The first-turn margin is wide enough that
the change from means to medians does not decide it. Speed only; quality, abliteration and the NVFP4 against IQ4_XS
rounding stay unmeasured.

### 2026-12-10 13:17: abliterated Basalt pack, prediction (owner)

The owner adopts Basalt at trial t036's setting (MTP 8, 300 MiB reserve) and wants it abliterated, with the same
quantization and vision kept. One last run compares the two packs at that setting.

Pack: `SC117/Qwen4-35B-A3B-abliterated-Basalt`, revision `7128ed3fd8`, file `Qwen4-35B-A3B-abliterated-NVFP4.basalt`
(34,384,266,513 bytes, sha256 `75c5399d...6edf` in its `SHA256SUMS.txt`). Its card says it is the official pack
(sha256 `09bc931b...07c0`, the one on gaia) with only the 78 residual-stream writers of layers 8 to 33 rewritten in
place: 52 int8 dense matrices and the NVFP4 `down_proj` of their routed experts. The rest is byte-identical,
including vision, MTP and DFlash 2, and the file size is unchanged. Same author as the part 3 Strata GGUF, so both
engines ran the same abliteration. The card's refusal and fidelity figures are the author's; not checked here. Not
used: converting SC117's GGUF with `convert.py --gguf`, which keeps IQ4 expert rounding and drops the MTP layer.

The owner also wants the final configuration to accept two requests at once, on one condition: the total KV cache
stays the same. Basalt's `--max-running 2` gives two slots that draw their cells from one shared KV pool, still sized
for one conversation of the whole `--max-context` (`basalt serve --help`); `--no-kv-pool` would give each slot its own
whole-context KV and is not used. The extra slot's state comes out of the expert cache's VRAM.

Run, `scripts/p3-final.sh`, into `runs/p3-final-basalt-abl`: one discarded heat run, then t036's setting in three
arms, three times each, rotating abliterated with `--max-running 2`, abliterated, official, 90 s idle between, the
part 3 review and agent workload at one request at a time. About 80 minutes. `tune.py --model` now takes a `.basalt`
path for `--backend basalt`, `tune.py run` takes `--max-running`, and `engine_used()` now records the slots, their KV
and state, and the KV pool size from the start log. All models on gaia now live in `~/llm-models` (Basalt packs in
`basalt/`, Strata's data in `strata/`), and the configs and services point there.

Prediction:
- Abliterated follow-up output 0 to 5% below the official arm's median: same bytes, same expert sizes, but the MTP
  drafter was trained on the official model's outputs and may accept a little less.
- First-turn TTFT within 0.3 s of the official arm: prefill does not depend on the weight values.
- Agent decode within 10% of the official arm (one trial varies by about 5%, 17 trials spanned 104 to 154).
- The official arm lands inside the search's range for t036's setting: follow-up 115.8 to 136.3.
- The `--max-running 2` arm keeps the KV the same as the one-slot arms: ceiling 262144 tokens and a 3.5 GiB KV pool
  in every start log. Its second slot costs about 0.06 GiB, so the expert cache drops by about 40 of 2174 slots.
- Its follow-up output stays within 3% of the abliterated one-slot arm, and its TTFT within 0.3 s.
- All nine trials run, none skipped by `--min-ceiling`.

### 2026-12-10 16:18: abliterated Basalt pack, result

`runs/p3-final-basalt-abl` ran from 14:06 to 15:17, 71 minutes, all nine trials and no skip. It started 18 minutes
late: the job that waited for the download matched its own ssh command line with `pgrep -f` and never went on until
that shell was killed. While it ran, the owner had the final setting written to `~/.config/basalt/basalt_config.json`
(t036's flags under `engine`, the abliterated pack with `max-running` 2). `tune.py` starts Basalt with a config file
of its own in the trial folder that copies the `engine` section of that file (`basalt_cmd()`), so the last round's
three trials copied the new section where the first six copied only `ple-io: ram`. The new section holds the same
`ple-io` and t036's other values, which the command line passes in every trial anyway, so all nine ran the same
setting (correction at 16:30), and every start log shows the pack and slots its arm asked for. The job's last line
restarts `basalt.service`; on gaia it was blanked in place before it ran, so the service stayed stopped until the
owner started it at 15:28.

Medians and ranges over three trials (`python3 scripts/p3_analysis.py`, final run section):

| Arm | Follow-up output tok/s | First-turn TTFT s | Agent decode tok/s | Session tok/s | Start log: slots, ceiling, KV pool, expert cache |
|---|---|---|---|---|---|
| abliterated, 2 slots | 130.0 (129.7 to 131.0) | 6.53 (6.22 to 6.63) | 115.5 (113.3 to 123.3) | 112.0 (111.0 to 114.2) | 2, 259,072, 3.4 GiB, 2,150 |
| abliterated, 1 slot | 134.7 (130.8 to 135.0) | 7.08 (6.92 to 7.13) | 121.7 (118.4 to 122.8) | 114.9 (113.4 to 116.5) | 1, 262,144, 3.5 GiB, 2,174 |
| official, 1 slot | 131.1 (129.3 to 131.2) | 7.02 (6.92 to 7.04) | 123.6 (118.3 to 124.7) | 114.0 (113.2 to 115.1) | 1, 262,144, 3.5 GiB, 2,174 |

Against the prediction:
- Abliterated follow-up 0 to 5% below official: wrong in direction, it is 2.7% above (134.7 against 131.1); two of
  its three trials beat every official trial. That is within the trials' noise: no measurable cost, either way.
- First-turn TTFT within 0.3 s of official: held, 7.08 against 7.02 s.
- Agent decode within 10% of official: held, 1.5% below (121.7 against 123.6).
- Official arm inside the search's range for t036 (115.8 to 136.3): held, 129.3 to 131.2.
- Two slots keep the KV the same: wrong. The ceiling drops from 262,144 to 259,072 tokens (3,072, 1.2%) and the pool
  from 3.5 to 3.4 GiB; the expert cache loses 24 slots, not 40. The agent session's 205,386-token prompt still
  fits. The owner's condition, the total KV stays the same, holds for VRAM only: with two slots Basalt moves the idle
  slot's conversation from VRAM to RAM when the other slot reads a prompt, five times per trial, 746 to 995 MiB each
  (`expert-cache-stats.csv.gz`), so RAM holds up to one more conversation (correction at 16:30).
- Two-slot follow-up within 3% and TTFT within 0.3 s of one slot: wrong on both. Follow-up 3.5% below (130.0
  against 134.7), agent decode 5.1% below (115.5 against 121.7), first-turn TTFT 0.55 s faster (6.53 against 7.08).
  Each of its nine sessions read its first prompt faster than the same session of the abliterated one-slot trial in
  the same round; against official, eight of nine. The two-slot arm always ran first in its round, and its first
  trial started coolest (GPU 46 C against 51 to 54 C, `host_before`). Its three trials also had the same output lengths
  (correction at 16:30), so these gaps rest on one or two samples. Cause not checked.
- All nine trials ran: held.

Reading: the abliterated pack runs as fast as the official one, so Basalt stays at t036's setting with it. With a
second slot, these trials ran 3 to 5% slower at decode and read the first prompt faster, but their output lengths repeat
across trials, so neither gap is a measured cost (correction at 16:30). The owner keeps two slots for daily use, where two
requests sometimes overlap. That overlap was not measured: every trial sent one request at a time.

### 2026-12-10 16:30: two-slot arm repeats its output lengths (correction)

A review of the 16:18 entry against `data/p3-final-basalt-abl/` found it went further than the data. Every number
re-derives (`read_turn_metrics()`, `read_agent_metrics()` on the request files, `python3 scripts/p3_analysis.py`);
the readings needed fixing, and the 16:18 entry now carries them.

- The two-slot arm gave the same output length on every request in its three review passes,
  with the same reasoning share, 0.6825, in each; two of its three agent passes also match. The
  one-slot arms differ from trial to trial, as expected at Qwen's sampling with seed 42 on every request. So the
  two-slot ranges understate the noise, and its gaps to the one-slot arm mix the cost of the slot with what the
  model happened to write. Why two slots make Basalt repeat the same sampling was not checked.
- The owner's condition at 13:17 is that the total KV stays the same; 16:18 restated it as "the same or less" and
  checked only VRAM. Two slots move an idle conversation's KV to RAM (five times per trial, 746 to 995 MiB), so it
  holds for VRAM, not for RAM. Whether that meets the condition is the owner's call.
- The two-slot prediction missed both bands (3% and 0.3 s) and is now marked wrong, not "just missed".
- "All nine sessions faster" now names its pairing: nine of nine against the abliterated one-slot arm, eight of nine
  against official. The two-slot arm always ran first in its round.
- "No trial read it" was false: each trial's config copies the `engine` section of `~/.config/basalt/basalt_config.json`
  (`basalt_cmd()` in `tune.py`). The first six trials copied `ple-io: ram` only; the last three copied t036's full
  section, which repeats the command-line values. The settings run were the same.
- The prompt-chunk sizes quoted at 16:18 came from gaia's logs, not from `data/`; dropped.
- The abliterated pack's +2.7% follow-up is within noise: no measurable cost, either way.

## Other published comparisons, and how this study moderates them

Read 2026-12-08 for the article (subsection "How do these results compare with other published benchmarks?").

**SOTAAZ, "Strata vs llama.cpp on the same Qwen3.8-Flash-Next file"**
(https://sotaaz.com/post/strata-qwen-flash-next-llamacpp-en, measured 2026-10-05). Qwen3.8-Flash-Next IQ2_XS (125B,
6B active), NVIDIA A100 80GB + EPYC 7742; condition B holds both engines to about 12 GiB of VRAM. Strata decode 62.9
vs llama.cpp 23.4 tok/s (2.7x), 29K prompt read 2,726 vs 275 tok/s (about 10x). No score difference (GSM8K,
HumanEval, COCO pointing); Strata defaults repeat byte for byte at temperature 0 on only 12 of 30 questions under the
12 GiB split (fixed by its reproducibility switches, at a decode cost). Their setup, and what this study says about it:

| Their setup | This study |
|---|---|
| llama.cpp `-ngl 99 --n-cpu-moe 42`, `-lm mmap`, default `-ub` | mmap + `-ub 512` is the slow configuration: pinned (`--load-mode none`) + `-ub 2048` halved TTFT (3.78 to 1.89 s), the MoE cache doubled decode |
| llama.cpp `d89651a` (2026-10-05) | the MoE cache was added in `d6cf9acb2` on 2026-10-07 (#29887); `git merge-base --is-ancestor` confirms `d89651a` lacks it. `--load-mode none` and `-ub` exist in `d89651a` (behavior there not checked) |
| Strata MTP drafting on (`--spec 4`), KV int8; llama.cpp no drafting, KV f16 | no MTP in either engine, KV int8 vs q8_0; Strata's suffix drafter adds 2 to 6% on these prompts |
| gap 2.7x decode, 7 to 10x prompt | out of the box 2.5 to 2.8x decode, about 3x TTFT; after tuning 17 to 30% decode, 1.35 to 1.65x TTFT |

Reading: same direction (Strata faster on a small VRAM budget); the size of their gap mostly reflects llama.cpp's
default offload. Quality and Strata repeatability were not tested here; their results on those stand.

**llama.cpp discussion 15180, "llama.cpp vs vllm performance comparison"** (Johannes Gaessler, 2025-08-08,
https://github.com/ggml-org/llama.cpp/discussions/15180). Dense Qwen 2.5 3B fully in VRAM, RTX 4090 clock limited to
1,350 MHz, 6 independent runs averaged per point. One request at a time: llama.cpp needed 93.6 to 100.2% of vLLM's
time per request; 16 parallel: 99.2 to 125.6%. Relevance: when the model fits in VRAM, llama.cpp's single-stream speed
matches a serving engine, so the gaps here come from experts in system RAM. A fixed clock would remove most of the
thermal effect of the final matrix; this study kept default clocks (as the laptop is used) and reports cold and
sustained runs. Locking the clock (`nvidia-smi -lgc`, needs root) is an option for part 2.

## Grafana and Nsight Systems: what each one shows

Written 2026-12-08 for the article (section "What does NVIDIA Nsight Systems show that Grafana does not?").
Grafana shows how much and when; Nsight Systems shows why. Grafana plots counters: the driver reports how busy the
GPU was and how many bytes crossed PCIe, Prometheus samples them every 15 s, Grafana draws the averages. Nsight
Systems records a timeline: every GPU kernel, every copy and every CUDA call from the CPU, each with start and end
times, so the gaps can be attributed.

| Question | Grafana, 15 s samples | Nsight Systems, one traced prompt | Source |
|---|---|---|---|
| Is the GPU busy? | a share of time per sample: 39% | 1.52 s kernels, 0.95 s copies, 1.26 s idle in a 3.78 s prompt | baseline Grafana capture; entry 11:10, `-ub 512` mmap arm |
| How fast is PCIe? | an average per sample: peaks around 9 GB/s | 23 to 27 GB/s while copying, 24 GB per prompt | entries 11:00 and 11:10 |
| Why is the GPU idle? | not visible | 1.89 s of host time inside `cudaMemcpyAsync`, staging pageable memory; `srcKind` labels each copy pageable or pinned | entry 11:10, `nsys_phases.py` |
| Do copies overlap kernels? | not visible | no: GPU busy = kernels + copies in every arm | entry 11:10, point 6 |
| What does a generated token wait for? | not visible | 10.6 ms GPU busy in a 25 ms token; the rest waits for CPU expert compute | entry 11:10, point 7; r2 rerun |
| Does heat slow the runs down? | yes: 80 runs over 2.5 h, throttle reasons included (`grafana-throttle-final-cold-vs-sustained.png`) | not practical: a trace covers a few requests | final matrix entry |

Grafana values come from the llama.cpp default-configuration baseline; trace values from one 4k prompt with
`--n-cpu-moe 25`, `-ub 512`, mmap. Practice: use Grafana to find where and when to look and to catch slow effects
(heat), then a trace to find what to change. Here the dashboard said "PCIe", the trace said "pageable memory", and
the fix was `--load-mode none`, not a faster bus.

## Grafana screenshots

Taken automatically with headless Chrome (`scripts/grafana_shots.py`, Playwright, a read-only Grafana token
passed as `$GRAFANA_TOKEN` and never written to the repo; Grafana has no image-renderer plugin). Each run's window comes
from its `trials.jsonl.gz`, plus one minute either side. Two dashboards: "NVIDIA GPU Metrics" (`grafana-gpu-<run>.png`)
and "Node Exporter - single host" for gaia (`grafana-node-<run>.png`). Gauges and stats show the value at the end of the window, so the pad is cut where a
neighbouring run starts or ends (otherwise a gauge shows the next run). I rearranged the GPU dashboard on
2026-12-08 (PCIe throughput and memory allocation in the top row); the script grows the browser to the dashboard's
full height so every row is drawn, and all runs were re-captured with the new layout. Rule: **one window per test,
the same on both dashboards.** The script computes it once per run, checks that Grafana kept `from`/`to` after loading, stamps it
on top of each image (Europe/Paris, the time zone of both machines and of the dashboards), and records it in
`figures/grafana-windows.json`.

| Run | Window |
|---|---|
| `smoke-q2-16k` | 07:39–07:41 |
| `smoke-q2-32k` | 08:10–08:12 |
| `phase1-4k` | 08:12:37–08:18:59 |
| `phase1-28k` | 08:18:59–08:27:56 |
| `search-botorch-4k` | 08:27:56–09:25:32 |
| `smoke-iq2-32k` | 10:25:55–10:29:40 |
| `smoke-parity-iq2-32k` | 10:30:53–10:33:34 |
| `base-strata-iq2-4k` | 10:32:36–10:36:16 |
| `base-llama-iq2-4k` | 10:36:16–10:41:32 |
| `base-strata-iq2-28k` | 10:41:32–10:44:44 |
| `base-llama-iq2-28k` | 10:44:44–10:52:02 |
| `pcie-iq2-4k` | 10:51:47–10:54:53 |
| `pcie-iq2-4k-nsys` | 10:54:53–10:57:21 |
| `strata-nodraft-iq2-4k` | 10:56:21–11:01:08 (the first minute is the end of the drafter check, also Strata) |
| `probe-moecache` | 13:29:14–13:31:30 |
| `moecache-job` (`moecache-iq2-4k` + `moecache-iq2-28k`) | 13:30:35–13:58:41; the 4k and 28k arms ran interleaved in one job, so they share one window |
| `moecache-iq2-4k-nsys` | 13:58:41–13:59:47 |
| `strata-nsys-iq2-4k` | 13:59:39–14:01:48 |
| `final-cold` | 15:53:47 to 17:20:58; 40 runs, GPU cooled to 50 C before each, so the gaps between runs are the cooldowns. Throttle history: only SW Power Cap blips |
| `final-sustained` | 17:21:53 to 18:21:56; 40 back-to-back runs after the heat-soak run. Throttle history shows SW Thermal Slowdown bars next to SW Power Cap: the visual for the thermal paragraph. The gauges show the end of the window (idle), not the run |

`figures/grafana-windows.json` has the exact millisecond values.

After each new run: `GRAFANA_TOKEN=… <venv>/bin/python scripts/grafana_shots.py <run>`. Interleaved runs: `<name>=<run>+<run>` captures them as one window.

## Figures for the article

Regenerate with `python3 scripts/make_figures.py` from this folder (reads `data/` and the local Prometheus).

| File | Shows | Status |
|---|---|---|
| `figures/search-progress.png` | each trial's score, best so far, the baseline band, failed loads, Sobol then GP phase | done |
| `figures/search-prompt-vs-decode.png` | per trial: time to first token against decode speed, colored by `-ub`; the 50 tok/s target line | done |
| `figures/search-noise.png` | repeated settings: the spread between runs is as large as the gain | done |
| `figures/telemetry-phase1-4k.png`, `-phase1-28k.png`, `-search-botorch-4k.png` | GPU utilization, VRAM, power, SM clock, PCIe host→GPU, CPU busy | done |
| `figures/grafana-gpu-<run>.png`, `grafana-node-<run>.png` | both Grafana dashboards during each run | done |
| `figures/tools-baseline.png` | both tools, own configuration: decode, TTFT, output tok/s at 4k and 28k, one dot per run, cache misses only; from the final matrix, cold runs | done |
| `figures/telemetry-base-*.png` | the four baselines' GPU and CPU telemetry | done |
| `figures/moe-cache.png` | llama.cpp cache arms at 4k: decode, TTFT, output tok/s, one dot per restart, against `--fit on` | done |
| `figures/tools-tuned.png` | llama.cpp `--fit on` and tuned (MoE cache) against Strata (drafter off and default), 4k and 28k; from the final matrix, cold runs filled, sustained runs hollow | done |
| `figures/thermal-cold-vs-sustained.png` | final matrix decode per run, cold start against sustained, every configuration and workload | done |
| `figures/grafana-throttle-final-cold-vs-sustained.png` | Grafana GPU dashboard, throttle-reasons panel cropped from the `final-cold` and `final-sustained` captures, stacked: cold shows only SW Power Cap, sustained adds SW Thermal Slowdown (crop of the 2,400 px captures, box x 23 to 1195, y 1221 to 1549) | done |
| `figures/nsight-llama-vs-strata.png` | prefill and one decoded token split into kernels / exposed copies / idle, llama.cpp tuned vs Strata (Nsight Systems) | done |
| `figures/pcie-breakdown.png` | llama.cpp prefill split into kernels / weight copies / GPU idle, and a decoded token split into GPU busy / waiting for the CPU (Nsight Systems) | done |
| `figures/p3-pareto.png` | part 3: both searches, follow-up output against first-turn TTFT, feasible and failed trials, fronts, the repeated setting's median; from `scripts/p3_analysis.py` | done |

Observation from the telemetry, to check with Nsight Systems: during the baseline, PCIe host→GPU traffic spikes to
about 9 GB/s while CPU load stays around 12% of 24 cores (4 threads). Hypothesis: for prompt batches llama.cpp copies
the CPU-held expert weights to the GPU and computes there, so prompt processing is bound by PCIe, and generation by the
CPU threads. If confirmed, that explains why `-ub 2048` (fewer, larger copies) halved the time to first token.
