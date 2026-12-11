#!/usr/bin/env python3
"""Tune llama-server flags with Bayesian optimization (BoTorch, through Optuna) and NVIDIA AIPerf as the benchmark.

AIPerf's own adaptive search tunes the *load* (concurrency, rate). This script tunes the *server*: each trial starts
llama-server with the proposed flags, waits for the model to load, runs one fixed AIPerf workload, stops the server
and returns a score. Same sampler family as AIPerf's planner (BoTorch GP after a Sobol start).

Subcommands:
  run       one configuration, flags given on the command line (optionally under Nsight Systems)
  baseline  the automatic fit (--fit on), repeated
  search    Bayesian (botorch) or random search over the flag space, same budget for both; --pareto searches two
            objectives at once (follow-up output tok/s up, first-turn TTFT down) with qLogEHVI, under a follow-up TTFT limit;
            --part3 adds the agent decode constraint and uses qNEHVI

Everything goes under --out: one directory per trial (server log, AIPerf artifacts), trials.jsonl, study.db.
"""
import argparse, contextlib, json, os, re, signal, subprocess, sys, time, urllib.request
from pathlib import Path

HOME = Path.home()
LLAMA = HOME / "src/llama.cpp/build/bin/llama-server"
MODELS = {"q2": HOME / "llm-models/Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00001-of-00002.gguf",
          "iq4": HOME / "llm-models/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf",
          "iq2": HOME / "llm-models/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf"}
MODEL = MODELS["q2"]
MODEL_KEY = "q2"
AIPERF = HOME / "src/llm-tuning/.venv/bin/aiperf"
NSYS = Path("/opt/nvidia/nsight-systems/2026.6.1/bin/nsys")
CTX = 32768           # fixed per experiment (--ctx), not a tuning parameter
N_LAYERS = 40         # block_count is 41, but blk.40 is the MTP (nextn) layer, unused by llama-server
N_CPUS = os.cpu_count() or 24
PORT = 8790           # not 8777, which belongs to llama-server.service
BACKEND = "llama"     # llama | strata | basalt (--backend)
STRATA = HOME / ".local/bin/strata"
STRATA_PROFILES = {"iq2": HOME / "src/strata/strata-qwen4-35b-a3b-custom-sc117-abliterated-ud-iq2-xs.json",
                   "iq4": HOME / "src/strata/strata-qwen4-35b-a3b-custom-sc117-abliterated-ud-iq4-xs.json"}
BASALT = HOME / "src/basalt/bin/basalt"
BASALT_CONFIG = HOME / ".config/basalt/basalt_config.json"
BASALT_PYTHON_BIN = HOME / "miniconda3/envs/basalt/bin"
BASALT_ENGINE_FLAGS = ("vram_reserve_mib", "expert_cache", "pool_workers", "adapt_every", "adapt_swaps", "adapt_decay",
                       "prefill_cpu_share", "drafter", "spec", "kv_resident", "ple_io", "ple_row_cache", "ple_inflight",
                       "max_running")
GPU_UNITS = ("basalt.service", "llama-server.service")
THINKING = "off"      # off | low | high | xhigh: the chat template's reasoning_effort, same on both engines (--thinking)
# greedy for the search (repeatable); qwen = Qwen4's generation_config.json (temperature 1.0, top_p 0.95, top_k 20),
# fixed seed, for the thinking-on confirmation (Qwen advises against greedy decoding with thinking)
SAMPLING = {"greedy": ["--extra-inputs", "temperature:0"],
            "qwen": ["--extra-inputs", "temperature:1.0", "--extra-inputs", "top_p:0.95", "--extra-inputs", "top_k:20",
                     "--extra-inputs", "seed:42"]}
MODEL_NAME = "qwen4"  # llama-server ignores it; Strata gets the model_name of its run config


def set_arg(args, flag, value):
    """Replace the value of `flag` in an engine argv, or append the pair."""
    args = list(args)
    if flag in args:
        args[args.index(flag) + 1] = str(value)
    else:
        args += [flag, str(value)]
    return args


def strata_cmd(p, fit, tdir):
    """Strata: a copy of setup's run config with the engine flags under test, served on our port."""
    global MODEL_NAME
    cfg = json.loads(STRATA_PROFILES[MODEL_KEY].read_text())
    MODEL_NAME = cfg.get("model_name", MODEL_NAME)
    if not fit:            # fit = Strata's own choice, the run config as setup wrote it
        flags = {"vram_reserve_mib": "--vram-reserve-mib", "prefill": "--prefill", "kv": "--kv",
                 "pool_workers": "--pool-workers", "expert_cache": "--expert-cache", "suffix_draft": "--suffix-draft",
                 "kv_resident": "--kv-resident"}
        for k, flag in flags.items():
            if p.get(k) is not None:
                cfg["args"] = set_arg(cfg["args"], flag, p[k])
    cfg["args"] = set_arg(cfg["args"], "--max-context", CTX)   # the experiment's context, as llama.cpp's -c
    # MTP drafting: setup (--mtp on) wrote the drafter path in qwen4_mtp; serve adds --mtp/--spec from these keys
    if THINKING != "off":   # the chat template's reasoning_effort (thinking on = high); the request may not override it
        cfg.update({"effort": THINKING, "thinking": "on", "ui_thinking_written": "on"})
    spec = p.get("mtp_spec") or 0
    if spec and not cfg.get("qwen4_mtp"):
        raise SystemExit("this Strata run config has no MTP drafter (re-run setup with --mtp on)")
    cfg["qwen4_mtp_mode"] = "on" if spec else "off"
    if spec:
        cfg["qwen4_mtp_spec"] = int(spec)
    prof = Path(tdir) / "profile.json"
    prof.write_text(json.dumps(cfg, indent=1))
    return [str(STRATA), "serve", "--profile", str(prof), "--host", "127.0.0.1", "--port", str(PORT), "--offline"]


def basalt_model_entry(pack=None):
    entry = json.loads(BASALT_CONFIG.read_text())["models"][0]
    entry["model"] = str(pack or BASALT_CONFIG.parent / entry["model"])
    return entry


def basalt_cmd(p, fit, tdir):
    global MODEL_NAME
    entry = basalt_model_entry(MODEL)
    MODEL_NAME = entry["alias"]
    entry.update({"max-context": CTX, "reasoning-effort": "none" if THINKING == "off" else THINKING})
    cfg = {"version": 2, "models": [entry], "engine": json.loads(BASALT_CONFIG.read_text()).get("engine", {}),
           "server": {"host": "127.0.0.1", "port": PORT, "totals-file": "none"}}
    conf = (Path(tdir) / "basalt_config.json").resolve()
    conf.write_text(json.dumps(cfg, indent=1))
    flags = [] if fit else [x for k in BASALT_ENGINE_FLAGS if p.get(k) is not None
                            for x in (f"--{k.replace('_', '-')}", str(p[k]))]
    return [str(BASALT), "serve", "--config", str(conf), *flags]


def keep_engine_log(tdir):
    for line in (Path(tdir) / "server.log").read_text(errors="replace").splitlines():
        if "engine log: " in line:
            src = Path(line.split("engine log: ", 1)[1].strip())
            if src.exists():
                lines = src.read_text(errors="replace").splitlines(keepends=True)
                starts = [i for i, ln in enumerate(lines) if " basalt: system: " in ln]
                (Path(tdir) / "engine.log").write_text("".join(lines[starts[-1] if starts else 0:]))
            return


def strata_engine_log():
    return STRATA_PROFILES[MODEL_KEY].with_suffix(".log")


def keep_strata_engine_log(tdir, offset):
    with open(strata_engine_log(), "rb") as f:
        f.seek(offset)
        (Path(tdir) / "engine.log").write_bytes(f.read())


ENGINE_USED = {"expert_cache": [r"expert cache (\d+) slots"],
               "prefill_chunk": [r"prompt chunk \d+ -> (\d+) tokens", r"engine started: .* --prefill (\d+)"],
               "kv_resident": [r"KV streaming: (\d+) of"],
               "ceiling": [r" ceiling=(\d+)", r" slots=1x(\d+)"],
               "mtp_dropped": [r"this start runs without the draft layer"],
               "slots": [r"basalt generate: (\d+) slots: "],
               "slot_state_gib_all": [r"GiB of KV cache and state per slot \(\d+ tokens\), ([\d.]+) GiB in all"],
               "slots_vram_gib": [r"the slots beyond the solo one take ([\d.]+) GiB of VRAM"],
               "kv_cells_backed": [r"elastic KV: (\d+) cells backed per session"],
               "kv_elastic_gib": [r"the other ([\d.]+) GiB of KV are the expert cache's"],
               "kv_pool_gib": [r"\[server\] kv\s+[\d.]+/([\d.]+)GiB"]}


def engine_used(tdir):
    """What the engine actually ran with, from its start log: expert cache slots, prompt chunk, KV cells in VRAM and
    whether it dropped the MTP draft layer for lack of VRAM (Strata), KV ceiling in tokens over all slots, slots,
    their KV and state and the KV pool in GiB (Basalt)."""
    text = "".join((Path(tdir) / n).read_text(errors="replace") for n in ("server.log", "engine.log")
                   if (Path(tdir) / n).exists())
    found = {}
    for key, patterns in ENGINE_USED.items():
        for pattern in patterns:
            m = re.search(pattern, text)
            if m:
                found[key] = (float(m.group(1)) if "." in m.group(1) else int(m.group(1))) if m.groups() else True
                break
    return found


# ---------------------------------------------------------------- server
def server_cmd(p, fit=False, tdir="."):
    if BACKEND == "strata":
        return strata_cmd(p, fit, tdir)
    if BACKEND == "basalt":
        return basalt_cmd(p, fit, tdir)
    cmd = [str(LLAMA), "-m", str(MODEL), "-c", str(CTX), "-np", "1", "-fa", "on",
           # thinking: drop past turns' reasoning from the history, as the Qwen template and Strata do (llama.cpp keeps it by default)
           *(["--reasoning", "off"] if THINKING == "off" else ["--reasoning", "on", "--reasoning-effort", THINKING, "--no-reasoning-preserve"]),
           "--metrics", "--host", "127.0.0.1", "--port", str(PORT)]
    if fit:  # baseline: let llama.cpp place layers itself, context stays fixed because -c is set
        return cmd + ["--fit", "on"]
    ub = 2 ** p["ubatch_log2"]
    return cmd + ["--fit", "off", "-ngl", "999", "--n-cpu-moe", str(p["n_cpu_moe"]),
                  "-ctk", p["kv_type"], "-ctv", p["kv_type"],
                  "-b", str(max(2048, ub)), "-ub", str(ub),
                  "-t", str(p["threads"]), "-tb", str(p["threads_batch"]),
                  "--load-mode", p.get("load_mode", "mmap")] + ([] if p.get("op_offload", True) else ["--no-op-offload"]) \
        + (["--moe-cache-mib", str(p["moe_cache_mib"]), "--moe-cache-cpu-share", str(p.get("moe_cache_cpu_share", 0.0)),
            "-lv", "4"] if p.get("moe_cache_mib") else []) \
        + (["--spec-type", "draft-mtp", "--spec-draft-n-max", str(p["mtp_spec"])] if p.get("mtp_spec") else []) \
        + (["-ctkd", p["draft_kv"], "-ctvd", p["draft_kv"]] if p.get("mtp_spec") and p.get("draft_kv") else []) \
        + (["--spec-draft-n-ubatch", str(2 ** p["draft_ubatch_log2"])] if p.get("mtp_spec") and p.get("draft_ubatch_log2") else [])
        # -lv 4: the cache logs its size and hit rate at INFO; draft-mtp: the MTP layer (blk.40) of the same GGUF


def gpu_mem_used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,clocks.sm",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    used, temp, sm = (round(float(x)) for x in out.split(","))
    return {"vram_used_mib": used, "gpu_temp_c": temp, "sm_clock_mhz": sm}


def wait_gpu_free(limit_mib=600, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        used = gpu_mem_used()["vram_used_mib"]
        if used < limit_mib:
            return
        time.sleep(1)
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    raise SystemExit(f"the GPU still holds {used} MiB after {timeout} s; stop what holds it before the run: "
                     f"{apps or 'no compute process listed'}")


@contextlib.contextmanager
def gpu_units_stopped():
    active = [u for u in GPU_UNITS if subprocess.run(["systemctl", "--user", "is-active", "--quiet", u]).returncode == 0]
    for u in active:
        subprocess.run(["systemctl", "--user", "stop", u], check=True)
    handlers = {sig: signal.signal(sig, lambda *_: sys.exit(1)) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for sig, h in handlers.items():
            signal.signal(sig, h)
        for u in active:
            subprocess.run(["systemctl", "--user", "start", u], check=False)


def model_loaded(health_body):
    try:
        return json.loads(health_body).get("loaded", True) is not False
    except (ValueError, AttributeError):
        return True


def wait_healthy(proc, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200 and model_loaded(r.read()):
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


# ---------------------------------------------------------------- benchmark
def aiperf_cmd(a, art_dir, agent=False):
    eos = ["--extra-inputs", "ignore_eos:true"] if a.eos == "ignore" else []   # Strata's chat API has no ignore_eos
    if agent:
        data = ["--input-file", str(Path(a.agent_dataset).resolve()), "--custom-dataset-type", "mooncake_trace",
                "--dataset-sampling-strategy", "sequential"]
    elif a.dataset:   # recorded conversations (build_review_sessions.py): prompts and per-turn output caps from the file
        data = ["--input-file", str(Path(a.dataset).resolve()), "--custom-dataset-type", "multi_turn",
                "--dataset-sampling-strategy", "sequential"]
    else:
        data = ["--isl", str(a.isl), "--isl-stddev", "0", "--osl", str(a.osl), "--osl-stddev", "0",
                *(["--conversation-turn-mean", str(a.turns), "--conversation-turn-stddev", "0"] if a.turns > 1 else []),
                "--num-conversations", str(-(-a.requests // a.turns) + a.warmup)]
    return [str(AIPERF), "profile", "-m", MODEL_NAME, "--url", f"http://127.0.0.1:{PORT}",
            "--endpoint-type", "chat", "--streaming",
            "--tokenizer", "builtin", "--use-server-token-count",   # token counts from the server (Qwen tokens)
            *data,
            *SAMPLING[a.sampling], *eos,                             # same sampling on both tools; --osl is the cap
            "--concurrency", "1",
            "--request-count", str(len(Path(a.agent_dataset).read_text().splitlines()) if agent else a.requests),
            # turns 1: one fresh prompt per request, no prompt-cache hits. turns N (or a multi_turn dataset): each turn
            # comes after the history (the model's own answers), so turn k reuses the cache of turns 1..k-1
            *([] if agent else ["--warmup-request-count", str(a.warmup)]), "--random-seed", "42",
            "--gpu-telemetry", "pynvml", "--ui-type", "none", "--artifact-dir", str(art_dir)]


def find_metric(obj, tag, stat):
    """AIPerf's JSON export nests metrics by tag; search for it instead of hard-coding the layout."""
    if isinstance(obj, dict):
        if tag in obj and isinstance(obj[tag], dict) and stat in obj[tag]:
            return obj[tag][stat]
        for v in obj.values():
            r = find_metric(v, tag, stat)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_metric(v, tag, stat)
            if r is not None:
                return r
    return None


METRICS = [("output_token_throughput", "avg"), ("time_to_first_token", "p50"), ("time_to_first_token", "p95"),
           ("inter_token_latency", "p50"), ("inter_token_latency", "p95"), ("request_latency", "p50"),
           ("input_sequence_length", "avg"), ("output_sequence_length", "avg")]


def read_metrics(art_dir):
    files = sorted(Path(art_dir).rglob("*aiperf*.json"))
    if not files:
        return {}
    data = json.loads(files[-1].read_text())
    return {f"{t}_{s}": find_metric(data, t, s) for t, s in METRICS}


AGENT_SESSION = "agent"
AGENT_WARMUP_SESSION = "agent-warmup"
AGENT_WINDOW = (150_000, 200_000)


def med(xs):
    return sorted(xs)[len(xs) // 2]


def profiling_records(art_dir):
    """(conversation, turn index, request figures) of every completed profiling-phase request of an AIPerf run."""
    f = Path(art_dir) / "profile_export.jsonl"
    if not f.exists():
        return []
    out = []
    for ln in f.read_text().splitlines():
        r = json.loads(ln)
        md, m = r["metadata"], r.get("metrics") or {}
        if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"):
            continue
        g = lambda k: (m.get(k) or {}).get("value")
        rec = {"ttft": g("time_to_first_token"), "lat": g("request_latency"), "out": g("output_sequence_length") or 0,
               "dec": g("full_decode_duration"), "isl": g("input_sequence_length"), "cached": g("usage_prompt_cache_read_tokens"),
               "reason": g("reasoning_token_count") or 0}
        if None in (rec["ttft"], rec["lat"]):
            continue
        rec["dec_tps"] = (rec["out"] - 1) / (rec["dec"] / 1000) if rec["dec"] and rec["out"] > 1 else None
        out.append((md.get("conversation_id"), md.get("turn_index", 0), rec))
    return out


def read_turn_metrics(art_dir):
    """Per-turn view of a multi-turn run (profiling phase): first turn (the long prompt) vs follow-ups (cache reuse) of
    the review sessions. The agent sessions are left out; AIPerf replays the agent warmup session in the profiling
    phase after its warmup run."""
    first, follow, decode = [], [], []
    by_session = {}
    for conv, turn, rec in profiling_records(art_dir):
        if conv in (AGENT_SESSION, AGENT_WARMUP_SESSION):
            continue
        by_session.setdefault(conv, []).append((turn, rec))
        (first if turn == 0 else follow).append(rec)
        if rec["dec_tps"]:
            decode.append(rec["dec_tps"])
    if not first or not follow:
        return {}
    return {"first_ttft_p50_s": med([r["ttft"] for r in first]) / 1000,
            "first_isl_avg": sum(r["isl"] or 0 for r in first) / len(first),
            "followup_ttft_max_s": max(r["ttft"] for r in follow) / 1000,
            "followup_out_tps": sum(r["out"] for r in follow) / (sum(r["lat"] for r in follow) / 1000),
            "session_out_tps": sum(r["out"] for r in first + follow) / (sum(r["lat"] for r in first + follow) / 1000),
            "decode_p50": med(decode) if decode else None,
            "followup_cached_share": sum(r["cached"] or 0 for r in follow) / max(1, sum(r["isl"] or 0 for r in follow)),
            "reasoning_share": sum(r["reason"] for r in first + follow) / max(1, sum(r["out"] for r in first + follow)),
            "n_first": len(first), "n_follow": len(follow),
            "first_ttft_by_session_s": {s: r["ttft"] / 1000 for s, turns in by_session.items() for i, r in turns if i == 0},
            "followup_out_tps_by_session": {s: sum(r["out"] for i, r in turns if i) / (sum(r["lat"] for i, r in turns if i) / 1000)
                                            for s, turns in by_session.items() if any(i for i, _ in turns)}}


def read_agent_metrics(art_dir):
    """Decode of the agent session's turns whose prompt is within AGENT_WINDOW tokens, pooled (their tokens over their
    decode time, as followup_out_tps pools), and how far the session went."""
    agent = [rec for conv, _, rec in profiling_records(art_dir) if conv == AGENT_SESSION]
    if not agent:
        return {}
    window = [r for r in agent if r["dec_tps"] and AGENT_WINDOW[0] <= (r["isl"] or 0) <= AGENT_WINDOW[1]]
    pooled = sum(r["out"] - 1 for r in window) / (sum(r["dec"] for r in window) / 1000) if window else None
    return {"agent_decode_tps": pooled, "n_agent_window": len(window), "n_agent": len(agent),
            "agent_isl_max": max(r["isl"] or 0 for r in agent),
            "agent_out_tokens": sum(r["out"] for r in agent), "agent_reasoning_tokens": sum(r["reason"] for r in agent)}


def evaluate(a, params, tag, fit=False, nsys_out=None):
    tdir = Path(a.out) / tag
    tdir.mkdir(parents=True, exist_ok=True)
    wait_gpu_free()
    rec = {"tag": tag, "backend": BACKEND, "eos": a.eos, "thinking": THINKING, "sampling": a.sampling, "dataset": a.dataset, "model": MODEL.name, "ctx": CTX, "params": params, "fit": fit, "host_before": host_state(), "t_start": time.time()}
    cmd = server_cmd(params, fit, tdir)
    if nsys_out:  # trace from launch, sample only while AIPerf runs (nsys start/stop below)
        cmd = [str(NSYS), "launch", "--session-new=tune", "-t", "cuda,nvtx,osrt,cublas", *cmd]
    rec["server_cmd"] = cmd
    log = open(tdir / "server.log", "w")
    env = {**os.environ, "PATH": f"{BASALT_PYTHON_BIN}:{os.environ['PATH']}"} if BACKEND == "basalt" else None
    strata_offset = strata_engine_log().stat().st_size if BACKEND == "strata" and strata_engine_log().exists() else None
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env,
                            cwd=BASALT.parent.parent if BACKEND == "basalt" else None)
    try:
        t0 = time.time()
        if not wait_healthy(proc, a.load_timeout):
            log.flush()
            tail = (tdir / "server.log").read_text(errors="replace")[-3000:]
            rec.update(ok=False, reason="load failed or timed out", log_tail=tail)
            return rec
        rec["load_s"] = round(time.time() - t0, 1)
        rec["gpu_after_load"] = gpu_mem_used()
        if BACKEND == "basalt" and a.min_ceiling:
            log.flush()
            ceiling = engine_used(tdir).get("ceiling")
            if ceiling is None or ceiling < a.min_ceiling:
                rec.update(ok=False, ceiling_violation=True,
                           reason=f"KV ceiling {ceiling} below --min-ceiling {a.min_ceiling}, workload skipped")
                return rec
        if a.load_only:
            log.flush()
            rec.update(ok=True, reason="load only")
            return rec
        if nsys_out:
            subprocess.run([str(NSYS), "start", "--session=tune", "-o", nsys_out, "--force-overwrite=true",
                            "-s", "process-tree", "--cpuctxsw", "process-tree"], check=True)
        r = subprocess.run(aiperf_cmd(a, tdir / "aiperf"), capture_output=True, text=True)
        if nsys_out:
            subprocess.run([str(NSYS), "stop", "--session=tune"], check=False)
        (tdir / "aiperf.log").write_text(r.stdout + r.stderr)
        rec["metrics"] = {**read_metrics(tdir / "aiperf"), **read_turn_metrics(tdir / "aiperf"),
                          **read_agent_metrics(tdir / "aiperf")}
        rec["ok"] = r.returncode == 0 and rec["metrics"].get("output_token_throughput_avg") is not None
        if not rec["ok"]:
            rec["reason"] = f"aiperf exit {r.returncode}"
        elif a.agent_dataset:
            r = subprocess.run(aiperf_cmd(a, tdir / "aiperf-agent", agent=True), capture_output=True, text=True)
            (tdir / "aiperf-agent.log").write_text(r.stdout + r.stderr)
            rec["metrics"].update(read_agent_metrics(tdir / "aiperf-agent"))
            rec["ok"] = r.returncode == 0
            if not rec["ok"]:
                rec["reason"] = f"aiperf exit {r.returncode} on the agent session"
        rec["gpu_after_bench"] = gpu_mem_used()
        return rec
    finally:
        stop(proc)
        log.close()
        if BACKEND == "basalt":
            keep_engine_log(tdir)
        if strata_offset is not None:
            keep_strata_engine_log(tdir, strata_offset)
        rec["engine_used"] = engine_used(tdir)
        rec["t_end"] = time.time()
        with open(Path(a.out) / "trials.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: rec.get(k) for k in ("tag", "ok", "reason", "load_s", "params", "engine_used", "metrics")}),
              flush=True)


def host_state():
    load = open("/proc/loadavg").read().split()[:3]
    mem = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/meminfo")
           if l.startswith(("MemAvailable", "SwapFree", "SwapTotal"))}
    return {"loadavg": load, "mem_mib": mem, **gpu_mem_used()}


# ---------------------------------------------------------------- search
def suggest(trial):
    # Narrowed from the smoke tests at 16k and 32k (NOTEBOOK.md, 2026-12-08):
    # at 32k, 26 (q8_0) or 27 (f16) layers of experts on the CPU is the edge; a smaller -ub may allow a bit more.
    return {"n_cpu_moe": trial.suggest_int("n_cpu_moe", 22, N_LAYERS),
            "kv_type": trial.suggest_categorical("kv_type", ["f16", "q8_0"]),
            "ubatch_log2": trial.suggest_int("ubatch_log2", 8, 11),       # 256 .. 2048
            "threads": trial.suggest_int("threads", 4, N_CPUS),
            "threads_batch": trial.suggest_int("threads_batch", 4, N_CPUS),
            "load_mode": trial.suggest_categorical("load_mode", ["mmap", "none"])}


# Part 2 spaces (128k, review sessions). Held equal on both engines: context, 8-bit KV (q8_0 / int8), one slot, prompt
# cache, greedy, thinking off, the 2026-12-07 MTP weights. Searched: each engine's own memory placement + MTP draft count.
LLAMA_SEED = {"n_cpu_moe": 40, "moe_cache_mib": 2000, "moe_cache_cpu_share": 0.0, "ubatch_log2": 11, "load_mode": "none",
              "mtp_spec": 0, "draft_kv": "q8_0", "draft_ubatch_log2": 11}   # part 1 tuned, largest cache that fits 128k
STRATA_SEED = {"expert_cache": 2600, "prefill_log2": 12, "pool_workers": 0, "suffix_draft": "on", "mtp_spec": 0}  # ~auto


def suggest_part2(trial):
    if BACKEND == "basalt":
        raise SystemExit("part 2 has no Basalt search space: use --part3")
    if BACKEND == "llama":
        q = {"n_cpu_moe": trial.suggest_int("n_cpu_moe", 36, N_LAYERS),
             "moe_cache_mib": trial.suggest_int("moe_cache_mib", 0, 2800, step=200),
             "moe_cache_cpu_share": trial.suggest_float("moe_cache_cpu_share", 0.0, 0.5, step=0.1),
             "ubatch_log2": trial.suggest_int("ubatch_log2", 9, 11),
             "load_mode": trial.suggest_categorical("load_mode", ["mmap", "none"]),
             "mtp_spec": trial.suggest_int("mtp_spec", 0, 4),
             "draft_kv": trial.suggest_categorical("draft_kv", ["f16", "q8_0"]),          # used only with MTP
             "draft_ubatch_log2": trial.suggest_int("draft_ubatch_log2", 8, 11)}         # used only with MTP
        return {**q, "kv_type": "q8_0", "threads": 8, "threads_batch": 8}
    q = {"expert_cache": trial.suggest_int("expert_cache", 1000, 3400, step=100),     # experts in VRAM; auto = 2615
         "prefill_log2": trial.suggest_int("prefill_log2", 10, 13),                    # prompt chunk 1024 .. 8192
         "pool_workers": trial.suggest_int("pool_workers", 0, 23),                     # 0 = engine default
         "suffix_draft": trial.suggest_categorical("suffix_draft", ["on", "off"]),
         "mtp_spec": trial.suggest_int("mtp_spec", 0, 4)}
    return {"expert_cache": q["expert_cache"], "prefill": 2 ** q["prefill_log2"], "pool_workers": q["pool_workers"] or None,
            "suffix_draft": 0 if q["suffix_draft"] == "off" else None, "mtp_spec": q["mtp_spec"]}


def agent_reference(study, trial, m):
    ref = m.get("agent_decode_tps") if trial.number == 0 else study.trials[0].user_attrs.get("agent_decode_tps")
    if ref is None:
        raise RuntimeError("the start trial has no agent decode figure: rerun it before the search can compare to it")
    return ref


def neutral_values(study):
    import optuna
    runs = [t.values for t in study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)) if not t.user_attrs.get("failed")]
    return tuple(med([v[i] for v in runs]) for i in range(2))


PART3_SEEDS = {"strata": [{"expert_cache": 2005, "prefill_log2": 12, "pool_workers": 0, "suffix_draft": "on",
                           "mtp_spec": 0, "kv_resident": 16384},
                          {"expert_cache": 1671, "prefill_log2": 12, "pool_workers": 0, "suffix_draft": "on",
                           "mtp_spec": 3, "kv_resident": 16384}],
               "basalt": [{"pool_workers": 15, "adapt_every": 1, "adapt_swaps": 96, "adapt_decay": 0.85,
                           "prefill_cpu_share": 0.6, "drafter": "dflash2", "spec": 8, "kv_resident": 262144,
                           "vram_reserve_mib": 700}]}


def suggest_part3(trial):
    """Part 3 spaces (256k, agent and review sessions, thinking on). Held equal: context, 8-bit KV, one slot, prompt
    cache. Basalt keeps out what changes the answers (reasoning effort, answer-room, thinking-max-codeblocks, KV
    format); ple-io ram and vision dynamic come from its config. Basalt's top KV value is its 0: all of it on the card."""
    if BACKEND == "strata":
        q = {"expert_cache": trial.suggest_int("expert_cache", 1000, 2300),
             "prefill_log2": trial.suggest_int("prefill_log2", 10, 13),
             "pool_workers": trial.suggest_int("pool_workers", 0, 20),
             "suffix_draft": trial.suggest_categorical("suffix_draft", ["on", "off"]),
             "mtp_spec": trial.suggest_categorical("mtp_spec", [0, 2, 3, 4]),
             "kv_resident": trial.suggest_int("kv_resident", 16384, 262144, step=16384)}
        return {"expert_cache": q["expert_cache"], "prefill": 2 ** q["prefill_log2"], "pool_workers": q["pool_workers"] or None,
                "suffix_draft": 0 if q["suffix_draft"] == "off" else None, "mtp_spec": q["mtp_spec"],
                "kv_resident": q["kv_resident"]}
    if BACKEND != "basalt":
        raise SystemExit("part 3 searches Strata and Basalt only")
    q = {"pool_workers": trial.suggest_int("pool_workers", 4, 23),
         "adapt_every": trial.suggest_int("adapt_every", 1, 8),
         "adapt_swaps": trial.suggest_int("adapt_swaps", 12, 256),
         "adapt_decay": trial.suggest_float("adapt_decay", 0.6, 0.95, step=0.05),
         "prefill_cpu_share": trial.suggest_float("prefill_cpu_share", 0.0, 1.0, step=0.1),
         "drafter": trial.suggest_categorical("drafter", ["none", "dflash2", "mtp"]),
         "spec": trial.suggest_int("spec", 2, 8),
         "kv_resident": trial.suggest_int("kv_resident", 20480, 262144, step=4096),
         "vram_reserve_mib": trial.suggest_int("vram_reserve_mib", 300, 1000, step=50)}
    drafting = q["drafter"] != "none"
    return {**q, "drafter": q["drafter"] if drafting else None, "spec": q["spec"] if drafting else 0,
            "kv_resident": 0 if q["kv_resident"] == 262144 else q["kv_resident"]}


def search(a):
    import optuna
    from optuna_integration import BoTorchSampler
    from optuna_integration.botorch import qnehvi_candidates_func

    a.pareto = a.pareto or a.part3
    n_cons = 2 if a.part3 else 1
    cons = lambda t: t.user_attrs.get("constraint", [1.0] * n_cons)
    if a.sampler == "botorch":
        sampler = BoTorchSampler(n_startup_trials=a.startup, seed=a.seed,
                                 independent_sampler=optuna.samplers.QMCSampler(qmc_type="sobol", seed=a.seed),
                                 constraints_func=cons, candidates_func=qnehvi_candidates_func if a.part3 else None)
    else:
        sampler = optuna.samplers.RandomSampler(seed=a.seed)
    kw = {"directions": ["maximize", "minimize"]} if a.pareto else {"direction": "maximize"}
    study = optuna.create_study(study_name=f"{a.sampler}-s{a.seed}", sampler=sampler, load_if_exists=True,
                                storage=f"sqlite:///{Path(a.out).resolve()}/study.db", **kw)
    if a.part3 and a.seed_trial and not study.trials:
        for seed in PART3_SEEDS[BACKEND]:
            study.enqueue_trial(seed)
    elif a.pareto and a.seed_trial and not study.trials:   # start from the known-good setting (part 1 / Strata auto)
        study.enqueue_trial(LLAMA_SEED if BACKEND == "llama" else STRATA_SEED)

    def objective(trial):
        p = suggest_part3(trial) if a.part3 else suggest_part2(trial) if a.pareto else suggest(trial)
        rec = evaluate(a, p, f"{a.sampler}-s{a.seed}-t{trial.number:03d}")
        time.sleep(a.idle_s)
        m = rec.get("metrics") or {}
        ok = rec["ok"] and (not a.pareto or m.get("followup_out_tps") is not None)
        if a.part3 and ok and m.get("agent_decode_tps") is None:
            ok, rec["reason"] = False, "no agent turn in the decode window"
        if a.part3 and ok and rec.get("engine_used", {}).get("mtp_dropped"):
            ok, rec["reason"] = False, "Strata dropped the MTP draft layer for lack of VRAM"
        if not ok and a.part3:
            trial.set_user_attr("failed", True)
            trial.set_user_attr("reason", rec.get("reason") or "no per-turn metrics")
            if trial.number == 0:
                raise RuntimeError(f"the start trial failed: {trial.user_attrs['reason']}")
            trial.set_user_attr("constraint", [1.0, 1.0])
            return neutral_values(study)
        if not ok:
            # Failed load (usually out of VRAM) or failed run: worst score, flagged infeasible.
            trial.set_user_attr("constraint", [1.0])
            trial.set_user_attr("reason", rec.get("reason") or "no per-turn metrics")
            return (0.0, a.ttft_worst) if a.pareto else 0.0
        for k, v in m.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("load_s", rec.get("load_s"))
        if a.part3:
            ref = agent_reference(study, trial, m)
            trial.set_user_attr("constraint", [m["followup_ttft_max_s"] / a.followup_ttft_max - 1,
                                               1 - a.agent_drop_max - m["agent_decode_tps"] / ref])
            return m["followup_out_tps"], m["first_ttft_p50_s"]
        if a.pareto:   # constraint: follow-ups must reuse the cache (their TTFT stays short)
            trial.set_user_attr("constraint", [m["followup_ttft_max_s"] - a.followup_ttft_max])
            return m["followup_out_tps"], m["first_ttft_p50_s"]
        ttft = m.get("time_to_first_token_p95") or 0.0
        trial.set_user_attr("constraint", [ttft - a.ttft_p95_max if a.ttft_p95_max else -1.0])
        return m["output_token_throughput_avg"]

    done = [t for t in study.trials if t.state != optuna.trial.TrialState.WAITING]   # an enqueued seed is not a run yet
    study.optimize(objective, n_trials=a.budget - len(done))
    feasible = [t for t in study.trials if t.values and max(cons(t)) <= 0]
    if a.pareto:
        front = [t for t in study.best_trials if max(cons(t)) <= 0]
        for t in sorted(front, key=lambda t: t.values[1]):
            print("PARETO", json.dumps({"followup_out_tps": round(t.values[0], 1), "first_ttft_s": round(t.values[1], 2),
                                        "params": t.params}))
        ok = [t for t in feasible if a.ttft_first_max is None or t.values[1] <= a.ttft_first_max]
        if ok:
            best = max(ok, key=lambda t: t.values[0])
            print("BEST", json.dumps({"values": best.values, "params": best.params}))
    elif feasible:
        best = max(feasible, key=lambda t: t.value)
        print("BEST", json.dumps({"value": best.value, "params": best.params}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["llama", "strata", "basalt"], default="llama")
    ap.add_argument("--eos", choices=["natural", "ignore"], default="natural",
                    help="natural: stop at end of sequence or --osl (both tools); ignore: force --osl tokens (llama.cpp only)")
    ap.add_argument("--model", default="q2", help="q2 (UD-Q2_K_XL), iq4 (UD-IQ4_XS), iq2 (UD-IQ2_XS) or a GGUF path; "
                    "Basalt: a .basalt pack path, else the model of its config file")
    ap.add_argument("--ctx", type=int, default=32768, help="context size, fixed for a whole experiment")
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--isl", type=int, default=4096)
    ap.add_argument("--osl", type=int, default=256)
    ap.add_argument("--requests", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--turns", type=int, default=1, help="turns per conversation (AIPerf --conversation-turn-mean)")
    ap.add_argument("--dataset", default=None, help="multi_turn JSONL (build_review_sessions.py) instead of synthetic prompts")
    ap.add_argument("--agent-dataset", default=None,
                    help="the agent session with its fixed history (build_review_sessions.py --agent-out, mooncake_trace), "
                         "run after --dataset on the same server start")
    ap.add_argument("--thinking", default="off", choices=["off", "low", "high", "xhigh"], help="reasoning effort, both engines")
    ap.add_argument("--sampling", default="greedy", choices=["greedy", "qwen"])
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--min-ceiling", type=int, default=None,
                    help="Basalt: a start whose KV ceiling (tokens) is below this is a constraint violation and runs no "
                         "workload; set it to the agent session's final context (build_review_sessions.py prints it)")
    ap.add_argument("--load-only", action="store_true", help="start the server, record what it loaded, run no workload")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="one configuration")
    r.add_argument("--n-cpu-moe", type=int, default=N_LAYERS)
    r.add_argument("--kv-type", default="q8_0")
    r.add_argument("--ubatch-log2", type=int, default=9)
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--threads-batch", type=int, default=N_CPUS)
    r.add_argument("--load-mode", default="mmap", choices=["mmap", "none"])
    r.add_argument("--no-op-offload", dest="op_offload", action="store_false",
                   help="llama.cpp: compute host-held weights on the CPU even for prompt batches")
    r.add_argument("--moe-cache-mib", type=int, default=0, help="llama.cpp: GPU cache for the CPU-held experts")
    r.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    r.add_argument("--mtp-spec", type=int, default=0, help="MTP draft tokens, both engines (0: off)")
    r.add_argument("--draft-kv", default=None, help="llama.cpp: KV type of the MTP draft context (-ctkd/-ctvd)")
    r.add_argument("--draft-ubatch-log2", type=int, default=None, help="llama.cpp: --spec-draft-n-ubatch 2^N")
    for f in ("--vram-reserve-mib", "--pool-workers", "--expert-cache"):
        r.add_argument(f, default=None, help="Strata and Basalt engine flag")
    for f in ("--prefill", "--strata-kv", "--suffix-draft"):
        r.add_argument(f, default=None, help="Strata engine flag (--backend strata)")
    for f in ("--adapt-every", "--adapt-swaps", "--adapt-decay", "--prefill-cpu-share", "--drafter", "--spec",
              "--kv-resident", "--ple-io", "--ple-row-cache", "--ple-inflight", "--max-running"):
        r.add_argument(f, default=None, help="Basalt engine flag (--backend basalt)" + (", also Strata's" if f == "--kv-resident" else ""))
    r.add_argument("--fit", action="store_true", help="ignore the flags above, use llama.cpp's automatic fit")
    r.add_argument("--nsys", action="store_true", help="run the server under Nsight Systems, capture during AIPerf")
    r.add_argument("--tag", default=None)

    b = sub.add_parser("baseline", help="automatic fit, repeated")
    b.add_argument("--repeats", type=int, default=3)

    s = sub.add_parser("search")
    s.add_argument("--sampler", choices=["botorch", "random"], default="botorch")
    s.add_argument("--budget", type=int, default=25)
    s.add_argument("--startup", type=int, default=6, help="Sobol points before the GP takes over")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--ttft-p95-max", type=float, default=None, help="ms; set it from the baseline")
    s.add_argument("--pareto", action="store_true", help="part 2: two objectives (follow-up output tok/s, first-turn TTFT)")
    s.add_argument("--followup-ttft-max", type=float, default=5.0, help="s; --pareto constraint on follow-up TTFT")
    s.add_argument("--ttft-first-max", type=float, default=None, help="s; --pareto: the constrained best is read under it")
    s.add_argument("--ttft-worst", type=float, default=300.0, help="s; first-turn TTFT given to failed trials")
    s.add_argument("--seed-trial", action="store_true",
                   help="--pareto: first trial = the known-good setting; --part3: the start settings of PART3_SEEDS")
    s.add_argument("--part3", action="store_true",
                   help="part 3: --pareto's two objectives with qNEHVI, plus the agent decode constraint; a failed trial "
                        "carries the constraint only, its objectives set to the median of the trials that ran")
    s.add_argument("--idle-s", type=float, default=0, help="seconds of idle after each trial (the test gap)")
    s.add_argument("--agent-drop-max", type=float, default=0.10,
                   help="--part3: agent decode at most this fraction below the start trial's (trial 0); wider than the "
                        "final pick's 5%% because one trial's figure varies by about 5%%")

    a = ap.parse_args()
    global MODEL, CTX, BACKEND, MODEL_KEY, THINKING
    CTX, BACKEND, MODEL_KEY, THINKING = a.ctx, a.backend, a.model, a.thinking
    if a.backend == "basalt":
        MODEL = Path(basalt_model_entry(a.model if a.model.endswith(".basalt") else None)["model"])
    else:
        MODEL = MODELS.get(a.model, Path(a.model))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with gpu_units_stopped():
        dispatch(a)


def dispatch(a):
    if a.cmd == "run":
        p = {"n_cpu_moe": a.n_cpu_moe, "kv_type": a.kv_type, "ubatch_log2": a.ubatch_log2,
             "threads": a.threads, "threads_batch": a.threads_batch, "load_mode": a.load_mode,
             "op_offload": a.op_offload, "moe_cache_mib": a.moe_cache_mib, "moe_cache_cpu_share": a.moe_cache_cpu_share,
             "mtp_spec": a.mtp_spec, "draft_kv": a.draft_kv, "draft_ubatch_log2": a.draft_ubatch_log2}
        if a.backend == "strata":
            p = {"vram_reserve_mib": a.vram_reserve_mib, "prefill": a.prefill, "kv": a.strata_kv,
                 "pool_workers": a.pool_workers, "expert_cache": a.expert_cache,
                 "suffix_draft": a.suffix_draft, "mtp_spec": a.mtp_spec, "kv_resident": a.kv_resident}
        if a.backend == "basalt":
            p = {k: getattr(a, k) for k in BASALT_ENGINE_FLAGS}
        tag = a.tag or ("fit" if a.fit else "run") + time.strftime("-%Y%m%d-%H%M%S")
        evaluate(a, p, tag, fit=a.fit, nsys_out=str(Path(a.out).resolve() / tag / "nsys") if a.nsys else None)
    elif a.cmd == "baseline":
        for i in range(a.repeats):
            evaluate(a, {}, f"baseline-{i}", fit=True)
    else:
        search(a)


if __name__ == "__main__":
    main()
