#!/usr/bin/env python3
"""Part 2 analysis: Pareto fronts, hypervolume progress (Bayesian vs random), candidates for the confirmation step.

usage: python3 scripts/p2_analysis.py [--first-ttft-max 30]     (run from the bench folder, after sync_runs.sh)

Reads data/p2-{strata,llama}-{botorch,random}/trials.jsonl.gz. Objectives: follow-up output tok/s (up), first-turn TTFT
of the 54k review prompt (down); feasible = the run answered and every follow-up TTFT <= 5 s (cache reused).
Writes figures/p2-pareto.png, figures/p2-hypervolume.png, data/p2-candidates.jsonl.gz and scripts/p2-confirm.sh.
Colors: the dataviz reference palette, light mode, Strata blue and llama.cpp orange as in part 1.
"""
import argparse
from pathlib import Path

from store import read_jsonl, write_jsonl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ENGINES = [("strata", "Strata", BLUE), ("llama", "llama.cpp", ORANGE)]
FOLLOWUP_TTFT_MAX = 5.0
REF = (50.0, 60.0)   # hypervolume reference: the 50 tok/s target, a 60 s first-turn TTFT


def load(engine, sampler):
    f = Path(f"data/p2-{engine}-{sampler}/trials.jsonl.gz")
    out = []
    for i, r in enumerate(read_jsonl(f) if f.exists() else []):
        m = r.get("metrics") or {}
        ok = r.get("ok") and m.get("followup_out_tps") is not None
        feas = ok and m["followup_ttft_max_s"] <= FOLLOWUP_TTFT_MAX
        out.append({"i": i, "tag": r["tag"], "sampler": sampler, "ok": ok, "feasible": feas, "params": r["params"],
                    "y": m.get("followup_out_tps"), "t": m.get("first_ttft_p50_s"), "m": m,
                    "reason": r.get("reason")})
    return out


def front(points):
    """Non-dominated feasible points: higher y (output tok/s), lower t (TTFT)."""
    f = [p for p in points if p["feasible"]]
    return sorted([p for p in f if not any(q["y"] >= p["y"] and q["t"] <= p["t"] and (q["y"] > p["y"] or q["t"] < p["t"])
                                          for q in f)], key=lambda p: p["t"])


def hypervolume(points):
    """2D hypervolume above y = REF[0] and below t = REF[1] (tok/s x s)."""
    hv, best_y = 0.0, REF[0]
    for p in sorted([p for p in front(points) if p["y"] > REF[0] and p["t"] < REF[1]], key=lambda p: p["t"]):
        if p["y"] > best_y:
            hv += (p["y"] - best_y) * (REF[1] - p["t"])
            best_y = p["y"]
    return hv


def run_args(engine, p):
    """The `tune.py run` flags that reproduce a trial's settings."""
    if engine == "llama":
        a = (f"--n-cpu-moe {p['n_cpu_moe']} --kv-type {p['kv_type']} --ubatch-log2 {p['ubatch_log2']} "
             f"--threads {p['threads']} --threads-batch {p['threads_batch']} --load-mode {p['load_mode']} "
             f"--moe-cache-mib {p['moe_cache_mib']} --moe-cache-cpu-share {p['moe_cache_cpu_share']} --mtp-spec {p['mtp_spec']}")
        if p.get("mtp_spec"):
            a += f" --draft-kv {p['draft_kv']} --draft-ubatch-log2 {p['draft_ubatch_log2']}"
        return a
    a = f"--expert-cache {p['expert_cache']} --prefill {p['prefill']} --mtp-spec {p['mtp_spec']}"
    if p.get("pool_workers"):
        a += f" --pool-workers {p['pool_workers']}"
    if p.get("suffix_draft") is not None:
        a += f" --suffix-draft {p['suffix_draft']}"
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first-ttft-max", type=float, default=30.0,
                    help="s; the constrained best is the highest follow-up output under this first-turn TTFT")
    a = ap.parse_args()
    data = {e: {s: load(e, s) for s in ("botorch", "random")} for e, _, _ in ENGINES}

    # ---- Pareto figure
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for e, name, col in ENGINES:
        for s, mk in (("botorch", "o"), ("random", "^")):
            pts = [p for p in data[e][s] if p["feasible"]]
            ax.scatter([p["t"] for p in pts], [p["y"] for p in pts], s=26, marker=mk,
                       facecolors=col if s == "botorch" else "none", edgecolors=col, linewidths=1.2, alpha=0.85,
                       label=f"{name}, {'Bayesian (qLogEHVI)' if s == 'botorch' else 'random'}")
        fr = front(data[e]["botorch"] + data[e]["random"])
        if fr:
            ax.step([p["t"] for p in fr], [p["y"] for p in fr], where="post", color=col, linewidth=2)
        seed = next((p for p in data[e]["botorch"] if p["i"] == 0 and p["feasible"]), None)
        if seed:
            ax.annotate("start", (seed["t"], seed["y"]), xytext=(6, -12), textcoords="offset points", fontsize=8, color=INK2)
    ax.axhline(REF[0], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(ax.get_xlim()[0], REF[0], " 50 tok/s target", va="bottom", ha="left", fontsize=8, color=INK2)
    ax.set_xlabel("first-turn time to first token, 54k-token review prompt (s), lower is better")
    ax.set_ylabel("follow-up output (tokens/s), higher is better")
    ax.set_title("Pareto fronts at 128k context, review sessions (feasible trials)", fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.savefig("figures/p2-pareto.png")

    # ---- hypervolume progress, Bayesian vs random, per engine
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.2), sharey=True)   # one scale: equal areas look equal
    for ax, (e, name, col) in zip(axs, ENGINES):
        for s, ls in (("botorch", "-"), ("random", (0, (4, 3)))):
            pts = data[e][s]
            hv = [hypervolume(pts[:k + 1]) for k in range(len(pts))]
            ax.plot(range(1, len(hv) + 1), hv, color=col, linestyle=ls, linewidth=2,
                    label="Bayesian (qLogEHVI)" if s == "botorch" else "random")
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_xlabel("trial")
        ax.legend(fontsize=8, frameon=False)
    axs[0].set_ylabel("hypervolume (tok/s x s)")
    axs[0].set_ylim(bottom=0)
    fig.suptitle(f"Hypervolume above 50 tok/s and under {REF[1]:.0f} s (first trial = known-good setting)",
                 fontsize=10, x=0.01, ha="left")
    fig.savefig("figures/p2-hypervolume.png")

    # ---- the confirmed result: search trials faint, confirmation means with their min-max range (data/p2-confirm)
    conf = Path("data/p2-confirm/trials.jsonl.gz")
    if conf.exists():
        reps = {}
        for r in read_jsonl(conf):
            m = r.get("metrics") or {}
            if r.get("ok") and m.get("followup_out_tps") is not None and "think" not in r["tag"]:
                reps.setdefault(r["tag"].rsplit("-", 1)[0], []).append((m["first_ttft_p50_s"], m["followup_out_tps"]))
        labels = {"strata-max-output": "Strata, tuned", "strata-start": "Strata, start",
                  "strata-best-mtp": "Strata, MTP 4", "llama-max-output": "llama.cpp, part 1 setting",
                  "llama-best-mtp": "llama.cpp, MTP 3"}
        fig, ax = plt.subplots(figsize=(8.0, 4.6))
        for e, name, col in ENGINES:
            pts = [p for s in ("botorch", "random") for p in data[e][s] if p["feasible"]]
            ax.scatter([p["t"] for p in pts], [p["y"] for p in pts], s=14, color=col, alpha=0.25, linewidths=0,
                       label=f"{name}, search trials")
        for key, lab in labels.items():
            v = reps.get(key)
            if not v:
                continue
            col = BLUE if key.startswith("strata") else ORANGE
            ts, ys = [a for a, _ in v], [b for _, b in v]
            mt, my = sum(ts) / len(ts), sum(ys) / len(ys)
            ax.errorbar(mt, my, xerr=[[mt - min(ts)], [max(ts) - mt]], yerr=[[my - min(ys)], [max(ys) - my]],
                        fmt="o", ms=8, color=col, mec="white", mew=1.5, ecolor=col, elinewidth=1.2, capsize=0)
            dx, ha = (-10, "right") if key == "llama-best-mtp" else (10, "left")
            dy = {"strata-max-output": 2, "strata-start": -12, "strata-best-mtp": 4, "llama-best-mtp": 10}.get(key, 6)
            ax.annotate(f"{lab}: {my:.0f} tok/s, {mt:.1f} s", (mt, my), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8, color=INK, ha=ha)
        ax.axhline(REF[0], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(40, REF[0], " 50 tok/s target", va="bottom", ha="left", fontsize=8, color=INK2)
        ax.set_xlabel("first-turn time to first token, 54k-token review prompt (s), lower is better")
        ax.set_ylabel("follow-up output (tokens/s), higher is better")
        ax.set_title("128k context, review sessions: search trials and the repeated candidates (mean, min to max of 3)",
                     fontsize=10, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="lower left")
        fig.savefig("figures/p2-confirmed.png")

    # ---- candidates for the confirmation step
    cands, lines = {}, ["#!/bin/bash", "# Part 2 confirmation, generated by p2_analysis.py: front points, start, best MTP-on x3 round-robin (greedy, no thinking),",
                        "# then each engine's constrained best x2 with thinking on (effort high, Qwen sampling, output caps x2).",
                        "cd ~/src/llm-tuning", 'while pgrep -f "tune.py" > /dev/null; do sleep 15; done',
                        "L=runs/p2-confirm.log; rm -f runs/p2-confirm.done; PY=.venv/bin/python",
                        'W="--model iq2 --ctx 131072 --requests 12 --warmup 1"']
    best, confirm = {}, {}
    for e, name, _ in ENGINES:
        allp = data[e]["botorch"] + data[e]["random"]
        fr = front(allp)
        if not fr:
            continue
        feas = [p for p in allp if p["feasible"] and p["t"] <= a.first_ttft_max]
        best[e] = max(feas, key=lambda p: p["y"]) if feas else None
        lo, hi = min(p["t"] for p in fr), max(p["t"] for p in fr)
        ylo, yhi = min(p["y"] for p in fr), max(p["y"] for p in fr)
        knee = min(fr, key=lambda p: ((p["t"] - lo) / max(1e-9, hi - lo)) ** 2 + ((yhi - p["y"]) / max(1e-9, yhi - ylo)) ** 2)
        pick = {"max-output": max(fr, key=lambda p: p["y"]), "min-ttft": min(fr, key=lambda p: p["t"]), "knee": knee}
        if best[e]:
            pick["constrained-best"] = best[e]
        # the known-good start (is the search's gain real?) and the best MTP-on setting (does MTP pay?)
        seed = next((p for p in data[e]["botorch"] if p["i"] == 0 and p["feasible"]), None)
        mtp = [p for p in allp if p["feasible"] and p["params"].get("mtp_spec")]
        if seed:
            pick["start"] = seed
        if mtp:
            pick["best-mtp"] = max(mtp, key=lambda p: p["y"])
        cands[e] = {}
        for k, p in pick.items():
            cands[e][k] = {"tag": p["tag"], "followup_out_tps": round(p["y"], 1), "first_ttft_s": round(p["t"], 2),
                           "params": p["params"], "run_args": run_args(e, p["params"])}
        uniq = {}   # identical settings (llama.cpp's search re-ran its start) are confirmed once
        for k, c in cands[e].items():
            uniq.setdefault(c["run_args"], k)
        confirm[e] = list(uniq.items())
    for r in (1, 2, 3):   # round-robin, so slow drift and heat spread over every candidate
        for e, _, _ in ENGINES:
            for args, k in confirm.get(e, []):
                lines.append(f'echo "$(date +%T) {e} {k} {r}" >> $L; $PY tune.py --backend {e} $W --dataset review-sessions.jsonl '
                             f'--out runs/p2-confirm run {args} --tag {e}-{k}-{r} >> $L 2>&1')
    for e, p in best.items():
        if p:
            for r in (1, 2):
                lines.append(f'echo "$(date +%T) {e} thinking {r}" >> $L; $PY tune.py --backend {e} $W '
                             f'--dataset review-sessions-think.jsonl --thinking high --sampling qwen '
                             f'--out runs/p2-confirm run {run_args(e, p["params"])} --tag {e}-think-{r} >> $L 2>&1')
    lines.append('echo "$(date +%T) done" >> $L; touch runs/p2-confirm.done')
    write_jsonl("data/p2-candidates.jsonl.gz", [cands])
    Path("scripts/p2-confirm.sh").write_text("\n".join(lines) + "\n")

    # ---- text summary
    for e, name, _ in ENGINES:
        for s in ("botorch", "random"):
            pts = data[e][s]
            nf = sum(1 for p in pts if p["feasible"])
            print(f"{name:9} {s:7} trials {len(pts):2}  feasible {nf:2}  failed {sum(1 for p in pts if not p['ok']):2}  "
                  f"hypervolume {hypervolume(pts):8.0f}")
        for p in front(data[e]["botorch"] + data[e]["random"]):
            print(f"   front {p['tag']:22} first TTFT {p['t']:6.2f} s  follow-up {p['y']:6.1f} tok/s  {run_args(e, p['params'])}")
        if best.get(e):
            print(f"   constrained best (first TTFT <= {a.first_ttft_max:.0f} s): {best[e]['tag']} {best[e]['y']:.1f} tok/s")


if __name__ == "__main__":
    main()
