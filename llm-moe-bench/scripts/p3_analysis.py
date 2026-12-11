#!/usr/bin/env python3
"""Part 3 analysis: both searches on one chart, their Pareto fronts and the setting each search repeated.

usage: python3 scripts/p3_analysis.py      (run from the bench folder, after sync_runs.sh)

Reads data/p3-search-basalt-r2/trials.jsonl.gz and data/p3-search-strata/trials.jsonl.gz. Objectives: follow-up output
tok/s of the review sessions (up), first-turn TTFT of the 54k review prompt (down). Feasible, as tune.py's part 3
search counts it: the trial ran, Strata kept its MTP draft layer, every follow-up TTFT <= 5 s, and agent decode at
150k to 200k context at most 10% below the start trial's. Writes figures/p3-pareto.png and prints the article figures.
Then reads data/p3-final-basalt-abl/trials.jsonl.gz and prints each arm of the final run: abliterated pack with two slots,
abliterated pack with one slot, official pack with one slot, all at trial t036's setting.
"""
import json, statistics as st
import matplotlib.pyplot as plt

from p2_analysis import BLUE, INK, INK2, FOLLOWUP_TTFT_MAX, front
from store import read_jsonl

PURPLE = "#8a4fd6"
AGENT_DROP_MAX = 0.10
ENGINES = [("basalt", "p3-search-basalt-r2", "Basalt, NVFP4", PURPLE),
           ("strata", "p3-search-strata", "Strata, IQ4_XS", BLUE)]
ADOPTED = "basalt"   # the engine whose highest follow-up trial became the setting the article runs
FINAL_RUN = "p3-final-basalt-abl"
FINAL_ARMS = [("abl2", "abliterated, 2 slots"), ("abl", "abliterated, 1 slot"), ("off", "official, 1 slot")]
FINAL_METRICS = [("followup_out_tps", "follow-up tok/s", 1), ("first_ttft_p50_s", "first-turn s", 2),
                 ("agent_decode_tps", "agent decode tok/s", 1), ("session_out_tps", "session tok/s", 1)]
FINAL_ENGINE = ("slots", "ceiling", "kv_pool_gib", "expert_cache", "slots_vram_gib")


def repeated(engine, r):
    p, u = r["params"], r.get("engine_used") or {}
    if engine == "basalt":
        return p["drafter"] == "mtp" and p["spec"] == 8 and p["vram_reserve_mib"] == 300
    return (p["mtp_spec"] == 3 and p["kv_resident"] == 16384 and u.get("prefill_chunk") == 4096
            and p["pool_workers"] is None and p["suffix_draft"] is None)


def load(engine, run):
    rows = read_jsonl(f"data/{run}/trials.jsonl.gz")
    ref = rows[0]["metrics"]["agent_decode_tps"]
    out = []
    for i, r in enumerate(rows):
        m = r.get("metrics") or {}
        ran = bool(r["ok"] and m.get("agent_decode_tps") is not None)
        dropped = bool((r.get("engine_used") or {}).get("mtp_dropped"))
        feas = (ran and not dropped and m["followup_ttft_max_s"] <= FOLLOWUP_TTFT_MAX
                and m["agent_decode_tps"] >= (1 - AGENT_DROP_MAX) * ref)
        out.append({"i": i, "tag": r["tag"], "ran": ran, "dropped": dropped, "feasible": feas, "m": m,
                    "y": m.get("followup_out_tps"), "t": m.get("first_ttft_p50_s"), "a": m.get("agent_decode_tps"),
                    "rep": ran and repeated(engine, r), "params": r["params"], "used": r.get("engine_used") or {}})
    return out, ref


def spread(vals, digits=1):
    return f"median {st.median(vals):.{digits}f}, {min(vals):.{digits}f} to {max(vals):.{digits}f}"


def final_run():
    rows = read_jsonl(f"data/{FINAL_RUN}/trials.jsonl.gz")
    print(f"== final run ({FINAL_RUN}), t036's setting")
    for arm, name in FINAL_ARMS:
        rs = [r for r in rows if r["tag"].rsplit("-", 1)[0] == arm]
        ran = [r for r in rs if r["ok"]]
        logs = sorted({json.dumps({k: r["engine_used"].get(k) for k in FINAL_ENGINE}) for r in ran})
        print(f" {name}: {len(ran)} of {len(rs)} trials ran, start log {', '.join(logs)}")
        for key, label, digits in FINAL_METRICS:
            print(f"   {label}: {spread([r['metrics'][key] for r in ran], digits)}")


def main():
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for engine, run, name, col in ENGINES:
        pts, ref = load(engine, run)
        feas = [p for p in pts if p["feasible"]]
        ax.scatter([p["t"] for p in feas], [p["y"] for p in feas], s=26, color=col, alpha=0.8, linewidths=0,
                   label=f"{name}, feasible trials")
        bad = [p for p in pts if p["ran"] and not p["feasible"]]
        ax.scatter([p["t"] for p in bad], [p["y"] for p in bad], s=26, facecolors="none", edgecolors=col,
                   linewidths=1.0, alpha=0.6, label=f"{name}, failed a constraint")
        fr = front(pts)
        ax.step([p["t"] for p in fr], [p["y"] for p in fr], where="post", color=col, linewidth=2)
        rep = [p for p in pts if p["rep"] and p["feasible"]]
        mt, my = st.median(p["t"] for p in rep), st.median(p["y"] for p in rep)
        ax.plot(mt, my, marker="D", ms=9, color=col, mec="white", mew=1.5)
        ax.annotate(f"median of {len(rep)} trials: {my:.0f} tok/s, {mt:.1f} s", (mt, my), xytext=(10, 6),
                    textcoords="offset points", fontsize=8, color=INK)
        s0 = pts[0]
        ax.annotate("start", (s0["t"], s0["y"]), xytext=(8, -12), textcoords="offset points", fontsize=8, color=INK2)
        best = max(feas, key=lambda p: p["y"])
        if engine == ADOPTED:   # only the setting the article runs gets a ring; other engines' best is stdout only
            ax.plot(best["t"], best["y"], marker="o", ms=13, mfc="none", mec=col, mew=1.8)
            ax.annotate(f"t{best['i']:03d}, adopted setting", (best["t"], best["y"]), xytext=(13, 0),
                        textcoords="offset points", fontsize=8, color=INK, va="center")

        print(f"== {name} ({run})")
        print(f" trials {len(pts)}, ran {sum(p['ran'] for p in pts)}, MTP dropped {sum(p['dropped'] for p in pts)}, "
              f"feasible {len(feas)}; agent reference {ref:.1f} tok/s, limit {(1 - AGENT_DROP_MAX) * ref:.1f}")
        print(" infeasible:", ", ".join(f"t{p['i']:03d}" + (" (no run)" if not p["ran"] else " (MTP dropped)" if p["dropped"]
                                         else f" (agent {p['a']:.1f})") for p in pts if not p["feasible"]))
        print(f" start t000: follow-up {s0['y']:.1f}, first {s0['t']:.2f} s, agent {s0['a']:.1f}, "
              f"session {s0['m']['session_out_tps']:.1f}, experts {s0['used'].get('expert_cache')}")
        print(" front:")
        for p in fr:
            print(f"   t{p['i']:03d} follow-up {p['y']:.1f} first {p['t']:.2f} s agent {p['a']:.1f} "
                  f"session {p['m']['session_out_tps']:.1f} used {p['used']} params {p['params']}")
        print(f" repeated setting, {len(rep)} feasible trials of {sum(p['rep'] for p in pts)}:")
        for k, lab in (("y", "follow-up tok/s"), ("t", "first-turn s"), ("a", "agent decode tok/s")):
            print(f"   {lab}: {spread([p[k] for p in rep])}")
        print(f"   session tok/s: {spread([p['m']['session_out_tps'] for p in rep])}")
        print(f"   experts in cache: {spread([p['used']['expert_cache'] for p in rep])}")
        print(f" highest follow-up: t{best['i']:03d} {best['y']:.1f} at {best['t']:.2f} s")
    ax.set_xlabel("first-turn time to first token, 54k-token review prompt (s), lower is better")
    ax.set_ylabel("follow-up output (tokens/s), higher is better")
    ax.set_title("256k context, thinking on, review sessions: 40 trials per engine", fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.savefig("figures/p3-pareto.png")
    final_run()


if __name__ == "__main__":
    main()
