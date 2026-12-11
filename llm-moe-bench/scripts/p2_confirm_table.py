#!/usr/bin/env python3
"""Part 2 confirmation table: each candidate's repeats, mean and range (run from the bench folder after sync_runs.sh).

usage: python3 scripts/p2_confirm_table.py      reads data/p2-confirm/trials.jsonl.gz (tags <engine>-<candidate>-<repeat>)
"""
from collections import defaultdict

from store import read_jsonl

COLS = [("first_ttft_p50_s", "first TTFT s", 2), ("followup_ttft_max_s", "follow-up TTFT max s", 2),
        ("followup_out_tps", "follow-up tok/s", 1), ("session_out_tps", "session tok/s", 1),
        ("decode_p50", "decode p50", 1), ("output_sequence_length_avg", "mean output tokens", 0),
        ("reasoning_share", "reasoning share", 2)]


def main():
    groups, failed = defaultdict(list), []
    for r in read_jsonl("data/p2-confirm/trials.jsonl.gz"):
        key = r["tag"].rsplit("-", 1)[0]
        if r.get("ok") and (r.get("metrics") or {}).get("followup_out_tps") is not None:
            groups[key].append(r["metrics"])
        else:
            failed.append((r["tag"], r.get("reason")))
    print("| Candidate | n | " + " | ".join(c[1] for c in COLS) + " |")
    print("|---" * (len(COLS) + 2) + "|")
    for key, ms in groups.items():
        cells = []
        for k, _, nd in COLS:
            v = [m[k] for m in ms if m.get(k) is not None]
            if not v:
                cells.append("")
                continue
            mean = sum(v) / len(v)
            cells.append(f"{mean:.{nd}f}" + (f" ({min(v):.{nd}f} to {max(v):.{nd}f})" if len(v) > 1 else ""))
        print(f"| {key} | {len(ms)} | " + " | ".join(cells) + " |")
    for t, why in failed:
        print(f"failed: {t} {why}")


if __name__ == "__main__":
    main()
