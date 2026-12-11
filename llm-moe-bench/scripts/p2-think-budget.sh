#!/bin/bash
# Part 2, thinking on with the same per-turn thinking budget on both engines (reasoning_budget_tokens = cap less an
# answer reserve, review-sessions-think-budget.jsonl), effort high, Qwen sampling; each engine's best setting, 2 runs
# each, interleaved. Replaces the unbudgeted thinking runs, where llama.cpp thought to the cap and never answered.
cd ~/src/llm-tuning
L=runs/p2-confirm.log; rm -f runs/p2-think-budget.done; PY=.venv/bin/python
W="--model iq2 --ctx 131072 --requests 12 --warmup 1 --dataset review-sessions-think-budget.jsonl --thinking high --sampling qwen"
for r in 1 2; do
  echo "$(date +%T) strata thinking-budget $r" >> $L
  $PY tune.py --backend strata $W --out runs/p2-confirm run --expert-cache 3100 --prefill 8192 --mtp-spec 0 --pool-workers 4 --tag strata-think-b-$r >> $L 2>&1
  echo "$(date +%T) llama thinking-budget $r" >> $L
  $PY tune.py --backend llama $W --out runs/p2-confirm run --n-cpu-moe 40 --kv-type q8_0 --ubatch-log2 11 --threads 8 --threads-batch 8 --load-mode none --moe-cache-mib 2000 --moe-cache-cpu-share 0.0 --mtp-spec 0 --tag llama-think-b-$r >> $L 2>&1
done
echo "$(date +%T) done" >> $L; touch runs/p2-think-budget.done
