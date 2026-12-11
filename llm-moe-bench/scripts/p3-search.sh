#!/bin/bash
cd ~/src/llm-tuning
while pgrep -f "tune.py" > /dev/null; do sleep 15; done
L=runs/p3-search.log; rm -f runs/p3-search.done; PY=.venv/bin/python
P3="--ctx 262144 --requests 16 --warmup 4 --dataset p3-sessions.jsonl --agent-dataset p3-agent.jsonl --thinking high --sampling qwen"
head -1 p3-sessions.jsonl > p3-heat.jsonl
HEAT="--ctx 262144 --requests 4 --warmup 4 --dataset p3-heat.jsonl --thinking high --sampling qwen"
SEARCH="search --part3 --seed-trial --budget 40 --seed 0 --idle-s 90"

systemctl --user stop basalt.service
for engine in basalt strata; do
  if [ $engine = basalt ]; then E="--backend basalt --min-ceiling 207000"; START=13; H=""; R=-r2
  else E="--backend strata --model iq4"; START=14; H="--expert-cache 2005 --prefill 4096 --kv-resident 16384 --mtp-spec 0"; R=""; fi
  echo "$(date +%T) $engine heat (discarded)" >> $L
  $PY tune.py $E $HEAT --out runs/p3-heat-$engine$R run --tag heat $H >> $L 2>&1
  sleep 90
  echo "$(date +%T) $engine search" >> $L
  $PY tune.py $E $P3 --out runs/p3-search-$engine$R $SEARCH --startup $START >> $L 2>&1
done
systemctl --user start basalt.service
echo "$(date +%T) done, basalt.service $(systemctl --user is-active basalt.service)" >> $L; touch runs/p3-search.done
