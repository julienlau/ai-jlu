#!/bin/bash
cd ~/src/llm-tuning
R=${1:-p3-agent-check}
while pgrep -f "tune.py" > /dev/null; do sleep 15; done
L=runs/$R.log; rm -f runs/$R.done; PY=.venv/bin/python
P3="--ctx 262144 --requests 16 --warmup 4 --dataset p3-sessions.jsonl --agent-dataset p3-agent.jsonl --thinking high --sampling qwen"

trial() {
  local tag=$1 work=$2; shift 2
  echo "$(date +%T) $tag" >> $L
  $PY tune.py $work --out runs/$R run --tag $tag "$@" > runs/$R.$tag.out 2>&1
  cat runs/$R.$tag.out >> $L
  sleep 90
}

systemctl --user stop basalt.service
trial basalt-start "$P3 --backend basalt --min-ceiling 207000"
trial strata-start "$P3 --backend strata --model iq4" --expert-cache 2005 --prefill 4096 --kv-resident 16384 --mtp-spec 0
systemctl --user start basalt.service
echo "$(date +%T) done, basalt.service $(systemctl --user is-active basalt.service)" >> $L; touch runs/$R.done
