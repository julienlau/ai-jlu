#!/bin/bash
cd ~/src/llm-tuning
R=${1:-p3-calibration}
while pgrep -f "tune.py" > /dev/null; do sleep 15; done
L=runs/$R.log; rm -f runs/$R.done; PY=.venv/bin/python
THINK="--thinking high --sampling qwen"
P2="--backend strata --ctx 131072 --requests 12 --warmup 1 --dataset review-sessions-think-budget.jsonl $THINK"
P2SET="--expert-cache 3100 --prefill 8192 --mtp-spec 0 --pool-workers 4"
P3="--ctx 262144 --requests 40 --warmup 4 --dataset agent-sessions-think-budget.jsonl $THINK"

trial() {
  local tag=$1 work=$2; shift 2
  echo "$(date +%T) $tag" >> $L
  $PY tune.py $work --out runs/$R run --tag $tag "$@" > runs/$R.$tag.out 2>&1
  cat runs/$R.$tag.out >> $L
  sleep 90
}

systemctl --user stop basalt.service
for r in 1 2 3; do
  trial iq2-p2best-$r "$P2 --model iq2" $P2SET
  trial iq4-p2best-$r "$P2 --model iq4" $P2SET
done
trial basalt-start "$P3 --backend basalt --min-ceiling 202535"
trial strata-start "$P3 --backend strata --model iq4" --expert-cache 2005 --prefill 4096 --kv-resident 16384 --mtp-spec 0
systemctl --user start basalt.service
echo "$(date +%T) done, basalt.service $(systemctl --user is-active basalt.service)" >> $L; touch runs/$R.done
