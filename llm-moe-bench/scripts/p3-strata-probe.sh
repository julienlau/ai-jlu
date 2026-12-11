#!/bin/bash
cd ~/src/llm-tuning
R=${1:-p3-probe-strata-iq4}
while pgrep -f "tune.py" > /dev/null; do sleep 15; done
L=runs/$R.log; rm -f runs/$R.done; PY=.venv/bin/python
EL=~/src/strata/strata-qwen4-35b-a3b-custom-sc117-abliterated-ud-iq4-xs.log
SESSIONS="--backend strata --model iq4 --ctx 262144 --dataset review-sessions.jsonl --requests 12 --warmup 1"
PROBE="--backend strata --model iq4 --ctx 262144 --dataset review-sessions.jsonl --requests 4 --warmup 1"

trial() {
  local tag=$1 work=$2; shift 2
  echo "$(date +%T) $tag" >> $L
  local n=$(wc -l < $EL)
  $PY tune.py $work --out runs/$R run --tag $tag "$@" > runs/$R.$tag.out 2>&1
  cat runs/$R.$tag.out >> $L
  tail -n +$((n + 1)) $EL > runs/$R/$tag/engine.log
  sleep 90
  grep -q '"ok": true' runs/$R.$tag.out
}

systemctl --user stop basalt.service
trial fit-off "$SESSIONS" --fit
trial cache1428-off "$SESSIONS" --expert-cache 1428
trial fit-mtp3 "$SESSIONS" --fit --mtp-spec 3
trial fit-mtp3-nosuffix "$PROBE" --mtp-spec 3 --suffix-draft 0
for n in 2300 2600 2900; do trial cache$n-off "$PROBE" --expert-cache $n || break; done
for n in 1700 2000 2300; do trial cache$n-mtp3 "$PROBE" --expert-cache $n --mtp-spec 3 || break; done
systemctl --user start basalt.service
echo "$(date +%T) done, basalt.service $(systemctl --user is-active basalt.service)" >> $L; touch runs/$R.done
