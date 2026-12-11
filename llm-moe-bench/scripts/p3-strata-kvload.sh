#!/bin/bash
cd ~/src/llm-tuning
R=${1:-p3-kvload-strata-iq4}
while pgrep -f "tune.py" > /dev/null; do sleep 15; done
L=runs/$R.log; rm -f runs/$R.done; PY=.venv/bin/python
LOAD="--backend strata --model iq4 --ctx 262144 --load-only"

trial() {
  local tag=$1; shift
  echo "$(date +%T) $tag" >> $L
  $PY tune.py $LOAD --out runs/$R run --tag $tag "$@" > runs/$R.$tag.out 2>&1
  cat runs/$R.$tag.out >> $L
  sleep 15
  grep -q '"ok": true' runs/$R.$tag.out
}

systemctl --user stop basalt.service
for n in 32768 65536 131072 196608 262144; do trial kv$n-off --kv-resident $n || break; done
for n in 65536 131072 196608 262144; do trial kv$n-mtp3 --kv-resident $n --mtp-spec 3 || break; done
systemctl --user start basalt.service
echo "$(date +%T) done, basalt.service $(systemctl --user is-active basalt.service)" >> $L; touch runs/$R.done
