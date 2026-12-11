#!/bin/bash
cd ~/src/llm-tuning
R=${1:-p3-load-strata-iq4}
while pgrep -f "tune.py" > /dev/null; do sleep 15; done
L=runs/$R.log; rm -f runs/$R.done; PY=.venv/bin/python
F=Qwen4-35B-A3B-abliterated-UD-IQ4_XS
G=~/src/strata-data/models/sc117-ud-iq4_xs
P=~/src/strata-data/models/qwen4-35b-a3b/prepared
mkdir -p $G $P/UD-IQ4_XS
for s in 1 2; do ln -f ~/gguf/$F-0000$s-of-00002.gguf $G/; done
[ -d $P/UD-IQ4_XS/mtp-rt ] || cp -a $P/UD-IQ3_XXS/mtp-rt $P/UD-IQ4_XS/
echo "$(date +%T) strata install, basalt.service stopped so setup sees the whole card" >> $L
systemctl --user stop basalt.service
~/.local/bin/strata install --family qwen4-35b-a3b --model UD-IQ4_XS --gguf-dir $G \
  --gguf-file shard1=$G/$F-00001-of-00002.gguf --gguf-file shard2=$G/$F-00002-of-00002.gguf \
  --custom-label sc117-abliterated-UD-IQ4_XS --context 262144 --kv int8 --mtp on --loop off --vision no \
  --effort off --yes --no-start > runs/strata-setup-iq4-mtp.log 2>&1
echo "$(date +%T) strata install exit $?" >> $L
systemctl --user start basalt.service
W="--backend strata --model iq4 --ctx 262144 --dataset review-sessions.jsonl --requests 12 --warmup 1"
echo "$(date +%T) strata iq4 fit" >> $L
$PY tune.py $W --out runs/$R run --fit --tag strata-iq4-fit >> $L 2>&1
echo "$(date +%T) strata iq4 fit mtp 3" >> $L
$PY tune.py $W --out runs/$R run --fit --mtp-spec 3 --tag strata-iq4-fit-mtp3 >> $L 2>&1
echo "$(date +%T) done, basalt.service $(systemctl --user is-active basalt.service)" >> $L; touch runs/$R.done
