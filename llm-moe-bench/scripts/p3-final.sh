#!/bin/bash
cd ~/src/llm-tuning
while pgrep -f "tune.py" > /dev/null; do sleep 15; done
L=runs/p3-final.log; rm -f runs/p3-final.done; PY=.venv/bin/python; OUT=runs/p3-final-basalt-abl
P3="--ctx 262144 --requests 16 --warmup 4 --dataset p3-sessions.jsonl --agent-dataset p3-agent.jsonl --thinking high --sampling qwen"
HEAT="--ctx 262144 --requests 4 --warmup 4 --dataset p3-heat.jsonl --thinking high --sampling qwen"
E="--backend basalt --min-ceiling 207000"
T036="run --pool-workers 19 --adapt-every 3 --adapt-swaps 12 --adapt-decay 0.95 --prefill-cpu-share 1.0 --drafter mtp --spec 8 --kv-resident 0 --vram-reserve-mib 300"
ABL=$HOME/llm-models/basalt/Qwen4-35B-A3B-abliterated-NVFP4.basalt
OFF=$HOME/llm-models/basalt/Qwen4-35B-A3B-NVFP4.basalt
head -1 p3-sessions.jsonl > p3-heat.jsonl

systemctl --user stop basalt.service
echo "$(date +%T) heat (discarded)" >> $L
$PY tune.py $E --model $ABL $HEAT --out runs/p3-heat-final $T036 --tag heat >> $L 2>&1
for i in 0 1 2; do
  for arm in abl2 abl off; do
    sleep 90
    [ $arm = off ] && M=$OFF || M=$ABL
    [ $arm = abl2 ] && N=2 || N=1
    echo "$(date +%T) $arm-$i" >> $L
    $PY tune.py $E --model $M $P3 --out $OUT $T036 --max-running $N --tag $arm-$i >> $L 2>&1
  done
done
systemctl --user start basalt.service
echo "$(date +%T) done, basalt.service $(systemctl --user is-active basalt.service)" >> $L; touch runs/p3-final.done
