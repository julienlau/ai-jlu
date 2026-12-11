#!/bin/bash
cd ~/src/llm-tuning
R=${1:-p3-smoke-basalt}
while pgrep -f "tune.py" > /dev/null; do sleep 15; done
L=runs/p3-smoke.log; rm -f runs/p3-smoke.done; PY=.venv/bin/python
W="--ctx 262144 --dataset review-sessions.jsonl --requests 12 --warmup 1"
echo "$(date +%T) basalt config" >> $L
$PY tune.py --backend basalt $W --out runs/$R run --tag basalt-config >> $L 2>&1
echo "$(date +%T) basalt mtp 4" >> $L
$PY tune.py --backend basalt $W --out runs/$R run --drafter mtp --spec 4 --tag basalt-mtp4 >> $L 2>&1
echo "$(date +%T) done, basalt.service $(systemctl --user is-active basalt.service)" >> $L; touch runs/p3-smoke.done
