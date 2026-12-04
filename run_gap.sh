#!/bin/bash
# 도구 실행 간격(gap) × 동시 에이전트 수 × KV 용량. 캐시 켬, 원래 배치.
# 가설(실행 전 기록): 간격이 있으면 같은 GPU로 더 많은 에이전트를 동시에 돌릴 수 있지만, 살아 있는 에이전트의 대화가 모두
# KV 자리를 차지하므로, 용량이 작을 때(6.5만) 에이전트 수를 늘리면 hit rate가 떨어지고, 용량이 클 때(15.6만)는 덜 떨어진다.
set -u
cd "$(dirname "$0")"; mkdir -p logs
PY=~/anaconda3/envs/kvbench/bin/python
for rep in r0 r1 r2; do
  for gap in 0 2; do
    for conc in 16 32; do
      for kv in 4096 9755; do
        name=on_orig_c${conc}_kv${kv}$([ $gap != 0 ] && echo _gap$gap)_${rep}
        [ -f results/$name.json ] && continue
        echo "== $name $(date +%T)"
        CUDA_VISIBLE_DEVICES=0 $PY bench.py --cache on --conc $conc --kv-blocks $kv --gap $gap --max-len 32768 --tag $rep \
          > logs/$name.log 2>&1 || { echo "FAILED $name"; tail -5 logs/$name.log; }
      done
    done
  done
done
echo done $(date +%T)
