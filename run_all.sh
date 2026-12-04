#!/bin/bash
# 조건 전체를 GPU 0에서 순서대로 돌린다. 결과: results/*.json, 로그: logs/
set -u
cd "$(dirname "$0")"; mkdir -p logs
PY=~/anaconda3/envs/kvbench/bin/python
for rep in r0 r1 r2; do
  for conc in 1 8; do
    for cache in off on; do
      for layout in orig user_last; do
        [ "$cache" = off ] && [ "$layout" = user_last ] && continue  # 캐시가 꺼지면 배치 차이 없음
        name=${cache}_${layout}_c${conc}_${rep}
        [ -f results/$name.json ] && continue
        echo "== $name $(date +%T)"
        CUDA_VISIBLE_DEVICES=0 $PY bench.py --cache $cache --layout $layout --conc $conc --max-len 32768 --tag $rep \
          > logs/$name.log 2>&1 || { echo "FAILED $name"; tail -5 logs/$name.log; }
      done
    done
  done
done
echo done $(date +%T)
