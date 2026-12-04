#!/bin/bash
# KV cache 용량(블록 수, 16토큰/블록)을 바꿔 가며 동시 에이전트 16개로 잰다. 9755 = 2080 Ti에서 남는 메모리 전부.
set -u
cd "$(dirname "$0")"; mkdir -p logs
PY=~/anaconda3/envs/kvbench/bin/python
for rep in r0 r1 r2; do
  for kv in 2048 3072 4096 6144 9755; do
    for cache in on off; do
      [ "$cache" = off ] && [ "$kv" != 9755 ] && [ "$kv" != 2048 ] && continue
      name=${cache}_orig_c16_kv${kv}_${rep}
      [ -f results/$name.json ] && continue
      echo "== $name $(date +%T)"
      CUDA_VISIBLE_DEVICES=0 $PY bench.py --cache $cache --conc 16 --kv-blocks $kv --max-len 32768 --tag $rep \
        > logs/$name.log 2>&1 || { echo "FAILED $name"; tail -5 logs/$name.log; }
    done
  done
done
echo done $(date +%T)
