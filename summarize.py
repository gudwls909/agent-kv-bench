"""results/*.json → 조건별 평균 ± 표준편차 표 (반복 r0~r2)"""
import json, glob, statistics as st
from collections import defaultdict

rows = defaultdict(list)
for f in glob.glob("results/*_r[0-9].json"):
    s = json.load(open(f))["summary"]
    rows[(s["conc"], s["cache"], s["layout"])].append(s)


def ms(xs, scale=1.0, fmt="{:.2f}"):
    xs = [x * scale for x in xs]
    return fmt.format(st.mean(xs)) + (" ± " + fmt.format(st.stdev(xs)) if len(xs) > 1 else "")


print("| 동시 에이전트 | 캐시 | 배치 | n | 처리량 (호출/s) | 프롬프트 토큰/s | TTFT p50 (s) | TTFT p90 (s) | 전체 시간 (s) |")
print("|---|---|---|---|---|---|---|---|---|")
for key in sorted(rows):
    r = rows[key]
    print(f"| {key[0]} | {key[1]} | {key[2]} | {len(r)} | {ms([x['calls_per_s'] for x in r])} | "
          f"{ms([x['prompt_tok_per_s'] for x in r], fmt='{:.0f}')} | {ms([x['ttft_p50'] for x in r], fmt='{:.3f}')} | "
          f"{ms([x['ttft_p90'] for x in r], fmt='{:.3f}')} | {ms([x['wall_s'] for x in r], fmt='{:.1f}')} |")

print()
for conc in sorted({k[0] for k in rows}):
    off, on = rows.get((conc, "off", "orig")), rows.get((conc, "on", "orig"))
    if off and on:
        a = st.mean(x["calls_per_s"] for x in on) / st.mean(x["calls_per_s"] for x in off)
        b = st.mean(x["ttft_p50"] for x in off) / st.mean(x["ttft_p50"] for x in on)
        print(f"동시 {conc}: 캐시 켜면 처리량 {a:.2f}배, TTFT p50 {b:.2f}배 빨라짐")
