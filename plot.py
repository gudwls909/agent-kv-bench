"""KV cache 용량 실험 그래프 → capacity.png"""
import json, glob, statistics as st
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK JP"

G = defaultdict(list)
for f in glob.glob("results/*_c16_kv*_r*.json"):
    s = json.load(open(f))["summary"]; G[(s["kv_blocks"], s["cache"])].append(s)
kvs = sorted({k for k, c in G if c == "on"})
tok = [k * 16 / 1000 for k in kvs]
m = lambda k, c, key: st.mean(x[key] for x in G[(k, c)])
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].plot(tok, [100 * m(k, "on", "measured_hit_frac") for k in kvs], "o-", color="#2b5fb3")
ax[0].set(xlabel="KV cache 용량 (천 토큰)", ylabel="prefix cache hit rate (%)", ylim=(0, 100), title="재사용률")
ax[1].plot(tok, [m(k, "on", "calls_per_s") for k in kvs], "o-", color="#2b5fb3", label="Prefix Caching 켬")
off = sorted(k for k, c in G if c == "off")
ax[1].plot([k * 16 / 1000 for k in off], [m(k, "off", "calls_per_s") for k in off], "s--", color="#999", label="끔")
ax[1].set(xlabel="KV cache 용량 (천 토큰)", ylabel="처리량 (LLM 호출/초)", ylim=(0, 5.5), title="처리량")
for a in ax:
    a.axvline(16 * 4.04, color="#c33", lw=0.8, ls=":")
    a.grid(alpha=.3)
ax[0].text(16 * 4.04 + 3, 20, "동시 16 × 평균 입력\n4.0천 토큰", color="#c33", fontsize=8)
ax[1].legend(fontsize=8, loc="lower right")
fig.suptitle("동시 에이전트 16개, Qwen2.5-1.5B, RTX 2080 Ti (3회 평균, 표준편차는 점보다 작음)", fontsize=9)
fig.tight_layout(); fig.savefig("capacity.png", dpi=160)
