"""Agent 트레이스를 vLLM에 다시 보내 Prefix Caching 효과를 잰다.

에이전트 하나 = 에피소드 하나. 에이전트 안의 호출은 순서대로(앞 호출이 끝나야 다음 호출),
에이전트 C개를 동시에 돌린다. 출력 길이는 고정해서(min=max=OUT_TOK) 입력 처리(prefill) 차이만 보이게 한다.

  python bench.py --cache on --layout orig --conc 8 --tag r0
layout: orig = hr-agent 그대로(사번 줄이 시스템 프롬프트 앞쪽), user_last = 사번 줄을 사용자 메시지로 옮김
"""
import argparse, asyncio, json, time, uuid
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
from vllm.inputs import TokensPrompt

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_TOK = 32
HERE = Path(__file__).parent


def load(layout, tok):
    eps = [json.loads(l) for l in open(HERE / "traces.jsonl", encoding="utf-8")]
    out = []
    for e in eps:
        calls = []
        for msgs in e["calls"]:
            msgs = [dict(m) for m in msgs]
            if layout == "user_last":
                sys_txt = msgs[0]["content"]
                head, rest = sys_txt.split("\n", 1)            # 첫 줄 = "너는 … 오늘은 …이다. {user_line}"
                base, user_line = head.rsplit("이다. ", 1)
                msgs[0]["content"] = base + "이다.\n" + rest
                msgs[1]["content"] = f"[{user_line}]\n" + msgs[1]["content"]
            text = tok.apply_chat_template(msgs, tools=e["tools"], add_generation_prompt=True, tokenize=False)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            calls.append(ids)
        out.append({"id": e["id"], "calls": calls})
    return out


def prefix_stats(eps, block=16):
    """이론상 재사용 가능한 토큰: 앞서 보낸 어떤 프롬프트와 겹치는 가장 긴 앞부분 (vLLM처럼 block 단위로 내림)"""
    seen, total, reuse, intra = [], 0, 0, 0
    for e in eps:
        prev_in_ep = None
        for ids in e["calls"]:
            best = 0
            for p in seen:
                n = 0
                for a, b in zip(p, ids):
                    if a != b: break
                    n += 1
                best = max(best, n)
            if prev_in_ep is not None:
                n = 0
                for a, b in zip(prev_in_ep, ids):
                    if a != b: break
                    n += 1
                intra += n // block * block
            total += len(ids); reuse += best // block * block
            seen.append(ids); prev_in_ep = ids
    return {"prompt_tokens": total, "reusable_tokens": reuse, "reusable_frac": reuse / total,
            "reusable_from_same_agent": intra}


async def run_agent(engine, ep, sp, rec, gap=0.0):
    for k, ids in enumerate(ep["calls"]):
        if k and gap:
            await asyncio.sleep(gap)  # 도구 실행 시간: 이 동안 GPU는 다른 에이전트를 처리하고, 이 에이전트의 KV는 밀려날 수 있다
        t0 = time.perf_counter(); ttft = None
        async for o in engine.generate(TokensPrompt(prompt_token_ids=ids), sp, request_id=str(uuid.uuid4())):
            if ttft is None and o.outputs and o.outputs[0].token_ids:
                ttft = time.perf_counter() - t0
        rec.append({"ep": ep["id"], "k": k, "in": len(ids), "ttft": ttft, "e2e": time.perf_counter() - t0,
                    "cached": getattr(o, "num_cached_tokens", None)})


async def main_async(a):
    tok = AutoTokenizer.from_pretrained(MODEL)
    eps = load(a.layout, tok)
    stats = prefix_stats(eps)
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=MODEL, dtype="float16", enable_prefix_caching=(a.cache == "on"),
        gpu_memory_utilization=0.85, max_model_len=a.max_len, seed=0, disable_log_requests=True,
        num_gpu_blocks_override=a.kv_blocks))
    sp = SamplingParams(max_tokens=OUT_TOK, min_tokens=OUT_TOK, temperature=0)
    # 워밍업 (CUDA graph·커널 준비, 캐시에는 남지 않게 다른 내용)
    async for _ in engine.generate(TokensPrompt(prompt_token_ids=list(range(100, 400))), sp, request_id="warm"):
        pass
    if a.cache == "on":
        await engine.reset_prefix_cache()
    rec, sem = [], asyncio.Semaphore(a.conc)

    async def guarded(ep):
        async with sem:
            await run_agent(engine, ep, sp, rec, a.gap)

    t0 = time.perf_counter()
    await asyncio.gather(*(guarded(ep) for ep in eps))
    wall = time.perf_counter() - t0
    ttft = np.array([r["ttft"] for r in rec]); e2e = np.array([r["e2e"] for r in rec])
    summ = {"cache": a.cache, "layout": a.layout, "conc": a.conc, "tag": a.tag, "calls": len(rec),
            "wall_s": wall, "calls_per_s": len(rec) / wall, "prompt_tok_per_s": stats["prompt_tokens"] / wall,
            "ttft_p50": float(np.median(ttft)), "ttft_p90": float(np.percentile(ttft, 90)),
            "e2e_p50": float(np.median(e2e)), "kv_blocks": a.kv_blocks, "gap": a.gap,
            "measured_hit_frac": sum(r["cached"] or 0 for r in rec) / sum(r["in"] for r in rec), **stats}
    out = HERE / "results"; out.mkdir(exist_ok=True)
    name = f"{a.cache}_{a.layout}_c{a.conc}" + (f"_kv{a.kv_blocks}" if a.kv_blocks else "") + (f"_gap{a.gap:g}" if a.gap else "") + f"_{a.tag}"
    json.dump({"summary": summ, "records": rec}, open(out / f"{name}.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", choices=["on", "off"], required=True)
    p.add_argument("--layout", choices=["orig", "user_last"], default="orig")
    p.add_argument("--conc", type=int, default=1)
    p.add_argument("--max-len", type=int, default=16384)
    p.add_argument("--kv-blocks", type=int, default=None, help="KV cache 블록 수 고정 (16토큰/블록). 없으면 남는 메모리 전부")
    p.add_argument("--gap", type=float, default=0.0, help="호출 사이 도구 실행 시간(초)")
    p.add_argument("--tag", default="r0")
    asyncio.run(main_async(p.parse_args()))
