"""hr-agent 실행 기록으로 LLM 호출 단위의 Agent 트레이스를 다시 만든다.

저장된 결과에는 메시지 전문이 없고 도구 호출 순서(steps)와 읽은 조문(seen)만 있다. 그래서:
- 시스템 프롬프트와 도구 스키마는 hr-agent 코드 그대로.
- search_documents 결과 = 질문으로 BM25 상위 5개 (실제 Agent의 검색어 대신 질문을 씀, API 호출 없음).
- get_article 결과 = seen 중 아직 안 보여 준 조문 하나.
- 직원 정보·휴가 내역 = 가짜 HR DB 실제 값.
- 각 LLM 호출 = 그때까지의 대화 전체 (Agent는 매 단계 전체 기록을 다시 보낸다).
실행: conda run -n hr-agent python build_traces.py  →  traces.jsonl
"""
import json, sys
from pathlib import Path

HR = Path.home() / "code/hr-agent"
sys.path.insert(0, str(HR))
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402
from hr import agent, hrdb, corpus  # noqa: E402
from hr.retrieval import Retriever  # noqa: E402
from hr.tools import make_tools, fmt  # noqa: E402

OUT = Path(__file__).with_name("traces.jsonl")


def main():
    con = hrdb.connect()
    ret = Retriever("bm25")
    by_id = {c["id"]: c for c in ret.chunks}
    qs = {}
    for split in ("dev", "heldout"):
        for line in open(HR / f"data/eval/{split}.jsonl", encoding="utf-8"):
            q = json.loads(line); qs[q["id"]] = q
    runs = json.load(open(HR / "eval/results/agent_v2_dev.json")) + json.load(open(HR / "eval/results/agent_v2_r0_heldout.json"))
    n = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for r in runs:
            q = qs[r["id"]]
            uid = q.get("user") or q.get("user_id") or q.get("employee")
            tools, _ = make_tools(ret, con, uid)
            schemas = [convert_to_openai_tool(t) for t in tools + [agent.submit_answer]]
            user_line = f"질문한 직원 사번: {uid}." if uid else "질문한 직원은 확인되지 않았다."
            msgs = [{"role": "system", "content": agent.SYSTEM.format(today=hrdb.TODAY.isoformat(), user_line=user_line)},
                    {"role": "user", "content": q["question"]}]
            shown, calls = set(), []
            for i, step in enumerate(r["steps"]):
                calls.append([dict(m) for m in msgs])  # 이 단계에서 LLM이 받은 입력
                args = {}
                if step == "search_documents":
                    args = {"query": q["question"]}
                    docs = ret.search(q["question"], 5); shown.update(d["id"] for d in docs)
                    out = "\n\n".join(fmt(d) for d in docs)
                elif step == "get_article":
                    cid = next((s for s in r["seen"] if s not in shown and s in by_id), None)
                    args = {"reference": cid or "근로기준법 제60조"}
                    if cid: shown.add(cid)
                    out = fmt(by_id[cid]) if cid else "찾을 수 없는 조문"
                elif step in ("get_my_employee_info", "list_my_leave_requests"):
                    out = next(t for t in tools if t.name == step).invoke({})
                elif step == "request_my_leave":
                    args = {"leave_type": "연차", "start_date": "2026-12-10", "days": 1}
                    out = "신청됨 (재현용 값)"
                else:  # submit_answer: 마지막 호출, 결과 메시지는 필요 없음
                    break
                cid_ = f"call_{i}"
                msgs.append({"role": "assistant", "content": "", "tool_calls": [
                    {"id": cid_, "type": "function", "function": {"name": step, "arguments": json.dumps(args, ensure_ascii=False)}}]})
                msgs.append({"role": "tool", "tool_call_id": cid_, "content": str(out)})
            f.write(json.dumps({"id": r["id"], "user": uid, "tools": schemas, "calls": calls}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} episodes, {sum(len(json.loads(l)['calls']) for l in open(OUT))} LLM calls -> {OUT}")


if __name__ == "__main__":
    main()
