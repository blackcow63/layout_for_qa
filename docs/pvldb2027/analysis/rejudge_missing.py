"""Fill judge verdicts that failed during a run (HTTP 429 / empty response), same 5 open models, same prompt.

Never edits a details file. Writes an overlay per method:
  data/benchmark_all/_openpanel/pvldb/panel_fill/<method_key>.json  = {query_id: {judge_key: score}}
ladder_compare.py merges the overlay before averaging, so every answer is scored by all 5 judges.

  py -3 -u rejudge_missing.py                 # new runs + existing methods with gaps
  py -3 -u rejudge_missing.py stc_multirow    # one method key
"""
import ast
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import common as C  # safe env (Drive off, dataset guarded), imports eval_rag
from common import eval_rag as E

B = C.B
FILL = os.path.join(C.OUT, "panel_fill")
os.makedirs(FILL, exist_ok=True)

SOURCES = {
    "stc_multirow": os.path.join(C.OUT, "stc_multirow_details.json"),
    "rules": os.path.join(C.OUT, "rules_details.json"),
}
for d in ["_humaneval", "_humaneval_fullcorpus", "_humaneval_oracle"]:
    for k in json.load(open(os.path.join(B, d, "rag_eval_details.json"), encoding="utf-8")):
        SOURCES[k.split("/")[0]] = os.path.join(B, d, "rag_eval_details.json")  # last wins, as in ladder_compare

JUDGES = [f"{p}/{m}" for p, m in E.JUDGE_MODELS]


def rows_of(key):
    d = json.load(open(SOURCES[key], encoding="utf-8"))
    return [r for k, rows in d.items() if k.split("/")[0] == key for r in rows]


def verdict(r):
    v = r.get("judge_verdict")
    return (ast.literal_eval(v) if isinstance(v, str) else v) or {}


def _call_open_budget(prompt, model, max_tokens):
    """Same request as eval_rag._call_open, only with a larger output budget.
    qwen3.7-flash is served as a reasoning model: with 256 tokens the reasoning trace
    ends the call before the digit (finish_reason=length, content=None). Dropping those
    calls biases the panel up, because long reasoning happens on the hard answers."""
    import requests
    r = requests.post(E._open_judge_base_url().rstrip("/") + "/chat/completions",
                      headers={"Authorization": f"Bearer {E._open_judge_api_key()}",
                               "Content-Type": "application/json"},
                      json={"model": model, "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": max_tokens, "temperature": 0, "provider": {"sort": "throughput"}},
                      timeout=180)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:120]}")
    msg = (r.json().get("choices") or [{}])[0].get("message", {}).get("content")
    if not msg:
        raise RuntimeError(f"empty response: {str(r.json())[:120]}")
    return msg.strip()


QWEN_BUDGET = 2048


def call(prompt, judge):
    provider, model = judge.split("/", 1)
    for attempt in range(8):
        try:
            if model.startswith("qwen/"):
                return E._parse_judge_score(_call_open_budget(prompt, model, QWEN_BUDGET))
            return E._parse_judge_score(E._call_llm(prompt, provider, model))
        except Exception as e:  # 429 upstream: back off and retry
            wait = min(120, 10 * 2 ** attempt)
            print(f"   {model} attempt {attempt + 1} failed ({str(e)[:80]}), sleep {wait}s", flush=True)
            time.sleep(wait)
    return None


def fill(key):
    path = os.path.join(FILL, key + ".json")
    done = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    todo = []
    for r in rows_of(key):
        pm = verdict(r).get("per_model", {})
        gen = r.get("generated_answer")
        if not gen or gen == "NOT FOUND":
            continue  # NOT FOUND = 1 for every judge, never missing
        for j in JUDGES:
            if j not in pm and j not in done.get(r["query_id"], {}):
                todo.append((r["query_id"], j, E.format_judge_prompt(r["expected_answer"], gen)))
    print(f"{key}: {len(todo)} missing (question, judge) pairs", flush=True)
    if not todo:
        return

    def one(t):
        qid, j, prompt = t
        return qid, j, call(prompt, j)

    with ThreadPoolExecutor(max_workers=3) as ex:
        for i, (qid, j, s) in enumerate(ex.map(one, todo), 1):
            if s is not None:
                done.setdefault(qid, {})[j] = s
            if i % 25 == 0 or i == len(todo):
                json.dump(done, open(path, "w", encoding="utf-8"), indent=0)
                print(f"   {key}: {i}/{len(todo)}", flush=True)
    left = sum(1 for qid, j, _ in todo if j not in done.get(qid, {}))
    print(f"{key}: done, still missing {left}", flush=True)


if __name__ == "__main__":
    keys = sys.argv[1:] or ["stc_multirow", "rules"] + [k for k in SOURCES if k not in ("stc_multirow", "rules")]
    for k in keys:
        fill(k)
