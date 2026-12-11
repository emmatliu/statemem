"""Run a system on StateMemBench and grade it closed-pool (gold / drift / other).

    python eval/run_benchmark.py --set A --system statemem --provider deepseek --out runs/statemem_A
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import extract_answer, judge, load_set, make_judge, make_llm, tally, verdict
from prompts import DOMAIN_TASK_CONTEXTS, MEMORY_ANSWER_PROMPT

from statemem import BM25Backend, DenseBackend, StateMem
from statemem.prompts import ANSWER_SYSTEM_PROMPT

ABLATIONS = {
    "statemem":        dict(enable_supersession=True, enable_dependency_propagation=True, enable_recompute_guidance=True),
    "extraction_only": dict(enable_supersession=False, enable_dependency_propagation=False, enable_recompute_guidance=False),
    "supersession":    dict(enable_supersession=True, enable_dependency_propagation=False, enable_recompute_guidance=False),
    "no_propagation":  dict(enable_supersession=True, enable_dependency_propagation=False, enable_recompute_guidance=True),
    "no_recompute":    dict(enable_supersession=True, enable_dependency_propagation=True, enable_recompute_guidance=False),
}
BACKENDS = {"bm25": BM25Backend, "dense": DenseBackend}
SYSTEMS = [*ABLATIONS, "long_context", "no_memory", *BACKENDS]


def build_responder(system: str, scenario: dict, encoder_llm, answer_llm):
    turns = scenario["turns"]
    if system in ABLATIONS:
        mem = StateMem(encoder_llm, answer_llm=answer_llm,
                       task_context=DOMAIN_TASK_CONTEXTS[scenario["domain"]], **ABLATIONS[system])
        for t in turns:
            mem.ingest(t["content"], speaker=t["speaker"])
            mem.flush()
        return mem.respond, mem

    if system == "long_context":
        blocks = [f"[system]\n{ANSWER_SYSTEM_PROMPT}"]
        for t in turns:
            if t["speaker"] == "user":
                blocks.append(f"[user]\n{t['content']}")
            elif t["speaker"] in ("agent", "assistant"):
                blocks.append(f"[assistant]\n{t['content']}")
            else:
                blocks.append(f"[user]\n{t['speaker']}: {t['content']}")
        history = "\n\n".join(blocks)
        return (lambda q: answer_llm(f"{history}\n\n[user]\n{q}")), None

    backend = BACKENDS[system]() if system in BACKENDS else None
    if backend is not None:
        for t in turns:
            backend.ingest(t["content"])

    def respond(q: str) -> str:
        memories = "\n".join(backend.search(q, k=10)) if backend is not None else ""
        return answer_llm(MEMORY_ANSWER_PROMPT.format(
            policy=ANSWER_SYSTEM_PROMPT, memories=memories or "(no stored memory)", question=q))

    return respond, None


def run_scenario(sid: str, scenario: dict, args, encoder_llm, answer_llm, judge_llm, out: Path):
    files = {p["thread"]: out / f"{sid}__{p['thread']}.json" for p in scenario["parts"]}
    if all(f.exists() for f in files.values()):
        return [json.loads(f.read_text()) for f in files.values()]
    respond, mem = build_responder(args.system, scenario, encoder_llm, answer_llm)
    if mem is not None:
        (out / f"_{sid}_state.json").write_text(json.dumps(mem.snapshot(), indent=2, default=str))
    records = []
    for p in scenario["parts"]:
        answer = extract_answer(respond(p["question"]))
        selected = judge(judge_llm, p, answer)
        rec = {"scenario": sid, "thread": p["thread"], "domain": scenario["domain"],
               "question": p["question"], "gold": p["gold"], "drift": p["drift"],
               "options": p["options"], "answer": answer, "matched_option": selected,
               "verdict": verdict(selected, p["gold"], p["drift"])}
        files[p["thread"]].write_text(json.dumps(rec, indent=2))
        records.append(rec)
    return records


def summarize(records: list[dict], out: Path) -> dict:
    by_domain = defaultdict(list)
    for r in records:
        by_domain[r["domain"]].append(r["verdict"])
    summary = tally([r["verdict"] for r in records])
    summary["by_domain"] = {d: tally(v) for d, v in sorted(by_domain.items())}
    (out / "_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=["A", "B"])
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--provider", default="deepseek", choices=["deepseek", "vllm", "openai"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--judge-model", default="deepseek-v4-pro")
    ap.add_argument("--domains", default=None, help="comma list: finance,shopping,research")
    ap.add_argument("--limit", type=int, default=0, help="cap scenarios (0 = all)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scenarios = list(load_set(args.set, args.domains.split(",") if args.domains else None).items())
    if args.limit:
        scenarios = scenarios[:args.limit]

    encoder_llm = make_llm(args.provider, args.model, args.base_url, structured=True)
    answer_llm = make_llm(args.provider, args.model, args.base_url,
                          structured=(args.provider == "deepseek"))
    judge_llm = make_judge(args.judge_model)

    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(run_scenario, sid, sc, args, encoder_llm, answer_llm, judge_llm, out): sid
                   for sid, sc in scenarios}
        for fut in as_completed(futures):
            try:
                recs = fut.result()
                records.extend(recs)
                print(f"{futures[fut]}: {' '.join(r['verdict'] for r in recs)}", flush=True)
            except Exception as e:
                print(f"[error] {futures[fut]}: {type(e).__name__}: {e}", flush=True)
    print(json.dumps(summarize(records, out), indent=2))


if __name__ == "__main__":
    main()
