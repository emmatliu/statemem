"""StateMemWrapper on StateMemBench: backend alone vs. +control vs. +wrapper.

The backend ingests and retrieves once per probe; the same retrieved chunks
feed all three conditions.

    python eval/run_wrapper.py --backend bm25 --provider deepseek --out runs/wrapper_bm25
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import judge, load_set, make_judge, make_llm, tally, verdict

from statemem import BM25Backend, DenseBackend, StateMemWrapper
from statemem.prompts import WRAPPER_SYSTEM_PROMPT
from statemem.wrapper import render_chunks

BACKENDS = {"bm25": BM25Backend, "dense": DenseBackend}
EXCERPT_BACKENDS = {"bm25", "dense"}
CONDITIONS = ("alone", "control", "wrapper")


def load_items(subset: str) -> list[dict]:
    items = []
    for set_key in (("A", "B") if subset == "n60" else (subset,)):
        for sid, scenario in load_set(set_key).items():
            for part in scenario["parts"]:
                if subset == "n60" and not part["in_wrapper_subset"]:
                    continue
                items.append({"id": f"{sid}__{part['thread']}", "turns": scenario["turns"], "part": part})
    return items


def alone_prompt(chunks: list[str], question: str, excerpts: bool) -> str:
    header = ("## Relevant excerpts (from your retrieval system):" if excerpts
              else "## Relevant memories (from your memory system):")
    return (f"{WRAPPER_SYSTEM_PROMPT}\n\n{header}\n{render_chunks(chunks)}\n\n## Question:\n{question}\n\n"
            "Answer with the specific value or decision the question asks "
            "for. Be concise.")


def run_item(item: dict, args, llm, judge_llm, out: Path) -> dict:
    path = out / f"{item['id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    part, question = item["part"], item["part"]["question"]
    excerpts = args.backend in EXCERPT_BACKENDS
    backend = BACKENDS[args.backend]()
    wrappers = {
        "wrapper": StateMemWrapper(llm, chunks_are_excerpts=excerpts),
        "control": StateMemWrapper(llm, chunks_are_excerpts=excerpts, control=True),
    }
    for t in item["turns"]:
        backend.ingest(t["content"])
        for w in wrappers.values():
            w.ingest(t["content"], speaker=t["speaker"])
    chunks = backend.search(question, k=args.k)

    rec = {"id": item["id"], "backend": args.backend, "k": args.k, "question": question,
           "gold": part["gold"], "drift": part["drift"], "options": part["options"],
           "chunks": chunks, "conditions": {}}
    for cond in CONDITIONS:
        if cond == "alone":
            raw = llm(alone_prompt(chunks, question, excerpts))
            answer = raw.strip()
        else:
            answer = wrappers[cond].respond(question, chunks=chunks)
            raw = wrappers[cond].last_output
        selected = judge(judge_llm, part, answer)
        rec["conditions"][cond] = {"answer": answer, "raw_output": raw, "matched_option": selected,
                                   "verdict": verdict(selected, part["gold"], part["drift"])}
    path.write_text(json.dumps(rec, indent=2))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", required=True, choices=list(BACKENDS))
    ap.add_argument("--subset", default="n60", choices=["n60", "A", "B"],
                    help="n60 = the 30 Set A + 30 Set B probes used in the paper")
    ap.add_argument("--provider", default="deepseek", choices=["deepseek", "vllm", "openai"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--judge-model", default="deepseek-v4-pro")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(args.subset)
    if args.limit:
        items = items[:args.limit]
    llm = make_llm(args.provider, args.model, args.base_url, structured=False)
    judge_llm = make_judge(args.judge_model)

    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(run_item, it, args, llm, judge_llm, out): it["id"] for it in items}
        for fut in as_completed(futures):
            try:
                rec = fut.result()
                records.append(rec)
                print(f"{rec['id']}: " + " ".join(f"{c}={rec['conditions'][c]['verdict']}" for c in CONDITIONS),
                      flush=True)
            except Exception as e:
                print(f"[error] {futures[fut]}: {type(e).__name__}: {e}", flush=True)
    summary = {c: tally([r["conditions"][c]["verdict"] for r in records]) for c in CONDITIONS}
    (out / "_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
