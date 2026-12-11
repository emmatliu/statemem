"""Regenerate every released scenario's symbolic program from its seed and check
that gold, drift, closed-pool options and event schedule match the released dataset.

    python generator/verify.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fuse  # noqa: E402
import synthesize  # noqa: E402

DATASET = "emmatliu/StateMemBench"
FACTS = {f["paper_id"]: f for f in (json.loads(p.read_text()) for p in (HERE / "facts").glob("*.json"))}


def regenerate(set_key: str, row: dict) -> dict:
    facts = FACTS[row["research_paper_id"]] if row["research_paper_id"] else None
    families = row["scenario_families"]
    if set_key == "A":
        return synthesize.synthesize(families[0], row["domain"], row["seed"],
                                     row["n_sessions"], facts=facts)
    n_sessions = int(re.search(r"_n(\d+)$", row["scenario"]).group(1))
    return fuse.fuse(families, row["domain"], row["seed"], n_sessions, facts=facts)


def main() -> int:
    from datasets import load_dataset
    checked, problems, cache = 0, [], {}
    for set_key in ("A", "B"):
        for row in load_dataset(DATASET, split=f"set_{set_key.lower()}"):
            sid, tid = row["scenario"], row["thread"]
            if sid not in cache:
                cache[sid] = regenerate(set_key, row)
            scenario = cache[sid]
            regen = {p["thread"]: p for p in scenario["probe_parts"]}.get(tid)
            threads = {t["thread_id"]: t for t in scenario["threads"]}
            ok = (scenario["scenario_id"] == sid
                  and regen is not None
                  and regen["gold"] == row["gold"]
                  and regen["drift"] == row["drift"]
                  and sorted(regen["options"]) == sorted(row["options"])
                  and sorted({e["session"] for e in threads[tid]["events"]})
                  == sorted(row["event_sessions"]))
            checked += 1
            if not ok:
                problems.append((sid, tid))
    print(f"{checked - len(problems)}/{checked} probes match the released gold, drift and options")
    for p in problems:
        print("  mismatch:", *p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
