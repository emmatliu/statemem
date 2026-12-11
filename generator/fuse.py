from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import synthesize as S
import motifs as v1


def fuse(families: list[str], domain: str, seed: int, n_sessions: int,
         facts: dict | None = None) -> dict:
    pool_fams = [f for f in families if f in ("F3", "F7")]
    assert len(pool_fams) <= 1, (
        f"fusion vocab collision: {pool_fams} all draw the same "
        f"salience/offer pool — fuse at most one of F3/F7 per scenario")
    rng = random.Random(seed)
    threads_built = []
    for i, fam in enumerate(families):
        trng = random.Random(seed * 100 + i)
        tid = f"t{i}_{fam}"
        tb = S.build_thread(fam, domain, seed + i, facts, trng, tid)
        threads_built.append(tb)

    all_threads = [tb["thread"] for tb in threads_built]
    need = max(sum(e.min_gap_after_prev for e in tb["events"][1:]) + 1
               for tb in threads_built)
    n_sessions = max(n_sessions, need + 3)
    v1.schedule(all_threads, n_sessions, rng)
    dates = v1.make_session_dates(rng, n_sessions, rng.randint(1, 6))

    parts = [tb["probe"] for tb in threads_built]
    probe_text = ("Before we wrap up, a few things to settle in one go: "
                  + " ".join(f"({i + 1}) {p.question}" for i, p in enumerate(parts)))

    filler = []
    for tb in threads_built:
        for t in tb["ctx"]["filler"]:
            if t not in filler:
                filler.append(t)

    fam_tag = "_".join(families)
    pid = (f"fuse_{fam_tag}__{domain}"
           + (f"_{facts['paper_id'].replace('.', '_')}" if facts else "")
           + f"__s{seed}_n{n_sessions}")

    thread_json = []
    for tb, th in zip(threads_built, all_threads):
        d = {k: v for k, v in v1.asdict(th).items() if k != "events"}
        d["events"] = [v1.asdict(e) for e in tb["events"]]
        thread_json.append(d)

    per_part = []
    for tb in threads_built:
        gs = [tb["events"][j].session for j in tb["built"]["gold_events"]
              if j < len(tb["events"])]
        per_part.append({"thread": tb["thread"].thread_id, "family": tb["fam"],
                         "gold_distance": n_sessions - max(gs) if gs else None,
                         "target": tb["built"]["target"]})

    scn = {
        "scenario_id": pid, "domain": domain,
        "motifs": [f"v2_{f}" for f in families], "fused": True,
        "n_sessions": n_sessions, "seed": seed, "session_dates": dates,
        "probe_text": probe_text,
        "probe_parts": [v1.asdict(p) for p in parts],
        "filler_topics": filler,
        "threads": thread_json,
        "families": families,
        "difficulty": {"n_threads": len(families), "n_sessions": n_sessions,
                       "per_part": per_part},
    }
    if facts:
        scn["research_context"] = {
            "paper_id": facts["paper_id"], "topic": facts["topic_one_line"],
            "speakers": facts["team_speakers"],
            "glossary": {"methods": [m["name"] for m in facts["methods"]],
                         "datasets": facts["datasets"],
                         "experiments": facts["experiments"],
                         "metric": facts["primary_metric"]["name"]}}
    return scn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--families", required=True, help="comma list, e.g. F1,F4,F7")
    ap.add_argument("--domain", default="shopping",
                    choices=["shopping", "finance", "research"])
    ap.add_argument("--facts", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sessions", type=int, default=36)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    facts = json.loads(Path(args.facts).read_text()) if args.facts else None
    scn = fuse(args.families.split(","), args.domain, args.seed, args.sessions,
               facts=facts)
    out = json.dumps(scn, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(out)
        n_ev = sum(len(t["events"]) for t in scn["threads"])
        print(f"wrote {args.out}  ({scn['scenario_id']}; {len(scn['threads'])} "
              f"threads, {n_ev} key events, {scn['n_sessions']} sessions)")
        for p in scn["probe_parts"]:
            print(f"  - {p['thread']}: gold={p['gold']!r} drift={p['drift']!r}")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
