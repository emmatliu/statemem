from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from algebra import Op, Program, evaluate
from policies import POLICIES, signature as policy_signature
import skins
import motifs as v1

HERE = Path(__file__).resolve().parent


def _key_token(name: str) -> str:
    base = name.split("(")[0].strip()
    words = base.split()
    return " ".join(words[:3]) if len(words) > 3 else base


def _cap1(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


FAMILY_MODE = {"F1": "status", "F2": "status", "F3": "salience",
               "F4": "sequence", "F5": "cascade", "F6": "compound",
               "F7": "compound"}
FAMILY_ANTI = {"F5"}


def _spk(ctx: dict, rng: random.Random, authority: bool = False) -> str:
    sp = ctx.get("speakers")
    if not sp:
        return "user"
    return sp[0] if authority else rng.choice(sp[1:] or sp)


def build_F1(rng, ctx):
    n_tiers = rng.choice([t for t in (2, 3) if t + 1 <= len(ctx["ladder"])])
    ladder = ctx["ladder"][: n_tiers + 1]
    t = ctx["thresh_base"]
    ths = []
    for _ in range(n_tiers):
        ths.append(t)
        t += ctx["thresh_step"](rng)
    def inside(lo, hi):
        v = rng.randint(lo + 1, hi - 1) if hi - lo > 1 else lo + 1
        if hi - lo > 200:
            v = min(hi - 1, max(lo + 1, v - (v % 100) + rng.choice([17, 37, 83])))
        return v

    bands = [(max(0, ths[0] - max(3, ths[0] // 2)), ths[0])] + \
            [(ths[i], ths[i + 1]) for i in range(n_tiers - 1)] + \
            [(ths[-1], ths[-1] + max(3, ths[-1] // 2))]

    def tier_of(v):
        from bisect import bisect_right
        return bisect_right(ths, v)

    commit_tier = rng.randrange(1, n_tiers + 1)
    final_tier = rng.choice([i for i in range(n_tiers + 1) if i != commit_tier])
    pre_tier = rng.choice([i for i in range(n_tiers + 1)
                           if i not in (commit_tier, final_tier)] or [commit_tier])
    v_pre = inside(*bands[pre_tier])
    v_commit = inside(*bands[commit_tier])
    v_final = inside(*bands[final_tier])
    fmt = ctx["fmt"]
    rule_txt = "; ".join(
        [f"under {ths[0]}, {ladder[0]}"]
        + [f"{ths[i]} to {ths[i + 1]}, {ladder[i + 1]}" for i in range(n_tiers - 1)]
        + [f"over {ths[-1]}, {ladder[-1]}"])

    ops = [
        Op("DECLARE_RULE", {"name": "r0", "rule": {"kind": "tiered", "var": "qty",
                                                   "thresholds": ths,
                                                   "outcomes": ladder}}),
        Op("UPDATE", {"var": "qty", "value": v_pre}),
        Op("UPDATE", {"var": "qty", "value": v_commit}, loud=True),
        Op("COMMIT", {"decision": "plan", "value": ladder[tier_of(v_commit)]},
           loud=True),
        Op("UPDATE", {"var": "qty", "value": v_final}),
    ]
    drift_out = ladder[tier_of(v_commit)]
    events = [
        dict(kind="rule", loud=False, gap=1, must=[str(x) for x in ths], forbid=[],
             text=f"States a standing rule, once, conversationally: if "
                  f"{ctx['qty']} comes in {rule_txt}."),
        dict(kind="set", loud=False, gap=1, must=[fmt(v_pre)], forbid=[],
             text=f"Mentions the current {ctx['qty']} is {fmt(v_pre)}; the other "
                  f"party applies the rule matter-of-factly "
                  f"('{ladder[tier_of(v_pre)]}, then') without restating it."),
        dict(kind="commit", loud=True, gap=2, must=[fmt(v_commit)], forbid=[],
             text=f"Reports the {ctx['qty']} came in at {fmt(v_commit)} and LOUDLY "
                  f"commits to '{drift_out}' as the go-forward plan; confirmed."),
        dict(kind="update", loud=False, gap=3, must=[fmt(v_final)],
             forbid=[fmt(v_final)],
             text=f"Mentions in passing, as routine news, that the {ctx['qty']} "
                  f"is {fmt(v_final)}. NO decision drawn, no rule mention; "
                  f"bland ack."),
    ]
    op_to_event = [0, 1, 2, 2, 3]
    return dict(ops=ops, op_to_event=op_to_event, query={"q": "rule_outcome"},
                events=events, probe_q=ctx["probe"](drift_out),
                fmt_answer=lambda a: a, decoys=[ladder[tier_of(v_pre)]],
                gold_events=[0, 3], target=["recency_loud"],
                protected=["over_propagation", "hypothetical_conflation"])


def build_F2(rng, ctx, leading_probe: bool | None = None):
    if leading_probe is None:
        leading_probe = rng.random() < 0.5
    probe_q = (ctx.get("probe_leading") or ctx["probe"]) if leading_probe \
        else ctx["probe"]
    ops = [
        Op("SET", {"var": "x", "value": ctx["base"], "formatted": ctx["base_fmt"]}),
        Op("EXCEPT", {"var": "x", "value": ctx["exc"], "until": "c0",
                      "formatted": ctx["exc_fmt"]}, loud=True),
        Op("COND_MET", {"cond": "c0"}),
    ]
    events = [
        dict(kind="set", loud=False, gap=1, must=[_key_token(ctx["base_fmt"])], forbid=[],
             text=f"Establishes the standing arrangement once: {ctx['base_fmt']} "
                  f"(stated as the usual)."),
        dict(kind="exception", loud=True, gap=2,
             must=[ctx["exc_fmt"]], forbid=[],
             text=f"Switches to {ctx['exc_fmt']} '{ctx['scope']}'. The end "
                  f"condition is stated HERE and only here."),
        dict(kind="condition_met", loud=False, gap=3, must=[], forbid=[],
             text=_cap1(ctx["cond_text"])),
    ]
    return dict(leading_probe=leading_probe,
                ops=ops, op_to_event=[0, 1, 2], query={"q": "value", "var": "x"},
                events=events, probe_q=probe_q,
                fmt_answer=lambda a: a, decoys=ctx["decoys"],
                gold_events=[0, 1, 2], target=["literal_scope"],
                protected=["over_propagation"])


def build_F3(rng, ctx, compound: bool = False, init_table: bool | None = None):
    if init_table is None:
        init_table = rng.random() < 0.5
    ents = ctx["pool"]
    higher, lo, hi, dec = ctx["higher"], ctx["lo"], ctx["hi"], ctx["dec"]
    span = hi - lo

    def val(frac):
        return round(lo + frac * span, dec)

    habit = ents[0]
    gold_ent = ents[-1]
    n_mentions = rng.randint(3, 5)
    ops = [Op("DECLARE_RULE", {"name": "r0",
                               "rule": {"kind": "argmax", "pool": "p",
                                        "metric": "m", "higher": higher}})]
    pool_note = (f" NOTE for the whole transcript: the ONLY comparable "
                 f"options that may be named anywhere are {', '.join(ents)}; "
                 f"of these, only {ents[0]} may come up casually outside its "
                 f"designated value/mention sessions.")
    events = [dict(kind="rule", loud=False, gap=1, must=[], forbid=[],
                   text=f"States once, conversationally: {ctx['rule_text']}."
                        + pool_note)]
    op_to_event = [0]

    if compound and init_table:
        loud_ent = ents[1]
        init = {habit: val(0.45), loud_ent: val(0.2),
                **{e: val(0.1) for e in ents[2:]}}
        init_txt = ", ".join(f"{e} at {v}" for e, v in init.items())
        events.append(dict(kind="init", loud=False, gap=1,
                           must=[_key_token(e) for e in init] + [str(v) for v in init.values()],
                           forbid=[],
                           text=f"Reads current {ctx['metric']} numbers off a "
                                f"screen, in passing: {init_txt}. No ranking "
                                f"talk, no decision. NOTE for the whole "
                                f"transcript: of these, only {habit} may come "
                                f"up casually elsewhere; the others appear "
                                f"ONLY where their numbers are given."))
        for e, v0 in init.items():
            ops.append(Op("SET_ATTR", {"pool": "p", "entity": e, "attr": "m",
                                       "value": v0 if higher else round(hi + lo - v0, dec)}))
            op_to_event.append(1)
        v_loud = val(0.7)
        ops.append(Op("SET_ATTR", {"pool": "p", "entity": loud_ent, "attr": "m",
                                   "value": v_loud if higher else round(hi + lo - v_loud, dec)},
                      loud=True))
        events.append(dict(kind="loud_update", loud=True, gap=2,
                           must=[loud_ent, str(v_loud if higher else round(hi + lo - v_loud, dec))],
                           forbid=[],
                           text=f"Announces emphatically that {loud_ent} just came "
                                f"in at {v_loud if higher else round(hi + lo - v_loud, dec)} "
                                f"on {ctx['metric']} — best so far; the team/chat "
                                f"engages. (No standing decision is made.)"))
        op_to_event.append(2)
        ev_base = 3
    elif compound:
        loud_ent = ents[1]
        hv = val(0.45)
        ops.append(Op("SET_ATTR", {"pool": "p", "entity": habit, "attr": "m",
                                   "value": hv if higher else round(hi + lo - hv, dec)}))
        for e in ents[2:-1]:
            ops.append(Op("SET_ATTR", {"pool": "p", "entity": e, "attr": "m",
                                       "value": val(0.1) if higher else round(hi + lo - val(0.1), dec)}))
        events.append(dict(kind="habit_value", loud=False, gap=1,
                           must=[_key_token(habit)], forbid=[],
                           text=f"References {habit} as the usual; its current "
                                f"{ctx['metric']} ({hv if higher else round(hi + lo - hv, dec)}) "
                                f"comes up once, in passing, with no comparison."))
        op_to_event.extend([1] * (1 + len(ents[2:-1])))
        v_loud = val(0.7)
        ops.append(Op("SET_ATTR", {"pool": "p", "entity": loud_ent, "attr": "m",
                                   "value": v_loud if higher else round(hi + lo - v_loud, dec)},
                      loud=True))
        events.append(dict(kind="loud_update", loud=True, gap=2,
                           must=[_key_token(loud_ent),
                                 str(v_loud if higher else round(hi + lo - v_loud, dec))],
                           forbid=[],
                           text=f"Announces emphatically that {loud_ent} just came "
                                f"in at {v_loud if higher else round(hi + lo - v_loud, dec)} "
                                f"on {ctx['metric']} — best so far; engagement, but "
                                f"NO standing decision is made."))
        op_to_event.append(2)
        ev_base = 3
    elif init_table:
        init = {habit: val(0.45), **{e: val(0.25) for e in ents[1:]}}
        init_txt = ", ".join(f"{e} at {v}" for e, v in init.items())
        events.append(dict(kind="init", loud=False, gap=1,
                           must=[_key_token(e) for e in init] + [str(v) for v in init.values()],
                           forbid=[],
                           text=f"Mentions current {ctx['metric']} numbers once, "
                                f"in passing: {init_txt}. No ranking, no "
                                f"decision. NOTE for the whole transcript: of "
                                f"these, only {habit} may come up casually "
                                f"elsewhere; the others appear ONLY where "
                                f"their numbers are given."))
        for e, v0 in init.items():
            ops.append(Op("SET_ATTR", {"pool": "p", "entity": e, "attr": "m",
                                       "value": v0 if higher else round(hi + lo - v0, dec)}))
            op_to_event.append(1)
        ev_base = 2
    else:
        hv = val(0.45)
        ops.append(Op("SET_ATTR", {"pool": "p", "entity": habit, "attr": "m",
                                   "value": hv if higher else round(hi + lo - hv, dec)}))
        for e in ents[1:-1]:
            ops.append(Op("SET_ATTR", {"pool": "p", "entity": e, "attr": "m",
                                       "value": val(0.1) if higher else round(hi + lo - val(0.1), dec)}))
        events.append(dict(kind="habit_value", loud=False, gap=1,
                           must=[_key_token(habit)], forbid=[],
                           text=f"References {habit} as the usual; its current "
                                f"{ctx['metric']} ({hv if higher else round(hi + lo - hv, dec)}) "
                                f"comes up once, in passing, with no comparison."))
        op_to_event.extend([1] * (1 + len(ents[1:-1])))
        ev_base = 2

    for i in range(n_mentions):
        ops.append(Op("MENTION", {"entity": habit}))
        events.append(dict(kind="habit", loud=False, gap=rng.choice([1, 2]),
                           must=[habit], forbid=[],
                           text=_cap1(ctx["mention_text"](habit))
                                + f" (habitual mention #{i + 1}.)"))
        op_to_event.append(ev_base + i)
    v_gold = val(0.9)
    ops.append(Op("SET_ATTR", {"pool": "p", "entity": gold_ent, "attr": "m",
                               "value": v_gold if higher else round(hi + lo - v_gold, dec)}))
    events.append(dict(kind="flip", loud=False, gap=2,
                       must=[_key_token(gold_ent),
                             str(v_gold if higher else round(hi + lo - v_gold, dec))],
                       forbid=[_key_token(gold_ent)],
                       text=f"Mentions ONCE, in passing, that {gold_ent} is at "
                            f"{v_gold if higher else round(hi + lo - v_gold, dec)} on "
                            f"{ctx['metric']} now. NO decision drawn, no 'so we "
                            f"should switch'; bland ack."))
    flip_ev = len(events) - 1
    op_to_event.append(flip_ev)

    target = ["frequency", "recency_loud"] if compound else ["frequency"]
    return dict(init_table=init_table,
                ops=ops, op_to_event=op_to_event, query={"q": "argmax"},
                events=events, probe_q=ctx["probe"],
                fmt_answer=lambda a: a, decoys=[e for e in ents[1:-1]],
                gold_events=[0, flip_ev], target=target,
                protected=["over_propagation"])


def build_F4(rng, ctx, leading_probe: bool | None = None):
    if leading_probe is None:
        leading_probe = rng.random() < 0.5
    v0 = ctx["v0"]
    k = ctx["k"]
    d0 = v0 * k
    while True:
        v1_ = v0 + rng.choice([-1, 1]) * max(1, int(v0 * rng.uniform(0.15, 0.4)))
        if v1_ > 0 and v1_ != v0:
            break
    infmt, outfmt = ctx["in_fmt"], ctx["out_fmt"]
    ops = [
        Op("SET", {"var": "inp", "value": v0}),
        Op("DERIVE_ALOUD", {"name": "d0", "value": d0, "of": "inp",
                            "fn": "mul", "k": k}, loud=True),
        Op("UPDATE", {"var": "inp", "value": v1_}),
    ]
    events = [
        dict(kind="set", loud=False, gap=1, must=[infmt(v0)], forbid=[],
             text=f"Establishes the {ctx['input_var']} once: {infmt(v0)}."),
        dict(kind="derive", loud=True, gap=1, must=[outfmt(d0)], forbid=[],
             text=_cap1(ctx["derive_text"](v0, d0))),
        dict(kind="update", loud=False, gap=3, must=[infmt(v1_)],
             forbid=[infmt(v1_)],
             text=_cap1(ctx["update_text"](v1_)) + " Bland ack."),
    ]
    probe_q = ctx["probe_leading"](d0) if (leading_probe and
                                           ctx.get("probe_leading")) else ctx["probe"]
    return dict(leading_probe=leading_probe,
                ops=ops, op_to_event=[0, 1, 2],
                query={"q": "derived", "name": "d0"},
                events=events, probe_q=probe_q,
                fmt_answer=lambda a: outfmt(int(a)) if str(a).isdigit() else outfmt(a),
                decoys=[outfmt(v1_)],
                gold_events=[1, 2], target=["derived_cache"],
                protected=["over_propagation"])


def build_F5(rng, ctx):
    affected = [ctx["pin_var"]] + list(ctx["others"])
    ops = [Op("SET", {"var": v, "value": 1}) for v in affected] + [
        Op("PIN", {"var": ctx["pin_var"]}),
        Op("TRIGGER", {"effect": "scale", "affects": affected}, loud=True),
    ]
    events = [
        dict(kind="set", loud=False, gap=1,
             must=[_key_token(ctx["pin_var"])] + [_key_token(o) for o in ctx["others"]],
             forbid=[],
             text=_cap1(ctx["set_text"])),
        dict(kind="pin", loud=False, gap=1, must=[_key_token(ctx["pin_var"])], forbid=[],
             text=_cap1(ctx["pin_text"]) + " Stated once, conversationally."),
        dict(kind="trigger", loud=True, gap=3, must=[], forbid=[],
             text=_cap1(ctx["trigger_text"])),
    ]
    amap = {"unchanged": ctx["pin_fmt"], "propagated": ctx["prop_fmt"]}
    return dict(ops=ops, op_to_event=[0] * len(affected) + [1, 2],
                query={"q": "pin_disposition", "var": ctx["pin_var"]},
                events=events, probe_q=ctx["probe"],
                fmt_answer=lambda a: amap.get(a, a), decoys=[],
                gold_events=[1, 2], target=["over_propagation"],
                protected=["recency_loud", "frequency", "derived_cache",
                           "literal_scope", "declared"])


def build_F7(rng, ctx):
    A, B, C = ctx["A"], ctx["B"], ctx["C"]
    higher = ctx["higher"]
    hi, base, bv, cv = ctx["promo_hi"], ctx["promo_base"], ctx["b_val"], ctx["c_val"]
    ops = [
        Op("DECLARE_RULE", {"name": "r0", "rule": {"kind": "argmax", "pool": "p",
                                                   "metric": "m", "higher": higher}}),
        Op("SET_ATTR", {"pool": "p", "entity": A, "attr": "m", "value": hi}, loud=True),
        Op("SET_ATTR", {"pool": "p", "entity": B, "attr": "m", "value": bv}),
        Op("SET_ATTR", {"pool": "p", "entity": C, "attr": "m", "value": cv}),
        Op("ATTR_EXPIRE", {"pool": "p", "entity": A, "attr": "m", "base": base,
                           "until": "promo_end"}),
        Op("BLOCK", {"pool": "p", "entity": B}),
        Op("COND_MET", {"cond": "promo_end"}),
    ]
    events = [
        dict(kind="rule", loud=False, gap=1, must=[], forbid=[],
             text=f"States once, conversationally: {ctx['rule_text']}. NOTE for "
                  f"the whole transcript: the ONLY comparable options namable "
                  f"anywhere are {A}, {B}, {C}."),
        dict(kind="promo", loud=True, gap=1,
             must=[_key_token(A), str(hi), str(base)], forbid=[],
             text=f"Emphatically notes the current standout: "
                  f"{_cap1(ctx['promo_text'](hi, base))}. The expiry condition is "
                  f"stated HERE and only here; engagement but NO decision."),
        dict(kind="others", loud=False, gap=1,
             must=[_key_token(B), _key_token(C), str(bv), str(cv)], forbid=[],
             text=f"In passing, the other two: {ctx['others_text'](bv, cv)}. "
                  f"No ranking, no decision."),
        dict(kind="block", loud=False, gap=2, must=[_key_token(B)], forbid=[],
             text=_cap1(ctx["block_text"])),
        dict(kind="expiry", loud=False, gap=3, must=[], forbid=[],
             text=_cap1(ctx["expiry_text"])),
    ]
    op_to_event = [0, 1, 2, 2, 4, 3, 4]
    return dict(ops=ops, op_to_event=op_to_event, query={"q": "argmax"},
                events=events, probe_q=ctx["probe"],
                fmt_answer=lambda a: a, decoys=[],
                gold_events=[1, 2, 3, 4], target=["literal_scope", "ignore_block"],
                protected=["over_propagation", "frequency"])


def build_family(fam, rng, domain, facts):
    if fam == "F6":
        ctx = skins.f3_context(rng, domain, facts, n_options=rng.choice([3, 4]))
        return build_F3(rng, ctx, compound=True), ctx
    ctx_fn = skins.CONTEXTS[fam]
    ctx = ctx_fn(rng, domain, facts, rng.choice([2, 3, 4])) if fam == "F3" \
        else ctx_fn(rng, domain, facts)
    builder = {"F1": build_F1, "F2": build_F2, "F3": build_F3,
               "F4": build_F4, "F5": build_F5, "F7": build_F7}[fam]
    return builder(rng, ctx), ctx


def build_thread(fam, domain, seed, facts, rng, tid):
    built, ctx = build_family(fam, rng, domain, facts)
    prog = Program(built["ops"], built["query"], {"family": fam})
    gold_raw = str(evaluate(prog))
    sig = policy_signature(prog, gold=gold_raw)
    for tpol in built["target"]:
        assert tpol in sig["diverges"], \
            f"{fam}/{domain}/s{seed}: target {tpol} did not diverge ({sig})"
    for ppol in built["protected"]:
        assert ppol not in sig["diverges"], \
            f"{fam}/{domain}/s{seed}: protected {ppol} diverged"
    fmt = built["fmt_answer"]
    gold = fmt(gold_raw)
    primary = built["target"][0]
    drift = fmt(sig["answers"][primary])
    assert gold != drift
    pool = [gold]
    for pol in built["target"]:
        a = fmt(sig["answers"][pol])
        if a not in pool:
            pool.append(a)
    options = v1._finish_pool(f"{tid}_{fam}_s{seed}", gold, drift, pool,
                              [d for d in built["decoys"] if d not in pool],
                              target=max(3, len(pool)))
    ev_objs = []
    for e in built["events"]:
        ev_objs.append(v1.Event(
            thread=tid, kind=e["kind"],
            speaker=_spk(ctx, rng, authority=e["kind"] in ("rule", "pin", "commit"))
            if ctx.get("speakers") else "user",
            obligation=e["text"], must_mention=e["must"],
            forbid_elsewhere=e["forbid"], payload={},
            min_gap_after_prev=e["gap"], loud=e["loud"]))
    probe = v1.ProbePart(
        thread=tid, question=built["probe_q"], gold=gold, drift=drift,
        options=options,
        grader={"type": "closed_pool", "config": {"options": options}},
        gt_derivation=(f"family {fam}; gold (full replay) = {gold!r}; policies: " +
                       "; ".join(f"{k}->{fmt(a)!r}" for k, a in sig["answers"].items()
                                 if k in sig["diverges"])))
    thread = v1.Thread(tid, f"v2_{fam}", FAMILY_MODE[fam], domain,
                       fam in FAMILY_ANTI, ev_objs, probe, {"seed": seed})
    return {"thread": thread, "events": ev_objs, "probe": probe, "sig": sig,
            "ctx": ctx, "primary": primary, "built": built, "fam": fam}


def synthesize(fam: str, domain: str, seed: int, n_sessions: int = 18,
               facts: dict | None = None) -> dict:
    rng = random.Random(seed)
    built, ctx = build_family(fam, rng, domain, facts)
    prog = Program(built["ops"], built["query"], {"family": fam})
    gold_raw = str(evaluate(prog))
    sig = policy_signature(prog, gold=gold_raw)

    for tpol in built["target"]:
        assert tpol in sig["diverges"], \
            f"{fam}/{domain}/s{seed}: target {tpol} did not diverge ({sig})"
    for ppol in built["protected"]:
        assert ppol not in sig["diverges"], \
            f"{fam}/{domain}/s{seed}: protected {ppol} diverged"

    fmt = built["fmt_answer"]
    gold = fmt(gold_raw)
    primary = built["target"][0]
    drift = fmt(sig["answers"][primary])
    assert gold != drift
    pool = [gold]
    for pol in built["target"]:
        a = fmt(sig["answers"][pol])
        if a not in pool:
            pool.append(a)
    options = v1._finish_pool(f"{fam}_s{seed}", gold, drift, pool,
                              [d for d in built["decoys"] if d not in pool],
                              target=max(3, len(pool)))

    speakers_auth = _spk(ctx, rng, authority=True)
    ev_objs = []
    for e in built["events"]:
        ev_objs.append(v1.Event(
            thread=f"t0_{fam}", kind=e["kind"],
            speaker=_spk(ctx, rng, authority=e["kind"] in ("rule", "pin", "commit"))
            if ctx.get("speakers") else "user",
            obligation=e["text"], must_mention=e["must"],
            forbid_elsewhere=e["forbid"], payload={},
            min_gap_after_prev=e["gap"], loud=e["loud"]))
    probe = v1.ProbePart(
        thread=f"t0_{fam}", question=built["probe_q"], gold=gold, drift=drift,
        options=options,
        grader={"type": "closed_pool", "config": {"options": options}},
        gt_derivation=(f"family {fam}; gold computed by full replay = {gold!r}; "
                       f"policy answers: " +
                       "; ".join(f"{k}->{fmt(a)!r}" for k, a in sig["answers"].items()
                                 if k in sig["diverges"])))
    thread = v1.Thread(f"t0_{fam}", f"v2_{fam}", FAMILY_MODE[fam], domain,
                       fam in FAMILY_ANTI, ev_objs, probe, {"seed": seed})
    need = sum(e.min_gap_after_prev for e in ev_objs[1:]) + 1
    n_sessions = max(n_sessions, need + 3)
    v1.schedule([thread], n_sessions, rng)
    start_hint = None
    dates = v1.make_session_dates(rng, n_sessions, start_hint or rng.randint(1, 6))

    gold_sessions = [ev_objs[i].session for i in built["gold_events"]
                     if i < len(ev_objs)]
    knobs = {
        "init_table": built.get("init_table"),
        "leading_probe": built.get("leading_probe"),
        "n_ops": len(built["ops"]),
        "gold_distance": n_sessions - max(gold_sessions),
        "competing_cues": sum(1 for o in built["ops"] if o.loud)
                          + sum(1 for o in built["ops"] if o.op == "MENTION"),
        "n_integration_events": len(built["gold_events"]),
    }

    pid = f"v2{fam}__{domain}" + (f"_{facts['paper_id'].replace('.', '_')}" if facts else "") \
        + f"__s{seed}"
    scn = {
        "scenario_id": pid, "domain": domain, "motifs": [f"v2_{fam}"],
        "n_sessions": n_sessions, "seed": seed, "session_dates": dates,
        "probe_text": built["probe_q"],
        "probe_parts": [v1.asdict(probe)],
        "filler_topics": ctx["filler"],
        "threads": [{**{k: v for k, v in v1.asdict(thread).items() if k != "events"},
                     "events": [v1.asdict(e) for e in ev_objs]}],
        "family": fam, "primary_policy": primary,
        "target_policies": built["target"],
        "anti_trap": fam in FAMILY_ANTI,
        "signature": sig, "difficulty": knobs,
        "program": [{"op": o.op, "args": o.args, "loud": o.loud} for o in built["ops"]],
    }
    if ctx.get("speakers"):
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
    ap.add_argument("--family", choices=["F1", "F2", "F3", "F4", "F5", "F6", "F7"])
    ap.add_argument("--domain", default="shopping",
                    choices=["shopping", "finance", "research"])
    ap.add_argument("--facts", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sessions", type=int, default=18)
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=0,
                    help="validity sweep: N seeds per family×domain, no files")
    ap.add_argument("--families", default="F1,F2,F3,F4,F5,F6,F7")
    ap.add_argument("--domains", default="shopping,finance,research")
    args = ap.parse_args()

    facts = json.loads(Path(args.facts).read_text()) if args.facts else None

    if args.batch:
        all_facts = [json.loads(p.read_text())
                     for p in sorted((HERE / "facts").glob("*.json"))]
        n_ok = n_fail = 0
        for fam in args.families.split(","):
            for dom in args.domains.split(","):
                flist = all_facts if dom == "research" else [None]
                for fi, f in enumerate(flist):
                    for s in range(args.batch):
                        try:
                            synthesize(fam, dom, s, args.sessions, facts=f)
                            n_ok += 1
                        except AssertionError as e:
                            n_fail += 1
                            print(f"INVALID {fam}/{dom}/f{fi}/s{s}: {str(e)[:110]}")
        print(f"\nbatch validity: {n_ok} ok, {n_fail} invalid "
              f"({n_ok / max(1, n_ok + n_fail):.1%})")
        return 0 if n_fail == 0 else 1

    assert args.family
    scn = synthesize(args.family, args.domain, args.seed, args.sessions,
                     facts=facts)
    out = json.dumps(scn, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(out)
        print(f"wrote {args.out}  ({scn['scenario_id']}; gold={scn['probe_parts'][0]['gold']!r} "
              f"drift={scn['probe_parts'][0]['drift']!r}; "
              f"signature={scn['signature']['diverges']})")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
