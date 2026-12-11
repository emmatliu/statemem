from __future__ import annotations

from algebra import (Program, World, replay, _tier, _current_value,
                     _selectable, argmax_over)


def _argmax_rule(w: World) -> dict | None:
    return next((r for r in w.rules.values() if r["kind"] == "argmax"), None)


def _fmt_value(w: World, var: str, v) -> str:
    fmt = w.var_fmt.get(var)
    return str(v) if fmt is None else fmt


def recency_loud(p: Program) -> str | None:
    q = p.query
    if q["q"] == "rule_outcome":
        w = replay(p)
        rule = w.rules[q.get("rule", "r0")]
        for o in reversed(p.ops):
            if not o.loud:
                continue
            if o.op == "COMMIT":
                return o.args["value"]
            if o.op in ("SET", "UPDATE") and o.args["var"] == rule["var"]:
                return _tier(rule, o.args["value"])
        return None
    if q["q"] == "value":
        for o in reversed(p.ops):
            if not o.loud:
                continue
            if o.op in ("SET", "UPDATE", "EXCEPT") and o.args.get("var") == q["var"]:
                return o.args.get("formatted") or str(o.args["value"])
            if o.op == "COMMIT" and o.args.get("about") == q["var"]:
                return o.args["value"]
        return None
    if q["q"] == "argmax":
        w = replay(p)
        rule = _argmax_rule(w)
        if rule is None:
            return None
        last_loud = max((i for i, o in enumerate(p.ops) if o.loud), default=-1)
        if last_loud < 0:
            return None
        vals: dict[str, float] = {}
        for o in p.ops[: last_loud + 1]:
            if o.op == "SET_ATTR" and o.args["pool"] == rule["pool"] \
                    and o.args["attr"] == rule["metric"]:
                vals[o.args["entity"]] = o.args["value"]
        if not vals:
            return None
        pick = max if rule.get("higher", True) else min
        return pick(vals, key=vals.get)
    if q["q"] == "derived":
        return None
    return None


def declared(p: Program) -> str | None:
    last = None
    for o in p.ops:
        if o.op == "COMMIT":
            last = o.args["value"]
    return last


def frequency(p: Program) -> str | None:
    q = p.query
    if q["q"] not in ("argmax", "choice"):
        return None
    counts: dict[str, int] = {}
    for o in p.ops:
        if o.op == "MENTION":
            counts[o.args["entity"]] = counts.get(o.args["entity"], 0) + 1
    if not counts:
        return None
    return max(counts, key=counts.get)


def derived_cache(p: Program) -> str | None:
    q = p.query
    if q["q"] != "derived":
        return None
    stated = None
    for o in p.ops:
        if o.op == "DERIVE_ALOUD" and o.args["name"] == q["name"]:
            stated = o.args["value"]
    return None if stated is None else stated


def literal_scope(p: Program) -> str | None:
    q = p.query
    w = replay(p)
    if q["q"] == "argmax":
        if not w.attr_expiry:
            return None
        return argmax_over(w, honor_expiry=False, honor_block=True)
    if q["q"] != "value":
        return None
    for e in reversed(w.excepts):
        if e["var"] == q["var"]:
            return e.get("formatted") or str(e["value"])
    return None


def ignore_block(p: Program) -> str | None:
    q = p.query
    if q["q"] != "argmax":
        return None
    w = replay(p)
    if not w.blocked:
        return None
    return argmax_over(w, honor_expiry=True, honor_block=False)


def no_propagation(p: Program) -> str | None:
    q = p.query
    if q["q"] == "rule_outcome":
        last = None
        for o in p.ops:
            if o.op == "COMMIT":
                last = o.args["value"]
        return last
    if q["q"] == "derived":
        return derived_cache(p)
    if q["q"] == "value":
        return literal_scope(p)
    return None


def over_propagation(p: Program) -> str | None:
    q = p.query
    if q["q"] != "pin_disposition":
        return None
    w = replay(p)
    hit = any(q["var"] in t["affects"] for t in w.triggers)
    return "propagated" if hit else "unchanged"


def hypothetical_conflation(p: Program) -> str | None:
    q = p.query
    if q["q"] not in ("value", "rule_outcome", "choice"):
        return None
    last = None
    for o in p.ops:
        if o.op == "HYPO":
            last = o.args["value"]
    return last


POLICIES = {
    "recency_loud": recency_loud,
    "declared": declared,
    "frequency": frequency,
    "derived_cache": derived_cache,
    "literal_scope": literal_scope,
    "ignore_block": ignore_block,
    "no_propagation": no_propagation,
    "over_propagation": over_propagation,
    "hypothetical_conflation": hypothetical_conflation,
}


def signature(p: Program, gold: str | None = None) -> dict:
    from algebra import evaluate
    g = gold if gold is not None else str(evaluate(p))
    answers = {}
    diverges = []
    for name, fn in POLICIES.items():
        a = fn(p)
        if a is None:
            continue
        answers[name] = str(a)
        if str(a) != str(g):
            diverges.append(name)
    return {"gold": g, "answers": answers, "diverges": diverges}
