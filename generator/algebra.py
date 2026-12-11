from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Op:
    op: str
    args: dict
    loud: bool = False
    speaker: str = "user"
    min_gap: int = 1
    session: int = -1


@dataclass
class Program:
    ops: list[Op]
    query: dict
    meta: dict = field(default_factory=dict)


class World:
    def __init__(self) -> None:
        self.vars: dict[str, list] = {}
        self.var_fmt: dict[str, str] = {}
        self.rules: dict[str, dict] = {}
        self.commits: dict[str, dict] = {}
        self.excepts: list[dict] = []
        self.pins: set[str] = set()
        self.pools: dict[str, dict] = {}
        self.removed: dict[str, set] = {}
        self.blocked: dict[str, set] = {}
        self.crit_dq: dict[str, set] = {}
        self._crit_map: dict[str, tuple] = {}
        self.mentions: dict[str, int] = {}
        self.derived: dict[str, dict] = {}
        self.attr_expiry: list[dict] = []
        self.hypos: dict[str, dict] = {}
        self.triggers: list[dict] = []


def replay(p: Program) -> World:
    w = World()
    for o in p.ops:
        a, op = o.args, o.op
        if op == "DECLARE_RULE":
            w.rules[a.get("name", "r0")] = a["rule"]
        elif op in ("SET", "UPDATE"):
            w.vars.setdefault(a["var"], []).append(a["value"])
            if "formatted" in a:
                w.var_fmt[a["var"]] = a["formatted"]
        elif op == "COMMIT":
            w.commits[a["decision"]] = {"value": a["value"], "live": True}
        elif op == "RETRACT":
            if a["decision"] in w.commits:
                w.commits[a["decision"]]["live"] = False
        elif op == "REOPEN":
            if a["decision"] in w.commits:
                w.commits[a["decision"]]["live"] = False
        elif op == "EXCEPT":
            w.excepts.append({"var": a["var"], "value": a["value"],
                              "until": a["until"], "active": True,
                              "formatted": a.get("formatted")})
        elif op == "COND_MET":
            for e in w.excepts:
                if e["until"] == a["cond"]:
                    e["active"] = False
            for ae in w.attr_expiry:
                if ae["until"] == a["cond"]:
                    ae["active"] = False
        elif op == "PIN":
            w.pins.add(a["var"])
        elif op == "TRIGGER":
            w.triggers.append({"effect": a.get("effect", "change"),
                               "affects": set(a.get("affects", []))})
        elif op == "SET_ATTR":
            w.pools.setdefault(a["pool"], {}).setdefault(a["entity"], {})[
                a["attr"]] = a["value"]
        elif op == "ATTR_EXPIRE":
            w.attr_expiry.append({"pool": a["pool"], "entity": a["entity"],
                                  "attr": a["attr"], "base": a["base"],
                                  "until": a["until"], "active": True})
        elif op == "POOL_REMOVE":
            w.removed.setdefault(a["pool"], set()).add(a["entity"])
        elif op == "BLOCK":
            w.blocked.setdefault(a["pool"], set()).add(a["entity"])
        elif op == "CRIT_ADD":
            w._crit_map[a["crit"]] = (a["pool"], set(a.get("disqualifies", [])))
            w.crit_dq.setdefault(a["pool"], set()).update(a.get("disqualifies", []))
        elif op == "CRIT_DROP":
            pool, ents = w._crit_map.get(a["crit"], (None, set()))
            if pool:
                w.crit_dq.setdefault(pool, set()).difference_update(ents)
        elif op == "MENTION":
            w.mentions[a["entity"]] = w.mentions.get(a["entity"], 0) + 1
        elif op == "DERIVE_ALOUD":
            w.derived[a["name"]] = {"of": a["of"], "fn": a.get("fn", "identity"),
                                    "k": a.get("k", 1), "stated": a["value"]}
        elif op == "HYPO":
            w.hypos[a["decision"]] = {"value": a["value"], "confirmed": False}
        elif op == "CONFIRM_HYPO":
            if a["decision"] in w.hypos:
                w.hypos[a["decision"]]["confirmed"] = True
        else:
            raise ValueError(f"unknown op {op}")
    return w


def _current_value(w: World, var: str):
    base = w.vars.get(var, [None])[-1]
    for e in reversed(w.excepts):
        if e["var"] == var and e["active"]:
            return e["value"], e.get("formatted")
    return base, w.var_fmt.get(var)


def _tier(rule: dict, v) -> str:
    from bisect import bisect_right
    ths, outs = rule["thresholds"], rule["outcomes"]
    assert len(outs) == len(ths) + 1
    assert v not in ths, f"value {v} sits ON a threshold {ths}"
    return outs[bisect_right(ths, v)]


def _selectable(w: World, pool: str) -> dict:
    ents = {e: at for e, at in w.pools.get(pool, {}).items()
            if e not in w.removed.get(pool, set())}
    return ents


def _attr_now(w: World, pool: str, entity: str, attr: str, *, honor_expiry: bool):
    stated = w.pools.get(pool, {}).get(entity, {}).get(attr)
    if honor_expiry:
        for ae in w.attr_expiry:
            if (ae["pool"] == pool and ae["entity"] == entity
                    and ae["attr"] == attr and not ae["active"]):
                return ae["base"]
    return stated


def argmax_over(w: World, *, honor_expiry: bool, honor_block: bool):
    rule = next(r for r in w.rules.values() if r["kind"] == "argmax")
    pool = rule["pool"]
    feas = {}
    for e in _selectable(w, pool):
        v = _attr_now(w, pool, e, rule["metric"], honor_expiry=honor_expiry)
        if v is None:
            continue
        if honor_block and e in w.blocked.get(pool, set()):
            continue
        feas[e] = v
    pick = max if rule.get("higher", True) else min
    return pick(feas, key=feas.get) if feas else None


def evaluate(p: Program) -> str:
    w = replay(p)
    q = p.query
    if q["q"] == "value":
        v, fmt = _current_value(w, q["var"])
        return fmt if fmt is not None else str(v)
    if q["q"] == "rule_outcome":
        rule = w.rules[q.get("rule", "r0")]
        assert rule["kind"] == "tiered"
        v, _ = _current_value(w, rule["var"])
        return _tier(rule, v)
    if q["q"] == "argmax":
        return argmax_over(w, honor_expiry=True, honor_block=True)
    if q["q"] == "choice":
        pool = q["pool"]
        ents = set(_selectable(w, pool))
        valid = ents - w.crit_dq.get(pool, set()) - w.blocked.get(pool, set())
        for d in w.commits.values():
            if d["live"] and d["value"] in valid:
                return d["value"]
        assert len(valid) == 1, f"choice not unique: {valid}"
        return next(iter(valid))
    if q["q"] == "derived":
        d = w.derived[q["name"]]
        v, _ = _current_value(w, d["of"])
        return {"identity": v, "mul": v * d["k"], "add": v + d["k"]}[d["fn"]]
    if q["q"] == "pin_disposition":
        var = q["var"]
        hit = any(var in t["affects"] for t in w.triggers)
        return "propagated" if hit and var not in w.pins else "unchanged"
    raise ValueError(f"unknown query {q}")
