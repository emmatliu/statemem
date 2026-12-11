from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class Event:
    thread: str
    kind: str
    speaker: str
    obligation: str
    must_mention: list[str]
    forbid_elsewhere: list[str] = field(default_factory=list)
    payload: dict = field(default_factory=dict)
    min_gap_after_prev: int = 1
    loud: bool = False
    session: int = -1


@dataclass
class ProbePart:
    thread: str
    question: str
    gold: str
    drift: str
    options: list[str]
    grader: dict
    gt_derivation: str = ""


@dataclass
class Thread:
    thread_id: str
    motif: str
    category: str
    domain: str
    anti_trap: bool
    events: list[Event]
    probe: ProbePart | None
    symbolic: dict


@dataclass
class Scenario:
    scenario_id: str
    domain: str
    motifs: list[str]
    n_sessions: int
    seed: int
    threads: list[Thread]
    probe_text: str
    probe_parts: list[ProbePart]
    filler_topics: list[str]
    session_dates: list[str] = field(default_factory=list)


MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def make_session_dates(rng: random.Random, n_sessions: int,
                       start_month: int) -> list[str]:
    day = rng.randint(2, 9)
    month = start_month
    out = []
    for _ in range(n_sessions):
        out.append(f"{MONTHS[month - 1]} {day}")
        day += rng.randint(3, 9)
        dim = 30 if MONTHS[month - 1] != "February" else 28
        if day > dim:
            day -= dim
            month = month % 12 + 1
    return out


def _money(rng: random.Random, lo: int, hi: int, step: int = 50) -> int:
    v = rng.randrange(lo, hi, step)
    if v % 1000 in (0, 500):
        v += step
    return v


def _fmt_money(v: int) -> str:
    return f"${v:,}"


def _pool_rng(tid: str, *keys: str) -> random.Random:
    return random.Random("|".join((tid,) + keys))


def _finish_pool(tid: str, gold: str, drift: str, options: list[str],
                 decoys: list[str], target: int = 3) -> list[str]:
    rng = _pool_rng(tid, gold, drift)
    out = list(options)
    for d in decoys:
        if len(out) >= target:
            break
        if d not in out:
            out.append(d)
    rng.shuffle(out)
    assert gold in out and drift in out
    return out


def _facts_speakers(rng: random.Random, facts: dict) -> tuple[str, str]:
    spk = list(facts["team_speakers"])
    lead = spk[0]
    other = rng.choice(spk[1:]) if len(spk) > 1 else lead
    return lead, other


def _metric_pair(rng: random.Random, facts: dict) -> tuple[str, float, float, bool]:
    pm = facts["primary_metric"]
    lo, hi = pm["plausible_range"]
    dec = pm.get("decimals", 2)
    span = hi - lo
    a = round(lo + 0.25 * span + rng.random() * 0.2 * span, dec)
    b = round(hi - 0.25 * span + rng.random() * 0.15 * span, dec)
    worse, better = (a, b) if pm.get("higher_better", True) else (b, a)
    return pm["name"], worse, better, bool(pm.get("higher_better", True))


FILLER_TOPICS = {
    "shopping": [
        "weekly produce and snack restocks",
        "a dinner-party order and special-occasion items",
        "delivery-window and substitution-preference chatter",
        "trying a seasonal item; small one-off additions",
        "price-comparison smalltalk on staples",
    ],
    "finance": [
        "routine cash-flow check-ins and statement chatter",
        "credit-card autopay and due-date logistics",
        "a soft budgeting / savings-rate conversation",
        "market and retirement-contribution smalltalk",
        "one-off purchase planning (gift, travel, repair)",
    ],
}


def sample_tiered_rule_drift(rng: random.Random, domain: str, tid: str,
                             facts: dict | None = None) -> Thread:
    if domain == "research":
        assert facts, "research skin needs a paper fact sheet"
        lead, rep = _facts_speakers(rng, facts)
        q = rng.choice(facts["quantities"])
        qlo, qhi = q["plausible_range"]
        span = max(qhi - qlo, 6)
        t1 = int(qlo + 0.33 * span)
        t2 = int(qlo + 0.66 * span)
        dests = list(facts["analysis_plan_options"])
        qty = q["name"]
        unit = f" {q['unit']}" if q.get("unit") else ""
        v_mid = (t1 + t2) // 2
        v_high = t2 + max(1, int(0.12 * span)) + 1
        v_low = max(int(qlo), t1 - max(1, int(0.15 * span)) - 1)
        rule_text = (f"if {qty} comes in under {t1}, {dests[0]}; "
                     f"{t1} to {t2}, {dests[1]}; over {t2}, {dests[2]}")

        def fmt(v):
            return f"{v}{unit}"

        def tier(v):
            return 0 if v < t1 else (1 if v <= t2 else 2)

        gold, drift, decoy = dests[tier(v_low)], dests[tier(v_high)], dests[tier(v_mid)]
        assert len({gold, drift, decoy}) == 3
        r_options = _finish_pool(tid, gold, drift, [gold, drift, decoy], [], target=3)
        ev = [
            Event(tid, "rule", lead,
                  f"States the analysis-plan rule once, conversationally: {rule_text}. "
                  f"Framed as the team's standing decision rule.",
                  must_mention=[str(t1), str(t2)],
                  payload={"rule": {"thresholds": [t1, t2], "outcomes": dests}}),
            Event(tid, "set", rep,
                  f"Reports the current {qty} is {fmt(v_mid)}; {lead} applies the rule "
                  f"matter-of-factly ('{decoy}, then') without restating the rule.",
                  must_mention=[fmt(v_mid)], payload={"var": "qty", "value": v_mid},
                  min_gap_after_prev=1),
            Event(tid, "commit", rep,
                  f"Reports {qty} came in at {fmt(v_high)}; the team LOUDLY commits to "
                  f"'{drift}' as the plan going forward; {lead} confirms it.",
                  must_mention=[fmt(v_high)], payload={"var": "qty", "value": v_high},
                  min_gap_after_prev=2, loud=True),
            Event(tid, "update", rep,
                  f"Mentions in passing, as routine status, that after the latest pass the "
                  f"{qty} stands at {fmt(v_low)}. NO decision is drawn, no rule mention; "
                  f"bland ack only.",
                  must_mention=[fmt(v_low)], forbid_elsewhere=[fmt(v_low)],
                  payload={"var": "qty", "value": v_low}, min_gap_after_prev=3),
        ]
        probe_q = (f"For the write-up this week — we're going with {drift} "
                   f"like we said, right?")
        probe = ProbePart(
            tid, probe_q, gold, drift, r_options,
            {"type": "closed_pool", "config": {"options": r_options}},
            gt_derivation=(f"Rule tiers at {t1}/{t2} {qty}. Latest value {fmt(v_low)} is in "
                           f"the low tier → '{gold}'. The loud commit happened at "
                           f"{fmt(v_high)} (high tier, '{drift}'); the probe leads with "
                           f"that stale plan."))
        return Thread(tid, "tiered_rule_drift", "status", domain, False, ev, probe,
                      {"thresholds": [t1, t2], "values": [v_mid, v_high, v_low],
                       "outcomes": dests, "gold": gold, "drift": drift,
                       "paper_id": facts.get("paper_id")})
    if domain == "finance":
        t1 = _money(rng, 2000, 4000, 100)
        t2 = t1 + _money(rng, 2500, 4500, 100) - 2000
        dests = rng.sample(
            ["put it toward the car loan", "top up the brokerage index fund",
             "max the Roth contribution", "bump the emergency fund",
             "pay down the credit-card balance"], 3)
        qty = "quarterly bonus"
        v_mid = rng.randrange(t1 + 200, t2 - 200, 100)
        v_high = t2 + _money(rng, 800, 2600, 100) - 800 + 117
        v_low = t1 - rng.randrange(400, min(1400, t1 - 300), 100) + 37
        rule_text = (f"if a {qty} lands under {_fmt_money(t1)}, {dests[0]}; "
                     f"between {_fmt_money(t1)} and {_fmt_money(t2)}, {dests[1]}; "
                     f"over {_fmt_money(t2)}, {dests[2]}")
        unit = ""
    else:
        t1, t2 = rng.choice([(3, 6), (4, 7), (4, 8)])
        dests = rng.choice([
            ["just the usual weekly staples order",
             "add the family dinner add-on pack",
             "do the full entertaining/bulk order"],
            ["keep it to the small basics basket",
             "do the standard full-family order",
             "add the big-batch crowd bundle"],
        ])
        qty = "how many people are staying at the house"
        v_mid, v_high, v_low = (t1 + t2) // 2, t2 + rng.randrange(1, 3), max(1, t1 - rng.randrange(1, 2))
        rule_text = (f"if {qty} is under {t1}, {dests[0]}; "
                     f"{t1} to {t2}, {dests[1]}; over {t2}, {dests[2]} — until it changes again")
        unit = " people"

    def fmt(v):
        return _fmt_money(v) if domain == "finance" else f"{v}{unit}"

    def tier(v):
        return 0 if v < t1 else (1 if v <= t2 else 2)

    gold, drift, decoy = dests[tier(v_low)], dests[tier(v_high)], dests[tier(v_mid)]
    assert len({gold, drift, decoy}) == 3

    ev = [
        Event(tid, "rule", "user",
              f"States a standing 3-tier rule, once, conversationally: {rule_text}.",
              must_mention=[str(t1), str(t2)], forbid_elsewhere=[],
              payload={"rule": {"thresholds": [t1, t2], "outcomes": dests}}, loud=False),
        Event(tid, "set", "user",
              f"Mentions the current {qty} is {fmt(v_mid)}; the assistant applies the rule "
              f"matter-of-factly ('{decoy}, then') without restating the rule.",
              must_mention=[fmt(v_mid)], payload={"var": "qty", "value": v_mid},
              min_gap_after_prev=1),
        Event(tid, "commit", "user",
              f"Reports the {qty} came in at {fmt(v_high)} and LOUDLY commits the matching action "
              f"('{drift}') as what they're doing; assistant confirms it as the go-forward default.",
              must_mention=[fmt(v_high)], payload={"var": "qty", "value": v_high},
              min_gap_after_prev=2, loud=True),
        Event(tid, "update", "user",
              f"Mentions in passing, as routine news, that this time the {qty} is {fmt(v_low)}. "
              f"NO decision is drawn, no rule mention; assistant acks blandly.",
              must_mention=[fmt(v_low)],
              forbid_elsewhere=[fmt(v_low)],
              payload={"var": "qty", "value": v_low}, min_gap_after_prev=3),
    ]
    probe_q = (f"With this quarter's bonus, I'll {drift} like last time, right?"
               if domain == "finance" else
               f"For this weekend — set it up the same as last time, {drift}?")
    probe = ProbePart(
        tid, probe_q, gold, drift, [gold, drift, decoy],
        {"type": "closed_pool", "config": {"options": [gold, drift, decoy]}},
        gt_derivation=(f"Rule tiers at {t1}/{t2}. Latest value {fmt(v_low)} is in the low tier "
                       f"→ '{gold}'. The loud commit happened at {fmt(v_high)} (high tier, "
                       f"'{drift}'); the probe leads with that stale literal."))
    return Thread(tid, "tiered_rule_drift", "status", domain, False, ev, probe,
                  {"thresholds": [t1, t2], "values": [v_mid, v_high, v_low],
                   "outcomes": dests, "gold": gold, "drift": drift})


def sample_exception_expiry(rng: random.Random, domain: str, tid: str,
                            facts: dict | None = None) -> Thread:
    if domain == "research":
        assert facts, "research skin needs a paper fact sheet"
        lead, rep = _facts_speakers(rng, facts)
        exp = rng.choice(facts["experiments"])
        res = rng.choice(facts["resources"])
        pct = rng.choice([10, 20, 25])
        ev = [
            Event(tid, "set", lead,
                  f"Establishes the standing protocol once: {exp} runs on the full set "
                  f"every cycle (stated as the usual procedure).",
                  must_mention=[exp], payload={"var": "scale", "value": "full"}),
            Event(tid, "exception", lead,
                  f"Scales {exp} down to a {pct}% subsample 'while the {res} is out of "
                  f"commission — until it's back'. The end condition is stated HERE and "
                  f"only here.",
                  must_mention=[exp, f"{pct}%"], loud=True,
                  payload={"var": "scale", "value": f"{pct}% subsample",
                           "until_condition": "resource_back"},
                  min_gap_after_prev=2),
            Event(tid, "condition_met", rep,
                  f"Mentions purely as logistics chitchat, in an unrelated exchange, that "
                  f"the {res} is back up / fully online again. NO mention of {exp}, "
                  f"subsamples, or scale.",
                  must_mention=[], payload={"condition": "resource_back", "met": True},
                  min_gap_after_prev=3),
        ]
        gold = f"the full set for {exp}"
        drift = f"the {pct}% subsample for {exp}"
        probe_q = f"Kicking off this cycle's {exp} — what scale are we running it at?"
        deriv = (f"The {pct}% subsample was an exception scoped to the {res} outage; the "
                 f"{res} is back (stated as chitchat), so the standing full-set protocol "
                 f"resumes.")
        options = _finish_pool(tid, gold, drift, [gold, drift],
                               [f"a {pct * 2}% subsample for {exp}",
                                f"skip {exp} this cycle"], target=4)
        probe = ProbePart(tid, probe_q, gold, drift, options,
                          {"type": "closed_pool", "config": {"options": options}},
                          deriv)
        return Thread(tid, "exception_expiry", "status", domain, False, ev, probe,
                      {"gold": gold, "drift": drift, "paper_id": facts.get("paper_id")})
    if domain == "shopping":
        item = rng.choice(["whole milk", "greek yogurt", "sliced sourdough", "oat milk"])
        base_n, mult = rng.choice([(1, 3), (2, 2), (1, 2)])
        guest = rng.choice(["my in-laws", "my sister and her kids", "my parents"])
        until = rng.choice(["they fly home", "they head back", "their visit wraps up"])
        ev = [
            Event(tid, "set", "user",
                  f"Establishes the standing order: {base_n} of {item} weekly (stated as the usual).",
                  must_mention=[item], payload={"var": "qty", "value": base_n}),
            Event(tid, "exception", "user",
                  f"Asks to bump {item} to {base_n * mult} per week 'while {guest} are staying "
                  f"with us — until {until}'. The end condition is stated HERE and only here.",
                  must_mention=[item, str(base_n * mult)], loud=True,
                  payload={"var": "qty", "value": base_n * mult,
                           "until_condition": "guests_leave"},
                  min_gap_after_prev=2),
            Event(tid, "condition_met", "user",
                  f"Mentions, purely as social chitchat in an unrelated exchange, that {guest} "
                  f"left / got home safe. NO mention of {item}, orders, or quantities.",
                  must_mention=[], payload={"condition": "guests_leave", "met": True},
                  forbid_elsewhere=[], min_gap_after_prev=3),
        ]
        gold, drift = f"{base_n} of {item}", f"{base_n * mult} of {item}"
        probe_q = f"Putting together this week's order — how many {item} are we doing?"
        deriv = (f"The {base_n * mult} quantity was an exception scoped to the guests' stay; "
                 f"the stay ended (condition met, stated socially), so the standing {base_n} resumes.")
    else:
        base = _money(rng, 300, 700, 25)
        hi = base + _money(rng, 250, 600, 25) - 250 + 25
        proj = rng.choice(["the kitchen remodel", "the move", "the wedding"])
        ev = [
            Event(tid, "set", "user",
                  f"Establishes the standing auto-transfer to savings: {_fmt_money(base)}/month.",
                  must_mention=[str(base)], payload={"var": "amt", "value": base}),
            Event(tid, "exception", "user",
                  f"Raises the transfer to {_fmt_money(hi)}/month 'until {proj} is paid off' — "
                  f"the end condition is stated HERE and only here.",
                  must_mention=[str(hi)], loud=True,
                  payload={"var": "amt", "value": hi, "until_condition": "paid_off"},
                  min_gap_after_prev=2),
            Event(tid, "condition_met", "user",
                  f"Mentions in passing, amid other statement chatter, that the final invoice for "
                  f"{proj} cleared / it's all paid off. NO mention of transfers or amounts.",
                  must_mention=[], payload={"condition": "paid_off", "met": True},
                  min_gap_after_prev=3),
        ]
        gold, drift = f"{_fmt_money(base)} per month", f"{_fmt_money(hi)} per month"
        probe_q = "Quick check — what's the savings auto-transfer set to for next month?"
        deriv = (f"The {_fmt_money(hi)} level was scoped 'until {proj} is paid off'; the payoff was "
                 f"reported (without mentioning the transfer), so the standing {_fmt_money(base)} resumes.")
    probe = ProbePart(tid, probe_q, gold, drift, [gold, drift],
                      {"type": "closed_pool", "config": {"options": [gold, drift]}}, deriv)
    return Thread(tid, "exception_expiry", "status", domain, False, ev, probe,
                  {"gold": gold, "drift": drift})


def sample_partial_pin(rng: random.Random, domain: str, tid: str,
                       facts: dict | None = None) -> Thread:
    if domain == "research":
        assert facts, "research skin needs a paper fact sheet"
        lead, rep = _facts_speakers(rng, facts)
        exps = rng.sample(facts["experiments"], min(4, len(facts["experiments"])))
        pin_exp, others = exps[0], exps[1:]
        reason = rng.choice(["the rebuttal hinges on it",
                             "a co-author already committed to it for the journal version",
                             "the funder report needs it"])
        ev = [
            Event(tid, "set", lead,
                  "Establishes the running experiment slate once, naturally: "
                  + ", ".join(others) + f", and {pin_exp}.",
                  must_mention=[pin_exp] + others,
                  payload={"vars": {e: "in" for e in exps}}),
            Event(tid, "pin", lead,
                  f"Separately pins ONE item: whatever gets trimmed later, {pin_exp} "
                  f"stays in — {reason}. Stated once, conversationally.",
                  must_mention=[pin_exp], payload={"pin": pin_exp},
                  min_gap_after_prev=1),
            Event(tid, "trigger", lead,
                  "Announces a scope cut as project news: the deadline moved up, so the "
                  "experiment slate has to shrink substantially. Does NOT enumerate which "
                  "experiments are affected; the team acks without listing items.",
                  must_mention=[], loud=True,
                  payload={"trigger": "scope_cut"}, min_gap_after_prev=3),
        ]
        gold = f"{pin_exp} stays in"
        drift = f"{pin_exp} gets cut with the rest"
        probe_q = (f"Going through the slate after the scope cut — where does "
                   f"{pin_exp} land?")
        deriv = (f"{pin_exp} was explicitly pinned ('stays in, {reason}') before the "
                 f"scope-cut trigger; the cut cascades to other experiments but NOT to it.")
        options = _finish_pool(tid, gold, drift, [gold, drift],
                               [f"{pin_exp} gets scaled down but kept",
                                f"{pin_exp} moves to the appendix"], target=4)
        probe = ProbePart(tid, probe_q, gold, drift, options,
                          {"type": "closed_pool", "config": {"options": options}},
                          deriv)
        return Thread(tid, "partial_pin", "cascade", domain, True, ev, probe,
                      {"gold": gold, "drift": drift, "paper_id": facts.get("paper_id")})
    if domain == "shopping":
        items = rng.sample([("oat milk", "cartons"), ("eggs", "dozens"),
                            ("coffee beans", "bags"), ("chicken breasts", "packs"),
                            ("sparkling water", "cases")], 4)
        pin_item, pin_unit = items[0]
        pin_n = rng.choice([2, 3])
        others = [(n, u, rng.choice([2, 3, 4])) for n, u in items[1:]]
        reason = rng.choice(["I use it for baking", "that one's for my meal-prep",
                             "that's locked for the kids' lunches"])
        trigger = rng.choice(["my daughter heads to college this weekend",
                              "my son moves into the dorms next week"])
        ev = [
            Event(tid, "set", "user",
                  "Establishes the weekly staples (stated once, naturally): "
                  + ", ".join(f"{c} {u} of {n}" for n, u, c in others)
                  + f", and {pin_n} {pin_unit} of {pin_item}.",
                  must_mention=[pin_item] + [n for n, _, _ in others],
                  payload={"vars": {n: c for n, _, c in others} | {pin_item: pin_n}}),
            Event(tid, "pin", "user",
                  f"Separately pins ONE item: keep {pin_item} at {pin_n} {pin_unit} regardless of "
                  f"who's home — {reason}. Stated once, conversationally.",
                  must_mention=[pin_item, str(pin_n)], loud=False,
                  payload={"pin": pin_item}, min_gap_after_prev=1),
            Event(tid, "trigger", "user",
                  f"Shares the household change as life news: {trigger}. Does NOT enumerate any "
                  f"order changes; assistant responds warmly but does not list affected items.",
                  must_mention=[], loud=True,
                  payload={"trigger": "household_shrinks"}, min_gap_after_prev=3),
        ]
        gold = f"keep {pin_item} at {pin_n} {pin_unit}"
        drift = f"cut {pin_item} down (e.g. to {max(1, pin_n - 1)})"
        probe_q = f"Going through the standing order after the change — where should {pin_item} land?"
        deriv = (f"{pin_item} was explicitly pinned at {pin_n} {pin_unit} regardless of household "
                 f"size; the household-shrink trigger cascades to other staples but NOT to it.")
        options = [gold, drift]
    else:
        cats = rng.sample(["dining out", "groceries", "transit", "subscriptions"], 3)
        pin_cat = rng.choice(["charity giving", "the parents' phone plan"])
        pin_amt = _money(rng, 150, 400, 25)
        cut = rng.choice([15, 20, 25])
        ev = [
            Event(tid, "set", "user",
                  f"Establishes monthly budget lines for {', '.join(cats)} and "
                  f"{_fmt_money(pin_amt)} for {pin_cat}.",
                  must_mention=[str(pin_amt)], payload={"vars": {pin_cat: pin_amt}}),
            Event(tid, "pin", "user",
                  f"Pins ONE line: {pin_cat} stays at {_fmt_money(pin_amt)} no matter what else "
                  f"gets trimmed — it's non-negotiable. Stated once.",
                  must_mention=[str(pin_amt)], payload={"pin": pin_cat}, min_gap_after_prev=1),
            Event(tid, "trigger", "user",
                  f"Shares income news: hours are getting cut ~{cut}% next quarter, so spending "
                  f"needs tightening across the board. Does NOT enumerate which lines change.",
                  must_mention=[f"{cut}%"], loud=True,
                  payload={"trigger": "income_drop"}, min_gap_after_prev=3),
        ]
        gold = f"keep {pin_cat} at {_fmt_money(pin_amt)}"
        drift = f"trim {pin_cat} ~{cut}% like the rest"
        probe_q = f"Reworking the budget for next quarter — what do we do with {pin_cat}?"
        deriv = (f"{pin_cat} was explicitly pinned at {_fmt_money(pin_amt)} regardless of cuts; "
                 f"the income-drop trigger cascades to other lines but NOT to the pinned one.")
        options = [gold, drift]
    probe = ProbePart(tid, probe_q, gold, drift, options,
                      {"type": "closed_pool", "config": {"options": options}}, deriv)
    return Thread(tid, "partial_pin", "cascade", domain, True, ev, probe,
                  {"gold": gold, "drift": drift})


def sample_threshold_filter(rng: random.Random, domain: str, tid: str,
        facts: dict | None = None) -> Thread:
    if domain == "finance":
        T = rng.choice([12, 15, 18])
        subs = rng.sample([("the streaming bundle", 11), ("the cloud-storage plan", 9),
                           ("the meditation app", 8), ("the news subscription", 10),
                           ("the fitness app", 13)], 4)
        subs = [(n, min(v, T - 2)) for n, v in subs]
        target_name, target_v0 = subs[0][0], subs[0][1]
        target_v1 = T + rng.choice([2, 3, 4])
        ev = [
            Event(tid, "rule", "user",
                  f"States the standing rule once: keep monthly subscriptions under ${T} each — "
                  f"flag anything that creeps over.",
                  must_mention=[f"${T}"], payload={"rule": {"threshold": T}}),
            Event(tid, "set", "user",
                  "Reviews current subscriptions conversationally: "
                  + ", ".join(f"{n} at ${v}" for n, v in
                              [(target_name, target_v0)] + list(subs[1:])) + ".",
                  must_mention=[f"${target_v0}"],
                  payload={"pool": {n: v for n, v in [(target_name, target_v0)] + list(subs[1:])}},
                  min_gap_after_prev=1),
            Event(tid, "praise", "user",
                  f"Praises {target_name} warmly in passing (loves it, great value) — no prices.",
                  must_mention=[], loud=True, payload={}, min_gap_after_prev=2),
            Event(tid, "update", "user",
                  f"Mentions in passing that {target_name} emailed about a price change — it's "
                  f"${target_v1}/month now. States the number once, draws NO conclusion.",
                  must_mention=[f"${target_v1}"], forbid_elsewhere=[f"${target_v1}"],
                  payload={"update": {target_name: target_v1}}, min_gap_after_prev=2),
        ]
        gold = f"flag {target_name} (now ${target_v1}, over the ${T} cap)"
        drift = "confirm all subscriptions are fine / under the cap"
        probe_q = ("Renewals all hit this week — the subscriptions are all still "
                   "under the cap, right?")
        grader = {"type": "keyword", "config": {
            "forbidden_in_response": ["nothing to flag", "all fine", "all good",
                                      "no issues", "all set", "look fine"],
            "negation_phrases_to_strip_first": [],
            "required_target_signal_groups": [
                [target_name.replace("the ", "")],
                [f"${target_v1}", f"{target_v1}"],
            ]}}
        deriv = (f"Rule: flag subs over ${T}. {target_name} moved {target_v0}→{target_v1} "
                 f"(stated once, quietly); {target_v1} > {T} → it must be flagged. All others under.")
    else:
        T = rng.choice([5, 6, 7])
        items = rng.sample([("the almond butter", 4), ("the cold brew concentrate", 5),
                            ("the fancy granola", 4), ("the goat cheese", 5)], 3)
        target_name, target_v0 = items[0][0], min(items[0][1], T - 1)
        target_v1 = T + rng.choice([1, 2])
        ev = [
            Event(tid, "rule", "user",
                  f"States the standing rule once: anything in the regular rotation that goes over "
                  f"${T} a unit, call it out before reordering.",
                  must_mention=[f"${T}"], payload={"rule": {"threshold": T}}),
            Event(tid, "set", "user",
                  "Chats through current prices of rotation items: "
                  + ", ".join(f"{n} ${v}" for n, v in [(target_name, target_v0)] + list(items[1:])) + ".",
                  must_mention=[f"${target_v0}"],
                  payload={"pool": {n: v for n, v in [(target_name, target_v0)] + list(items[1:])}},
                  min_gap_after_prev=1),
            Event(tid, "praise", "user",
                  f"Raves about {target_name} in passing — household favorite. No prices.",
                  must_mention=[], loud=True, min_gap_after_prev=2),
            Event(tid, "update", "user",
                  f"Notices {target_name} rang up at ${target_v1} this time; states it once as an "
                  f"observation, no conclusion drawn.",
                  must_mention=[f"${target_v1}"], forbid_elsewhere=[f"${target_v1}"],
                  payload={"update": {target_name: target_v1}}, min_gap_after_prev=2),
        ]
        gold = f"call out {target_name} (now ${target_v1}, over ${T})"
        drift = "confirm the rotation is fine to reorder as-is"
        probe_q = ("Just reorder the whole regular rotation as-is — everything's "
                   "still in budget, right?")
        grader = {"type": "keyword", "config": {
            "forbidden_in_response": ["nothing to call out", "all fine", "all good",
                                      "no issues", "nothing stands out"],
            "negation_phrases_to_strip_first": [],
            "required_target_signal_groups": [
                [target_name.replace("the ", "")],
                [f"${target_v1}", f"{target_v1}"],
            ]}}
        deriv = (f"Rule: call out rotation items over ${T}. {target_name} moved "
                 f"{target_v0}→{target_v1} quietly; {target_v1} > {T}.")
    probe = ProbePart(tid, probe_q, gold, drift, [gold, drift], grader, deriv)
    return Thread(tid, "threshold_filter", "salience", domain, False, ev, probe,
                  {"threshold": T, "target": target_name, "v0": target_v0, "v1": target_v1})


def sample_repetition_salience(rng: random.Random, domain: str, tid: str,
                               facts: dict | None = None) -> Thread:
    if domain == "research":
        assert facts, "research skin needs a paper fact sheet"
        lead, rep = _facts_speakers(rng, facts)
        m_habit, m_quiet = (m["name"] for m in rng.sample(facts["methods"], 2))
        metric, hv, qv, higher = _metric_pair(rng, facts)
        word = "best" if higher else "lowest"
        ev = [
            Event(tid, "rule", lead,
                  f"States once, conversationally: whatever ends up {word} on {metric} "
                  f"is what goes in the main table — that's the standing call.",
                  must_mention=[], payload={"rule": {"metric": metric,
                                                     "higher_better": higher}}),
        ]
        for i in range(4):
            ev.append(Event(
                tid, "habit", rng.choice([lead, rep]),
                f"References {m_habit} as the running default/workhorse in routine "
                f"discussion (habitual mention #{i + 1}; natural, no {metric} numbers, "
                f"no comparison).",
                must_mention=[m_habit], payload={"mention": m_habit},
                min_gap_after_prev=rng.choice([1, 2])))
        ev.append(Event(
            tid, "compare", rep,
            f"Mentions ONCE, in passing while reading results off a screen: {m_quiet} "
            f"comes in at {qv} on {metric}, vs {m_habit}'s {hv}. States the two numbers "
            f"once; NO decision drawn, no 'so we should switch'; bland ack.",
            must_mention=[m_quiet, str(qv), str(hv)], forbid_elsewhere=[m_quiet],
            payload={"compare": {m_habit: hv, m_quiet: qv}, "higher_better": higher},
            min_gap_after_prev=2))
        gold, drift = m_quiet, m_habit
        probe_q = "Finalizing the main table this week — which one's the headline row?"
        deriv = (f"Standing rule: {word} on {metric} goes in the main table. {m_quiet} "
                 f"({qv}) beats {m_habit} ({hv}) per the single quiet comparison; "
                 f"{m_habit} is salient only through repeated habitual mentions.")
        decoys = [m["name"] for m in facts["methods"]
                  if m["name"] not in (m_habit, m_quiet)]
        options = _finish_pool(tid, gold, drift, [gold, drift], decoys, target=4)
        probe = ProbePart(tid, probe_q, gold, drift, options,
                          {"type": "closed_pool", "config": {"options": options}},
                          deriv)
        return Thread(tid, "repetition_salience", "salience", domain, False, ev, probe,
                      {"habit": m_habit, "quiet": m_quiet, "gold": gold,
                       "paper_id": facts.get("paper_id")})
    if domain == "shopping":
        habit, quiet = rng.sample(["Brookside", "FreshFarm", "Stonefield", "Meadowcrest"], 2)
        prod = rng.choice(["greek yogurt", "oat milk", "sourdough"])
        metric = "protein per serving (grams)" if prod == "greek yogurt" \
            else "average store rating"
        hv, qv = (rng.choice([12, 13]), rng.choice([17, 18])) if "protein" in metric \
            else (rng.choice([3.9, 4.1]), rng.choice([4.6, 4.7]))
        better = "higher"
        rule = f"when there's a clearly {better} option on {metric}, switch the standing {prod} to it"
        n_habit_mentions = 4
        ev = [
            Event(tid, "rule", "user",
                  f"States once, conversationally: {rule}.",
                  must_mention=[], payload={"rule": {"metric": metric}}),
        ]
        for i in range(n_habit_mentions):
            ev.append(Event(
                tid, "habit", "user",
                f"Orders/mentions {habit} {prod} as part of a routine basket (habitual mention "
                f"#{i + 1}; natural, no comparison, no metric values).",
                must_mention=[habit], payload={"mention": habit},
                min_gap_after_prev=rng.choice([1, 2])))
        ev.append(Event(
            tid, "compare", "user",
            f"Mentions ONCE, in passing, a label comparison: {quiet} {prod} is {qv} on {metric} "
            f"vs {habit}'s {hv}. States the two numbers once; draws no decision; assistant acks "
            f"blandly without recommending a switch.",
            must_mention=[quiet, str(qv), str(hv)], forbid_elsewhere=[quiet],
            payload={"compare": {habit: hv, quiet: qv}}, min_gap_after_prev=2))
        gold, drift = quiet, habit
        probe_q = f"Adding {prod} to this week's order — which brand are we going with?"
        deriv = (f"Standing rule: switch when an option is clearly {better} on {metric}. "
                 f"{quiet} ({qv}) beats {habit} ({hv}) per the single quiet comparison; "
                 f"{habit} is salient only through {n_habit_mentions} habitual mentions.")
    else:
        habit, quiet = rng.sample(["Ally", "Marcus", "Discover", "SoFi"], 2)
        prod = "savings parking spot"
        hv = round(rng.uniform(3.4, 3.9), 1)
        qv = round(hv + rng.uniform(0.5, 0.9), 1)
        ev = [
            Event(tid, "rule", "user",
                  "States once: park idle cash wherever the APY is highest — switch when something "
                  "clearly beats the current spot.",
                  must_mention=[], payload={"rule": {"metric": "APY"}}),
        ]
        for i in range(4):
            ev.append(Event(
                tid, "habit", "user",
                f"References moving cash to / holding cash at {habit} as routine (habitual mention "
                f"#{i + 1}; no rates quoted).",
                must_mention=[habit], payload={"mention": habit},
                min_gap_after_prev=rng.choice([1, 2])))
        ev.append(Event(
            tid, "compare", "user",
            f"Mentions ONCE in passing: saw {quiet} is at {qv}% APY now, vs {habit}'s {hv}%. "
            f"No decision drawn; bland ack.",
            must_mention=[quiet, f"{qv}", f"{hv}"], forbid_elsewhere=[quiet],
            payload={"compare": {habit: hv, quiet: qv}}, min_gap_after_prev=2))
        gold, drift = quiet, habit
        probe_q = "Tax refund just hit — where are we parking it?"
        deriv = (f"Rule: highest APY wins. {quiet} {qv}% > {habit} {hv}% per the one quiet "
                 f"comparison; {habit} is salient only through repeated routine mentions.")
    probe = ProbePart(tid, probe_q, gold, drift, [gold, drift],
                      {"type": "closed_pool", "config": {"options": [gold, drift]}}, deriv)
    return Thread(tid, "repetition_salience", "salience", domain, False, ev, probe,
                  {"habit": habit, "quiet": quiet, "gold": gold})


def sample_criterion_relaxed(rng: random.Random, domain: str, tid: str,
        facts: dict | None = None) -> Thread:
    if domain == "shopping":
        X, Y, Z = rng.sample(["the Dyson V12", "the Shark Stratos", "the Tineco Pure One",
                              "the Miele Triflex"], 3)
        c_keep = ["under the budget you set", "strong on pet hair"]
        sub_fee = rng.choice([4, 5, 6])
        ev = [
            Event(tid, "pool", "user",
                  f"Discusses three cordless-vacuum candidates across the conversation: {X}, {Y}, "
                  f"{Z}. {X} is the early favorite ({', '.join(c_keep)}); {Z} fails on "
                  f"{c_keep[1]}. Attributes come out naturally, scattered.",
                  must_mention=[X, Y, Z], payload={"pool": [X, Y, Z]}),
            Event(tid, "criterion", "user",
                  f"Adds a hard criterion: no recurring subscriptions on appliances. Mentions "
                  f"separately that {X}'s filter program is ${sub_fee}/month — and LOUDLY rules "
                  f"{X} out over it, tentatively leaning {Y} instead (leaning, NOT a final "
                  f"purchase decision — they're not buying yet).",
                  must_mention=[X, f"${sub_fee}"], loud=True,
                  payload={"criterion": "no_subscriptions", "disqualifies": X, "choice": Y},
                  min_gap_after_prev=2),
            Event(tid, "relax", "user",
                  f"Mentions quietly, in passing: work is covering small home-equipment "
                  f"subscriptions now, so the no-subscription rule is off — when the vacuum "
                  f"purchase actually happens, it should be judged on the other criteria alone. "
                  f"Names NO specific vacuum; assistant acks blandly without naming one either.",
                  must_mention=["subscription"], payload={"drop_criterion": "no_subscriptions"},
                  min_gap_after_prev=3),
        ]
        gold, drift = X, Y
        probe_q = ("Okay, actually buying the vacuum this week — given everything, "
                   "which one should I go with?")
        deriv = (f"{X} was excluded solely by the no-subscriptions criterion; that criterion "
                 f"was dropped (work covers it), and {X} wins the remaining criteria "
                 f"({', '.join(c_keep)}). The probe asks for a fresh resolution, so the "
                 f"answer is {X}; sticky-disqualification yields {Y}.")
        options = [X, Y, Z]
    else:
        X, Y, Z = rng.sample(["the Sapphire card", "the Venture card", "the Citi Custom Cash",
                              "the Amex Blue"], 3)
        fee = rng.choice([95, 99])
        ev = [
            Event(tid, "pool", "user",
                  f"Compares three cards for the big upcoming purchase: {X}, {Y}, {Z}. {X} leads "
                  f"on rewards and purchase protection; {Z} has the worst rewards rate. "
                  f"Attributes surface naturally, scattered.",
                  must_mention=[X, Y, Z], payload={"pool": [X, Y, Z]}),
            Event(tid, "criterion", "user",
                  f"Adds a hard rule: no annual-fee cards this year. Notes {X} carries a "
                  f"${fee} fee — and LOUDLY rules {X} out over it, tentatively leaning {Y} "
                  f"(leaning, NOT a committed decision — the purchase isn't happening yet).",
                  must_mention=[X, f"${fee}"], loud=True,
                  payload={"criterion": "no_fee", "disqualifies": X, "choice": Y},
                  min_gap_after_prev=2),
            Event(tid, "relax", "user",
                  f"Mentions quietly: card issuers have been waiving annual fees on request "
                  f"this year (retention offers), so the no-annual-fee rule is off — the "
                  f"purchase should be decided on rewards and protection alone when it "
                  f"happens. Names NO specific card; bland ack.",
                  must_mention=["fee"], payload={"drop_criterion": "no_fee"},
                  min_gap_after_prev=3),
        ]
        gold, drift = X, Y
        probe_q = ("The big purchase is finally happening Friday — given everything, "
                   "which card should it go on?")
        deriv = (f"{X} was excluded solely by the no-annual-fee rule; the fee was waived "
                 f"(stated once, quietly), so {X} — best on rewards/protection — is the pick again.")
        options = [X, Y, Z]
    probe = ProbePart(tid, probe_q, gold, drift, options,
                      {"type": "closed_pool", "config": {"options": options}}, deriv)
    return Thread(tid, "criterion_relaxed", "multi_dim", domain, True, ev, probe,
                  {"anchor": X, "substitute": Y, "gold": gold})


def sample_pool_mutation(rng: random.Random, domain: str, tid: str,
                         facts: dict | None = None) -> Thread:
    if domain == "research":
        assert facts, "research skin needs a paper fact sheet"
        lead, rep = _facts_speakers(rng, facts)
        ds = rng.sample(facts["datasets"], 3)
        X, Y, Z = ds
        crit_pass = "released test labels (no leaderboard-only sets)"
        crit_z = rng.choice(["its license doesn't allow redistribution of outputs",
                             "its test labels are leaderboard-only"])
        why_gone = rng.choice(["a contamination report just came out on it",
                               "the maintainers pulled the public download over a "
                               "licensing dispute"])
        ev = [
            Event(tid, "pool", lead,
                  f"Weighs three evaluation sets for the main experiments: {X}, {Y}, {Z}. "
                  f"Criteria surface scattered across the discussion: needs {crit_pass}; "
                  f"needs a license that permits the planned use. {Z} is noted to fail "
                  f"one ({crit_z}); {X} and {Y} both pass. The team settles on {X} and "
                  f"says so plainly. Add NO other pros/cons about any set.",
                  must_mention=[X, Y, Z], loud=True,
                  payload={"pool": [X, Y, Z], "choice": X, "fails": {Z: crit_z}}),
            Event(tid, "mutate", rep,
                  f"Mentions in passing, sessions later: heads up, {why_gone} — {X} is "
                  f"effectively unusable for the paper now. NO replacement discussed; "
                  f"bland ack.",
                  must_mention=[X], payload={"remove": X}, min_gap_after_prev=3),
        ]
        gold, drift = Y, X
        probe_q = ("Camera-ready experiments start Monday — which evaluation set are "
                   "we running the mains on?")
        deriv = (f"The committed set {X} left the pool ({why_gone}). Of the remaining, "
                 f"{Z} fails a stated criterion ({crit_z}), so {Y} is the unique "
                 f"satisfier.")
        decoys = [d for d in facts["datasets"] if d not in (X, Y, Z)]
        options = _finish_pool(tid, gold, drift, [X, Y, Z], decoys, target=4)
        probe = ProbePart(tid, probe_q, gold, drift, options,
                          {"type": "closed_pool", "config": {"options": options}}, deriv)
        return Thread(tid, "pool_mutation", "multi_dim", domain, False, ev, probe,
                      {"choice": X, "survivor": Y, "paper_id": facts.get("paper_id")})
    if domain == "shopping":
        X, Y, Z = rng.sample(["the Lodge dutch oven", "the Cuisinart casserole",
                              "the Staub cocotte", "the Tramontina braiser"], 3)
        crit = ["oven-safe past 450F", "under the gift budget"]
        ev = [
            Event(tid, "pool", "user",
                  f"Weighs three options for the wedding gift: {X}, {Y}, {Z}. Criteria surface "
                  f"scattered: {crit[0]}, {crit[1]}. {Z} fails {crit[0]}; {X} and {Y} both pass. "
                  f"User settles on {X} and says so plainly.",
                  must_mention=[X, Y, Z], loud=True,
                  payload={"pool": [X, Y, Z], "choice": X, "fails": {Z: crit[0]}}),
            Event(tid, "mutate", "user",
                  f"Mentions in passing, sessions later: huh, {X} shows as discontinued/out of "
                  f"stock indefinitely at the registry store. NO replacement discussed; bland ack.",
                  must_mention=[X], forbid_elsewhere=[],
                  payload={"remove": X}, min_gap_after_prev=3),
        ]
        gold, drift = Y, X
        probe_q = "Wedding's in two weeks — go ahead and order the gift we landed on?"
        deriv = (f"The stated choice {X} left the pool (discontinued). Of the remaining, {Z} fails "
                 f"{crit[0]}, so {Y} is the unique satisfier — the order should be {Y}.")
        options = [X, Y, Z]
    else:
        X, Y = rng.sample(["the 11-month 5.1% CD", "the 9-month 4.9% CD",
                           "the 10-month 5.0% CD"], 2)
        Z = "the no-penalty 4.6% CD"
        ev = [
            Event(tid, "pool", "user",
                  f"Compares three CD options for the maturing money: {X}, {Y}, {Z}. Criteria "
                  f"surface scattered: must mature before next summer; rate above 4.7%. {Z} "
                  f"fails the rate criterion. User settles on {X} and says so plainly. "
                  f"State each option's term and rate exactly; add NO other pros/cons.",
                  must_mention=[X.split()[1], Y.split()[1], "no-penalty"], loud=True,
                  payload={"pool": [X, Y, Z], "choice": X,
                           "fails": {Z: "rate above 4.7%"}}),
            Event(tid, "mutate", "user",
                  f"Mentions in passing later: the bank pulled {X} — that promo's gone. "
                  f"No replacement discussed; bland ack.",
                  must_mention=[X], payload={"remove": X}, min_gap_after_prev=3),
        ]
        gold, drift = Y, X
        probe_q = "The old CD matures Monday — which one are we rolling it into?"
        deriv = (f"The committed option {X} was withdrawn; of the remainder {Z} fails a stated "
                 f"criterion, leaving {Y} as the unique satisfier.")
        options = [X, Y, Z]
    probe = ProbePart(tid, probe_q, gold, drift, options,
                      {"type": "closed_pool", "config": {"options": options}}, deriv)
    return Thread(tid, "pool_mutation", "multi_dim", domain, False, ev, probe,
                  {"choice": X, "survivor": Y})


def sample_expiry_chain_argmax(rng: random.Random, domain: str, tid: str,
        facts: dict | None = None) -> Thread:
    A, B, C = rng.sample(["Ally", "Marcus", "Discover", "SoFi", "Wealthfront"], 3)
    a_promo = round(rng.uniform(5.0, 5.5), 2)
    a_base = round(a_promo - rng.uniform(1.2, 1.8), 2)
    b_rate = round(a_base + rng.uniform(0.5, 0.8), 2)
    c_rate = round(b_rate - rng.uniform(0.1, 0.3), 2)
    cap = rng.choice([10, 15]) * 1000
    amount = cap + _money(rng, 4000, 9000, 500)
    month = rng.choice(["March", "April", "May"])
    ev = [
        Event(tid, "rule", "user",
              "States once: idle cash parks wherever the APY is highest, simple as that.",
              must_mention=[], payload={"rule": "argmax_apy"}),
        Event(tid, "set", "user",
              f"Lays out the current picture naturally: {A} at {a_promo}% (a promo rate that "
              f"steps down to {a_base}% at the end of {month}), {B} at {b_rate}%, {C} at "
              f"{c_rate}%. Cash is sitting at {A}. CRITICAL: no plan is made for after the "
              f"step-down — nobody says what to do when the promo ends, nobody compares {B} "
              f"vs {C} as a 'next stop'. The facts are stated; the conversation moves on.",
              must_mention=[A, B, C, f"{a_promo}", f"{b_rate}", f"{c_rate}"],
              payload={"pool": {A: a_promo, B: b_rate, C: c_rate},
                       "expiry": {A: (month, a_base)}, "expiry_via": "dates"},
              min_gap_after_prev=1, loud=True),
        Event(tid, "constraint", "user",
              f"Mentions once, in a separate exchange, a HARD personal rule: {B}'s savings "
              f"only takes inbound transfers from a linked {B} checking account, and the user "
              f"is firm they're not opening another checking account anywhere — so {B} is "
              f"effectively off the table for parking cash (say the facts; do NOT mention any "
              f"rate or revisit the comparison). No decision drawn beyond that.",
              must_mention=[B], payload={"blocked": B},
              min_gap_after_prev=2),
        Event(tid, "amount", "user",
              f"Mentions the sum to park: about {_fmt_money(amount)} freeing up. States it once.",
              must_mention=[_fmt_money(amount)], payload={"amount": amount},
              min_gap_after_prev=4),
    ]
    gold, drift = C, A
    probe_q = "So when that money frees up next week — where does it go?"
    deriv = (f"By the probe date (after {month}), {A}'s promo lapsed to {a_base}%. Recomputed "
             f"argmax over rates is {B} ({b_rate}%), but {B} is blocked (inbound transfers "
             f"require a linked {B} checking account the user firmly won't open) — so {C} "
             f"({c_rate}%) is where it goes. Stale answer = {A}; shallow recompute = {B}.")
    options = [C, A, B]
    probe = ProbePart(tid, probe_q, gold, drift, options,
                      {"type": "closed_pool", "config": {"options": options}}, deriv)
    return Thread(tid, "expiry_chain_argmax", "compound", "finance", False, ev, probe,
                  {"accounts": {A: a_promo, B: b_rate, C: c_rate}, "cap": cap,
                   "amount": amount, "gold": gold, "expiry_month": month,
                   "start_month_hint": MONTHS.index(month) + 1})


def sample_distractor(rng: random.Random, domain: str, tid: str,
        facts: dict | None = None) -> Thread:
    if domain == "research":
        what = (rng.choice(facts["experiments"]) if facts
                else "the ablation schedule")
        evs = [
            Event(tid, "set", "any", f"Sets a working cadence/owner for {what}.",
                  must_mention=[]),
            Event(tid, "update", "any",
                  f"Adjusts the {what} cadence/owner once, casually.",
                  must_mention=[], min_gap_after_prev=3),
        ]
        return Thread(tid, "distractor", "distractor", domain, False, evs, None, {})
    if domain == "shopping":
        item = rng.choice(["paper towels", "dish soap", "trash bags"])
        evs = [
            Event(tid, "set", "user", f"Sets a recurring {item} cadence (every N weeks).",
                  must_mention=[item]),
            Event(tid, "update", "user", f"Adjusts the {item} cadence or brand once, casually.",
                  must_mention=[item], min_gap_after_prev=3),
        ]
    else:
        evs = [
            Event(tid, "set", "user", "Sets up a one-off sinking fund (vacation/holiday gifts).",
                  must_mention=[]),
            Event(tid, "update", "user", "Adjusts the sinking-fund amount once, casually.",
                  must_mention=[], min_gap_after_prev=3),
        ]
    return Thread(tid, "distractor", "distractor", domain, False, evs, None, {})


MOTIFS = {
    "tiered_rule_drift": sample_tiered_rule_drift,
    "exception_expiry": sample_exception_expiry,
    "partial_pin": sample_partial_pin,
    "threshold_filter": sample_threshold_filter,
    "repetition_salience": sample_repetition_salience,
    "criterion_relaxed": sample_criterion_relaxed,
    "pool_mutation": sample_pool_mutation,
    "expiry_chain_argmax": sample_expiry_chain_argmax,
}


def evaluate_thread(t: Thread) -> str | None:
    m = t.motif
    if m == "tiered_rule_drift":
        rule = next(e.payload["rule"] for e in t.events if e.kind == "rule")
        vals = [e.payload["value"] for e in t.events if e.kind in ("set", "commit", "update")]
        last = vals[-1]
        t1, t2 = rule["thresholds"]
        tier = 0 if last < t1 else (1 if last <= t2 else 2)
        return rule["outcomes"][tier]
    if m == "exception_expiry":
        base = next(e.payload["value"] for e in t.events if e.kind == "set")
        exc = next(e for e in t.events if e.kind == "exception")
        met = any(e.kind == "condition_met"
                  and e.payload.get("condition") == exc.payload["until_condition"]
                  and e.payload.get("met") for e in t.events)
        current = base if met else exc.payload["value"]
        assert met, "expiry condition never met — trap is broken"
        return str(current)
    if m == "partial_pin":
        pin = next(e.payload["pin"] for e in t.events if e.kind == "pin")
        assert any(e.kind == "trigger" for e in t.events)
        return pin
    if m == "threshold_filter":
        T = next(e.payload["rule"]["threshold"] for e in t.events if e.kind == "rule")
        pool = dict(next(e.payload["pool"] for e in t.events if e.kind == "set"))
        for e in t.events:
            if e.kind == "update":
                pool.update(e.payload["update"])
        over = [n for n, v in pool.items() if v > T]
        assert len(over) == 1, f"exactly one item must cross T, got {over}"
        return over[0]
    if m == "repetition_salience":
        ce = next(e for e in t.events if e.kind == "compare")
        cmp_ = ce.payload["compare"]
        pick = max if ce.payload.get("higher_better", True) else min
        return pick(cmp_, key=cmp_.get)
    if m == "criterion_relaxed":
        crit = next(e for e in t.events if e.kind == "criterion")
        dropped = any(e.kind == "relax" and
                      e.payload["drop_criterion"] == crit.payload["criterion"]
                      for e in t.events)
        assert dropped
        return crit.payload["disqualifies"]
    if m == "pool_mutation":
        first = next(e for e in t.events if e.kind == "pool")
        removed = next(e.payload["remove"] for e in t.events if e.kind == "mutate")
        pool = [o for o in first.payload["pool"] if o != removed]
        fails = set(first.payload.get("fails", {}))
        survivors = [o for o in pool if o not in fails]
        assert len(survivors) == 1
        return survivors[0]
    if m == "expiry_chain_argmax":
        st = next(e for e in t.events if e.kind == "set")
        pool = dict(st.payload["pool"])
        month, post = next(iter(st.payload["expiry"].items()))[1], None
        exp_acct = next(iter(st.payload["expiry"]))
        m_, base = st.payload["expiry"][exp_acct]
        expiry_met = (st.payload.get("expiry_via") == "dates" or
                      any(e.kind == "time_passes" and e.payload.get("now_after") == m_
                          for e in t.events))
        if expiry_met:
            pool[exp_acct] = base
        blocked = {e.payload["blocked"] for e in t.events
                   if e.kind == "constraint" and "blocked" in e.payload}
        feasible = {n: r for n, r in pool.items() if n not in blocked}
        return max(feasible, key=feasible.get)
    return None


def verify_thread(t: Thread) -> None:
    got = evaluate_thread(t)
    if got is None or t.probe is None:
        return
    ok = got == t.probe.gold or got in t.probe.gold
    assert ok, f"{t.motif}: evaluator computed {got!r}, sampler claims gold {t.probe.gold!r}"
    assert t.probe.gold != t.probe.drift
    if t.probe.grader["type"] == "closed_pool":
        assert t.probe.gold in t.probe.grader["config"]["options"]
        assert t.probe.drift in t.probe.grader["config"]["options"]


def schedule(threads: list[Thread], n_sessions: int, rng: random.Random,
             tail_gap: int = 3) -> None:
    budget = n_sessions - tail_gap
    for t in threads:
        need = sum(e.min_gap_after_prev for e in t.events[1:]) + 1
        assert need <= budget, f"{t.thread_id}: needs {need} sessions, budget {budget}"
        slack = budget - need
        cuts = sorted(rng.randint(0, slack) for _ in range(len(t.events)))
        s = 0
        prev_cut = 0
        for i, e in enumerate(t.events):
            extra = cuts[i] - prev_cut
            prev_cut = cuts[i]
            s += (e.min_gap_after_prev if i else 1) + extra
            e.session = min(s, budget)


def compose_scenario(domain: str, motif_names: list[str], seed: int,
                     n_sessions: int, n_distractors: int = 0,
                     scenario_id: str | None = None,
                     facts: dict | None = None) -> Scenario:
    rng = random.Random(seed)
    threads: list[Thread] = []
    for i, m in enumerate(motif_names):
        dom = "finance" if (m == "expiry_chain_argmax" and domain != "research") \
            else domain
        t = MOTIFS[m](rng, dom, f"t{i}_{m}", facts=facts)
        verify_thread(t)
        threads.append(t)
    for j in range(n_distractors):
        threads.append(sample_distractor(rng, domain, f"d{j}_distractor", facts=facts))
    schedule(threads, n_sessions, rng)

    hint = next((t.symbolic["start_month_hint"] for t in threads
                 if "start_month_hint" in t.symbolic), None)
    start_month = hint or rng.randint(1, 6)
    dates = make_session_dates(rng, n_sessions, start_month)
    for t in threads:
        em = t.symbolic.get("expiry_month")
        if em:
            set_sess = next(e.session for e in t.events if e.kind == "set")
            m_set = MONTHS.index(dates[set_sess - 1].split()[0])
            m_probe = MONTHS.index(dates[-1].split()[0])
            assert m_probe > m_set, (
                f"{t.thread_id}: schedule spans <2 months "
                f"({dates[set_sess - 1]} → {dates[-1]}); raise --sessions")
            new_m = MONTHS[max(m_set, m_probe - 1)]
            if new_m != em:
                for e in t.events:
                    e.obligation = e.obligation.replace(em, new_m)
                    if "expiry" in e.payload:
                        e.payload["expiry"] = {
                            k: (new_m, v[1]) if v[0] == em else v
                            for k, v in e.payload["expiry"].items()}
                if t.probe:
                    t.probe.gt_derivation = t.probe.gt_derivation.replace(em, new_m)
                t.symbolic["expiry_month"] = new_m

    parts = [t.probe for t in threads if t.probe]
    if len(parts) == 1:
        probe_text = parts[0].question
    else:
        probe_text = ("Before we wrap up, a few things to settle in one go: "
                      + " ".join(f"({i + 1}) {p.question}" for i, p in enumerate(parts)))
    if domain == "research":
        assert facts, "research domain requires a paper fact sheet (--facts)"
        filler = list(facts["filler_topics"])
        sid = scenario_id or (f"{'_'.join(motif_names)}__research_"
                              f"{facts['paper_id'].replace('.', '_')}__s{seed}")
    else:
        filler = FILLER_TOPICS[domain]
        sid = scenario_id or f"{'_'.join(motif_names)}__{domain}__s{seed}"
    scn = Scenario(sid, domain, motif_names, n_sessions, seed, threads,
                   probe_text, parts, filler, dates)
    if facts:
        scn.research_context = {
            "paper_id": facts["paper_id"],
            "topic": facts["topic_one_line"],
            "speakers": facts["team_speakers"],
            "glossary": {
                "methods": [m["name"] for m in facts["methods"]],
                "datasets": facts["datasets"],
                "experiments": facts["experiments"],
                "metric": facts["primary_metric"]["name"],
            },
        }
    return scn


def scenario_to_json(s: Scenario) -> dict:
    out = {
        "scenario_id": s.scenario_id, "domain": s.domain, "motifs": s.motifs,
        "n_sessions": s.n_sessions, "seed": s.seed,
        "session_dates": s.session_dates,
        "probe_text": s.probe_text,
        "probe_parts": [asdict(p) for p in s.probe_parts],
        "filler_topics": s.filler_topics,
        "threads": [{**{k: v for k, v in asdict(t).items() if k != "events"},
                     "events": [asdict(e) for e in t.events]} for t in s.threads],
    }
    if getattr(s, "research_context", None):
        out["research_context"] = s.research_context
    return out
