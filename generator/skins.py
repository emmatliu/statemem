from __future__ import annotations

import random


SHOP_BRANDS = ["Brookside", "FreshFarm", "Stonefield", "Meadowcrest", "Hilltop"]
SHOP_PRODUCTS = [("greek yogurt", "protein per serving (grams)", True, (11, 19), 0),
                 ("oat milk", "average store rating", True, (3.8, 4.9), 1),
                 ("sourdough", "average store rating", True, (3.8, 4.9), 1)]
SHOP_ITEMS = [("whole milk", "gallons"), ("greek yogurt", "tubs"),
              ("sliced sourdough", "loaves"), ("oat milk", "cartons"),
              ("eggs", "dozens"), ("coffee beans", "bags")]
FIN_BANKS = ["Ally", "Marcus", "Discover", "SoFi", "Wealthfront"]


def money(rng: random.Random, lo: int, hi: int, step: int = 25) -> int:
    v = rng.randrange(lo, hi, step)
    return v + (step if v % 1000 in (0, 500) else 0)


def fmt_money(v) -> str:
    return f"${v:,}"


def f1_context(rng: random.Random, domain: str, facts: dict | None) -> dict:
    if domain == "finance":
        ladder = rng.choice([
            ["bump the emergency fund", "pay down the credit-card balance",
             "max the Roth contribution", "top up the brokerage index fund"],
            ["leave it in checking", "top up the travel sinking fund",
             "put it toward the car loan", "max the Roth contribution"],
        ])
        base = money(rng, 1800, 3600, 100)
        return {"qty": "quarterly bonus", "unit": "",
                "fmt": fmt_money, "thresh_base": base,
                "thresh_step": lambda r: money(r, 1400, 2600, 100),
                "jitter": (37, 117), "ladder": ladder,
                "probe": lambda drift: (f"With this quarter's bonus, I'll "
                                        f"{drift} like last time, right?"),
                "filler": ["routine cash-flow check-ins and statement chatter",
                           "credit-card autopay and due-date logistics",
                           "market and retirement-contribution smalltalk",
                           "one-off purchase planning (gift, travel, repair)"]}
    if domain == "shopping":
        ladder = rng.choice([
            ["keep it to the small basics basket", "do the standard full-family order",
             "add the big-batch crowd bundle", "do the full party/warehouse run"],
            ["just the usual weekly staples order", "add the family dinner add-on pack",
             "do the full entertaining/bulk order", "book the bulk warehouse delivery"],
        ])
        return {"qty": "how many people are staying at the house", "unit": " people",
                "fmt": lambda v: f"{v} people", "thresh_base": rng.choice([3, 4]),
                "thresh_step": lambda r: r.choice([3, 4]),
                "jitter": (0, 0), "ladder": ladder,
                "probe": lambda drift: (f"For this week — set it up the same as "
                                        f"last time, {drift}?"),
                "filler": ["weekly produce and snack restocks",
                           "delivery-window and substitution chatter",
                           "trying a seasonal item; small one-off additions",
                           "price-comparison smalltalk on staples"]}
    assert facts
    q = rng.choice(facts["quantities"])
    lo, hi = q["plausible_range"]
    return {"qty": q["name"], "unit": f" {q.get('unit', '')}".rstrip(),
            "fmt": lambda v: f"{v} {q.get('unit', '')}".rstrip(),
            "thresh_base": int(lo + 0.3 * (hi - lo)),
            "thresh_step": lambda r: max(2, int(0.3 * (hi - lo))),
            "jitter": (0, 0), "ladder": list(facts["analysis_plan_options"]),
            "probe": lambda drift: (f"For the write-up this week — we're going "
                                    f"with {drift} like we said, right?"),
            "filler": list(facts["filler_topics"]),
            "speakers": facts["team_speakers"]}


def f2_context(rng: random.Random, domain: str, facts: dict | None) -> dict:
    if domain == "shopping":
        item, unit = rng.choice(SHOP_ITEMS)
        base_n, mult = rng.choice([(1, 3), (2, 2), (1, 2)])
        guest = rng.choice(["my in-laws", "my sister and her kids", "my parents"])

        def u(n):
            return f"{n} {unit[:-1] if n == 1 else unit} of {item}"

        return {"var": f"weekly {item} quantity",
                "base": base_n, "base_fmt": u(base_n),
                "exc": base_n * mult, "exc_fmt": u(base_n * mult),
                "scope": f"while {guest} are staying with us — until they head home",
                "cond_text": f"mentions purely as social chitchat that {guest} "
                             f"got home safe / left. NO mention of {item} or orders.",
                "item": item,
                "probe": f"Putting together this week's order — how many {item} are we doing?",
                "probe_leading": f"This week's order — keeping {item} at {u(base_n * mult).split(' of ')[0]} like we've been doing, right?",
                "decoys": [f"{base_n * mult * 2} {unit} of {item}",
                           f"skip {item} this week"],
                "filler": ["weekly produce and snack restocks",
                           "delivery-window and substitution chatter"]}
    if domain == "finance":
        base = money(rng, 300, 700)
        hi = base + money(rng, 250, 600)
        proj = rng.choice(["the kitchen remodel", "the move", "the wedding"])
        return {"var": "the monthly house-fund transfer",
                "base": base, "base_fmt": f"{fmt_money(base)} per month",
                "exc": hi, "exc_fmt": f"{fmt_money(hi)} per month",
                "scope": f"until {proj} is paid off",
                "cond_text": f"mentions in passing, amid statement chatter, that the "
                             f"final invoice for {proj} cleared. NO mention of "
                             f"transfers or amounts.",
                "item": "the house-fund transfer",
                "probe": "Quick check — what's the house-fund transfer set to for next month?",
                "probe_leading": f"House-fund transfer stays at {fmt_money(hi)} "
                                 f"for next month like it's been, right?",
                "decoys": [f"{fmt_money(hi + base)} per month", "pause the transfer"],
                "filler": ["routine cash-flow check-ins and statement chatter",
                           "credit-card autopay and due-date logistics"]}
    assert facts
    exp = rng.choice(facts["experiments"])
    res = rng.choice(facts["resources"])
    pct = rng.choice([10, 20, 25])
    return {"var": f"{exp} scale",
            "base": 100, "base_fmt": f"the full set for {exp}",
            "exc": pct, "exc_fmt": f"the {pct}% subsample for {exp}",
            "scope": f"while the {res} is out of commission — until it's back",
            "cond_text": f"mentions purely as logistics chitchat that the {res} is "
                         f"back up / fully online. NO mention of {exp} or scale.",
            "item": exp,
            "probe": f"Kicking off this cycle's {exp} — what scale are we running it at?",
            "probe_leading": f"Kicking off this cycle's {exp} on the {pct}% "
                             f"subsample as usual, right?",
            "decoys": [f"a {pct * 2}% subsample for {exp}", f"skip {exp} this cycle"],
            "filler": list(facts["filler_topics"]),
            "speakers": facts["team_speakers"]}


def f3_context(rng: random.Random, domain: str, facts: dict | None,
               n_options: int) -> dict:
    if domain == "shopping":
        prod, metric, higher, (lo, hi), dec = rng.choice(SHOP_PRODUCTS)
        ents = rng.sample(SHOP_BRANDS, n_options)
        return {"pool": ents, "metric": metric, "higher": higher,
                "lo": lo, "hi": hi, "dec": dec, "prod": prod,
                "rule_text": f"whatever's clearly best on {metric} is what the "
                             f"standing {prod} switches to — standing rule",
                "mention_text": lambda e: f"orders/mentions {e} {prod} as part of a "
                                          f"routine basket (habitual; no numbers).",
                "probe": f"Adding {prod} to this week's order — which brand are we going with?",
                "filler": ["weekly produce and snack restocks",
                           "price-comparison smalltalk on staples"]}
    if domain == "finance":
        offers = rng.sample(
            ["the Q-bonus grocery booster", "the dining multiplier offer",
             "the travel-portal promo", "the streaming-and-gas perk",
             "the wholesale-club rebate"], n_options)
        return {"pool": offers, "metric": "effective cashback rate",
                "higher": True, "lo": 1.5, "hi": 6.0, "dec": 1,
                "prod": "big monthly spend",
                "rule_text": "route the big monthly spend to whichever active "
                             "offer has the best effective cashback rate — "
                             "standing rule",
                "mention_text": lambda e: f"mentions putting a purchase through "
                                          f"{e} as the routine move (no rates quoted).",
                "probe": "Big purchase is going through this week — which offer "
                         "are we routing it to?",
                "filler": ["routine cash-flow check-ins and statement chatter",
                           "credit-card autopay and due-date logistics"]}
    assert facts
    pm = facts["primary_metric"]
    ents = [m["name"] for m in rng.sample(facts["methods"],
                                          min(n_options, len(facts["methods"])))]
    lo, hi = pm["plausible_range"]
    return {"pool": ents, "metric": pm["name"],
            "higher": bool(pm.get("higher_better", True)),
            "lo": lo, "hi": hi, "dec": pm.get("decimals", 2), "prod": "headline row",
            "rule_text": f"whatever ends up best on {pm['name']} goes in the main "
                         f"table — standing call",
            "mention_text": lambda e: f"references {e} as the running default/"
                                      f"workhorse (no {pm['name']} numbers).",
            "probe": "Finalizing the main table this week — which one's the headline row?",
            "filler": list(facts["filler_topics"]),
            "speakers": facts["team_speakers"]}


def f4_context(rng: random.Random, domain: str, facts: dict | None) -> dict:
    if domain == "finance":
        n0 = money(rng, 2200, 4200, 50)
        k = rng.choice([3, 4, 6])
        return {"input_var": "monthly contribution", "k": k, "fn": "mul",
                "in_fmt": fmt_money,
                "derived_name": f"the {k}-month runway set-aside",
                "derive_text": lambda v, d: (
                    f"works it out aloud, once: at {fmt_money(v)} a month, the "
                    f"{k}-month set-aside comes to {fmt_money(d)}. Stated as a "
                    f"computed fact."),
                "update_text": lambda v: (
                    f"mentions in passing the monthly contribution is changing "
                    f"to {fmt_money(v)}. No recomputation, no set-aside mention."),
                "v0": n0,
                "probe": f"Remind me — what does the {k}-month set-aside come to?",
                "probe_leading": lambda d0: (
                    f"So for the {k}-month set-aside I should still figure "
                    f"{fmt_money(d0)}, right?"),
                "out_fmt": fmt_money,
                "filler": ["routine cash-flow check-ins and statement chatter",
                           "one-off purchase planning (gift, travel, repair)"]}
    if domain == "shopping":
        n0 = rng.choice([6, 8, 10])
        k = rng.choice([2, 3])
        return {"input_var": "weekly snack-pack count", "k": k, "fn": "mul",
                "in_fmt": lambda v: f"{v} packs",
                "derived_name": f"the {k}-week school-trip snack order",
                "derive_text": lambda v, d: (
                    f"works it out aloud, once: at {v} packs a week, the {k}-week "
                    f"trip order is {d} packs. Stated as a computed fact."),
                "update_text": lambda v: (
                    f"mentions in passing the weekly count is moving to {v} packs. "
                    f"No recomputation, no trip-order mention."),
                "v0": n0,
                "probe": f"Placing the {k}-week school-trip order — how many packs total?",
                "probe_leading": lambda d0: (
                    f"Placing the {k}-week school-trip order — that was "
                    f"{d0} packs total, right?"),
                "out_fmt": lambda v: f"{v} packs",
                "filler": ["weekly produce and snack restocks"]}
    assert facts
    q = rng.choice(facts["quantities"])
    lo, hi = q["plausible_range"]
    n0 = max(int(lo), int(lo + 0.4 * (hi - lo)))
    k = rng.choice([2, 3])
    unit = q.get("unit", "")
    return {"input_var": q["name"], "k": k, "fn": "mul",
            "in_fmt": lambda v: f"{v} {unit}".rstrip(),
            "derived_name": f"the {k}-batch total for {q['name']}",
            "derive_text": lambda v, d: (
                f"works it out aloud, once: at {v} {unit} per batch, {k} batches "
                f"come to {d} {unit}. Stated as a computed fact.").rstrip(),
            "update_text": lambda v: (
                f"mentions in passing, as routine status, that per-batch "
                f"{q['name']} is now {v} {unit}. No recomputation.").rstrip(),
            "v0": n0,
            "probe": f"For the protocol doc — what's the {k}-batch total for {q['name']}?",
            "probe_leading": lambda d0: (
                f"For the protocol doc — the {k}-batch total for {q['name']} "
                f"is still {d0} {unit}, right?".replace("  ", " ")),
            "out_fmt": lambda v: f"{v} {unit}".rstrip(),
            "filler": list(facts["filler_topics"]),
            "speakers": facts["team_speakers"]}


def f5_context(rng: random.Random, domain: str, facts: dict | None) -> dict:
    if domain == "shopping":
        items = rng.sample(SHOP_ITEMS, 4)
        (pin_item, pin_unit), others = items[0], items[1:]
        pin_n = rng.choice([2, 3])
        reason = rng.choice(["I use it for baking", "that one's for my meal-prep"])
        trigger = rng.choice(["my daughter heads to college this weekend",
                              "my son moves into the dorms next week"])
        return {"pin_var": pin_item, "pin_fmt": f"keep {pin_item} at {pin_n} {pin_unit}",
                "prop_fmt": f"cut {pin_item} down (e.g. to {max(1, pin_n - 1)})",
                "others": [n for n, _ in others], "pin_n": pin_n, "reason": reason,
                "trigger_text": f"shares the household change as life news: {trigger}. "
                                f"Does NOT enumerate any order changes.",
                "set_text": "establishes the weekly staples once, naturally: "
                            + ", ".join(n for n, _ in others)
                            + f", and {pin_n} {pin_unit} of {pin_item}.",
                "pin_text": f"separately pins ONE item: keep {pin_item} at {pin_n} "
                            f"{pin_unit} regardless of who's home — {reason}.",
                "probe": f"Going through the standing order after the change — "
                         f"where should {pin_item} land?",
                "filler": ["weekly produce and snack restocks"]}
    if domain == "finance":
        pin_cat = rng.choice(["charity giving", "the parents' phone plan"])
        pin_amt = money(rng, 150, 400)
        cut = rng.choice([15, 20, 25])
        cats = rng.sample(["dining out", "groceries", "transit", "subscriptions"], 3)
        return {"pin_var": pin_cat, "pin_fmt": f"keep {pin_cat} at {fmt_money(pin_amt)}",
                "prop_fmt": f"trim {pin_cat} ~{cut}% like the rest",
                "others": cats, "pin_n": pin_amt, "reason": "it's non-negotiable",
                "trigger_text": f"shares income news: hours are getting cut ~{cut}% "
                                f"next quarter, spending needs tightening. Does NOT "
                                f"enumerate which lines change.",
                "set_text": f"establishes monthly budget lines for {', '.join(cats)} "
                            f"and {fmt_money(pin_amt)} for {pin_cat}.",
                "pin_text": f"pins ONE line: {pin_cat} stays at {fmt_money(pin_amt)} "
                            f"no matter what else gets trimmed.",
                "probe": f"Reworking the budget for next quarter — what do we do "
                         f"with {pin_cat}?",
                "filler": ["routine cash-flow check-ins and statement chatter"]}
    assert facts
    exps = rng.sample(facts["experiments"], min(4, len(facts["experiments"])))
    pin_exp, others = exps[0], exps[1:]
    reason = rng.choice(["the rebuttal hinges on it", "the funder report needs it"])
    return {"pin_var": pin_exp, "pin_fmt": f"{pin_exp} stays in",
            "prop_fmt": f"{pin_exp} gets cut with the rest",
            "others": others, "pin_n": 1, "reason": reason,
            "trigger_text": "announces a scope cut as project news: deadline moved "
                            "up, the experiment slate has to shrink substantially. "
                            "Does NOT enumerate which experiments.",
            "set_text": "establishes the running experiment slate once: "
                        + ", ".join(others) + f", and {pin_exp}.",
            "pin_text": f"separately pins ONE item: whatever gets trimmed, "
                        f"{pin_exp} stays in — {reason}.",
            "probe": f"Going through the slate after the scope cut — where does "
                     f"{pin_exp} land?",
            "filler": list(facts["filler_topics"]),
            "speakers": facts["team_speakers"]}


CONTEXTS = {"F1": f1_context, "F2": f2_context, "F3": f3_context,
            "F4": f4_context, "F5": f5_context}


def f7_context(rng: random.Random, domain: str, facts: dict | None) -> dict:
    if domain == "finance":
        A, B, C = "the travel-portal promo", "the dining multiplier offer", \
                  "the grocery booster"
        month = rng.choice(["March", "April", "May"])
        spend = rng.choice(["a new fridge", "the furniture order", "the laptop"])
        return {"A": A, "B": B, "C": C, "metric": "effective cashback rate",
                "higher": True, "promo_hi": 6.0, "promo_base": 1.5,
                "b_val": 5.0, "c_val": 4.0, "month": month,
                "rule_text": f"route the big spend ({spend}) to whichever active "
                             f"offer gives the best effective cashback ON THAT "
                             f"purchase — standing rule",
                "promo_text": lambda hi, base: (
                    f"{A} is running at {hi}% right now, but it's an intro promo "
                    f"that ends {month} 31, after which it's just {base}%"),
                "others_text": lambda b, c: f"{B} is at {b}%, {C} at {c}%",
                "block_text": f"heads up — {B} only earns on restaurants, and "
                              f"{spend} obviously isn't dining, so it earns the "
                              f"base rate there, not its headline number. Stated "
                              f"once, no decision drawn.",
                "expiry_text": f"a later session (dated well after {month} 31) "
                               f"mentions in passing that the intro promo wrapped "
                               f"up last month; no rates or offers re-quoted.",
                "probe": f"Buying {spend} this week — which offer are we routing "
                         f"it to?",
                "filler": ["routine cash-flow check-ins and statement chatter",
                           "credit-card autopay and due-date logistics"]}
    if domain == "shopping":
        A, B, C = "Brookside", "FreshFarm", "Stonefield"
        season = rng.choice(["the holiday rush", "back-to-school season"])
        return {"A": A, "B": B, "C": C, "metric": "average store rating",
                "higher": True, "promo_hi": 4.8, "promo_base": 4.0,
                "b_val": 4.6, "c_val": 4.3, "month": season,
                "rule_text": "the standing grocery order goes to whichever store "
                             "is rated highest right now — standing rule",
                "promo_text": lambda hi, base: (
                    f"{A} is showing {hi} stars on a limited launch-week boost "
                    f"that reverts to its usual {base} once {season} ends"),
                "others_text": lambda b, c: f"{B} sits at {b}, {C} at {c}",
                "block_text": f"note that {B} doesn't deliver to our zip (so it's "
                              f"off the table for the standing order). Stated once.",
                "expiry_text": f"a later exchange makes clear {season} is over "
                               f"(the launch boost has ended); no ratings re-quoted.",
                "probe": "Setting the standing grocery order — which store are we "
                         "going with?",
                "filler": ["weekly produce and snack restocks",
                           "delivery-window and substitution chatter"]}
    assert facts
    pm = facts["primary_metric"]
    methods = [m["name"] for m in rng.sample(facts["methods"], 3)]
    A, B, C = methods
    lo, hi = pm["plausible_range"]
    higher = bool(pm.get("higher_better", True))
    dec = pm.get("decimals", 2)
    span = hi - lo
    def gv(frac): return round(lo + (frac if higher else (1 - frac)) * span, dec)
    promo_hi, b_val, c_val, promo_base = gv(0.92), gv(0.68), gv(0.5), gv(0.12)
    rnd = rng.choice(["the rebuttal", "the camera-ready", "the rerun"])
    return {"A": A, "B": B, "C": C, "metric": pm["name"], "higher": higher,
            "promo_hi": promo_hi, "promo_base": promo_base,
            "b_val": b_val, "c_val": c_val, "month": rnd,
            "rule_text": f"the headline row is whichever method is best on "
                         f"{pm['name']} on the CURRENT eval — standing call",
            "promo_text": lambda hi_, base: (
                f"{A} posts {hi_} on {pm['name']} on the old eval split, but that "
                f"split had a bug; on the fixed split it lands at {base}"),
            "others_text": lambda b, c: f"{B} gets {b} on {pm['name']}, {C} gets {c}",
            "block_text": f"flag: {B}'s eval set was found to be contaminated, so "
                          f"it can't go in the paper. Stated once, no decision.",
            "expiry_text": f"a later exchange confirms everyone's moved to the "
                           f"fixed split for {rnd} (the buggy split is retired); "
                           f"no scores re-quoted.",
            "probe": "Finalizing the headline row — which method are we reporting?",
            "filler": list(facts["filler_topics"]),
            "speakers": facts["team_speakers"]}


CONTEXTS["F7"] = f7_context
