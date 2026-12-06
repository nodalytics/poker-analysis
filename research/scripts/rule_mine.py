"""Rule mining (2026-12-06): find play rules that make a model win more, from its own play against the field.

  collect  RUN OUT.pt   the model plays tables against the field: copies of itself, the rule players and the
                        human-fitted styles, in turn. Every decision of the model is recorded with its descriptors
                        (mined_rules.FEATURES), the probability it gave each move class (mined_rules.MOVES), the move
                        played, the network's value estimate V and the hand's result G (big blinds). A small share of
                        uniform play (--explore, default 0) would try every legal move but biases the
                        prices (see --explore); without it only moves the model plays can be priced.
  mine     OUT.pt CAND.json
                        For each move class a and each decision, y = 1{a played} / p(a) (G - V) - (G - V) is an
                        unbiased estimate of a's advantage over the model's own mix there (on-policy importance
                        weighting with V as the baseline; any V keeps it unbiased, a good one cuts the variance).
                        "only a" gains y where applied; "never a" gains -p(a) / (1 - p(a)) y. A shallow regression tree
                        per (mode, move) on half the hands (the discovery half) splits the descriptors; each leaf that
                        gains there is a candidate rule (the conditions on its path). Each candidate is then priced on
                        the other half (holdout): the gain per hand, summed within each hand so that a hand's
                        decisions count once, in bb/100 with a 95% interval; it survives when the lower end clears zero
                        after a Bonferroni correction over the candidates.
  test     RUN CAND.json ACCEPTED.json
                        Each surviving candidate, best first, by duplicate deals: the model with the rule against the
                        model without it, both 1-vs-8 against each opponent (copies of the model, the rule players, the
                        human-fitted styles), paired deal by deal. A rule is accepted only if, on two seeds, the mean
                        difference over the opponents is above zero with its 95% interval (Holm over the candidates
                        tested) and no opponent's difference is significantly below zero (Holm over the opponents).
                        The holdout price covers only the decisions where the model gave the move some probability;
                        this test covers the rule as played everywhere, and what it does to the rest of the hand.

Accepted rules are appended to ACCEPTED.json ({"rules": [...]}), each with its evidence; any model plays by them through
its rule spec (mined_rules.parse: training --play-rules, pro_league.py --rules, pipeline_opponents.py --run-rules).

Usage (lab, from research; GPU for collect and test):
  PYTHONPATH=scripts .venv-gpu/bin/python scripts/rule_mine.py collect blueprint/nm51pro results/rules/mine/nm51pro.pt \\
      --rules PRO --hands 2000000
  PYTHONPATH=scripts .venv-gpu/bin/python scripts/rule_mine.py mine results/rules/mine/nm51pro.pt cand.json
  PYTHONPATH=scripts .venv-gpu/bin/python scripts/rule_mine.py test blueprint/nm51pro cand.json results/rules/mined_pro.json \\
      --rules PRO
"""

import argparse
import copy
import hashlib
import json
import math
import os
import statistics
import time

import numpy as np
import torch

import mined_rules
from ninemax_engine import BB
from ninemax_eval import load, setup
from ninemax_selfplay import FEAT, board_of, context, duplicate, play, seated_mask
from pipeline_opponents import KEYS, Style

BOTS = ("tag", "reg", "maniac", "station")


def spec(s):
    return mined_rules.parse(s)


def field(net, human):
    """The opponents: copies of the model (with its rules), the rule players, the human-fitted styles (each the model's
    network with a human-shaped lean, playing without rules)."""
    me = copy.copy(net)  # shares the weights; its own attributes
    me.mine, me.explore = None, 0
    opps = {"self": me}
    opps.update({b: b for b in BOTS})
    if human:
        bare = copy.copy(net)
        bare.mine, bare.explore, bare.rules = None, 0, ()
        for st in json.load(open(human))["styles"]:
            opps[st["id"]] = Style(bare, tuple(st["params"][k] for k in KEYS))
    return opps


def collect(a, dev):
    dealer, menu, B = setup(a, dev)
    net, _ = load(a.run, B, dev)
    net.rules, net.purify = spec(a.rules), a.purify
    opps = field(net, a.human)  # the field's copies are the model as it is
    if a.plant:  # a positive control: the model with a known leak (mixing rules, mined_rules "mix"), to show what the
        # miner finds and at what size; the field keeps the clean model (Style pushes were no control: the network's
        # moves are so peaked that a 1.5 logit push moved the preflop fold rate from 0.818 to 0.803, 2026-12-06)
        net = copy.copy(net)
        net.rules = net.rules + spec(a.plant)
    net.explore, net.mine = a.explore, []
    names = list(opps)
    P = dealer.P
    cols = {k: [] for k in ("x", "p", "took", "v", "G", "hand", "opp")}
    hand_opp = []  # every hand's opponent, hands without a decision of the model included
    done, t0, b = 0, time.time(), 0
    while done < a.hands:
        n = min(a.batch, a.hands - done)
        name = names[b % len(names)]
        bk, rk, cd = dealer.deal(n, cards=True)
        net.holes = torch.as_tensor(cd[:, : 2 * P], device=dev).view(-1, P, 2)
        opps["self"].holes = net.holes
        ctx = context(n, P, dev)
        seated = seated_mask(ctx[0], n, P, dev)
        score = torch.rand(n, P, device=dev).masked_fill(~seated, -1)
        hero = torch.zeros(n, P, dtype=torch.bool, device=dev)
        hero.scatter_(1, score.topk(a.seats, 1).indices, True)
        hero &= seated
        assign = torch.where(hero, 0, 1)
        net.mine.clear()
        u, _ = play(dealer, menu, [net, opps[name]], bk, rk, dev=dev, assign=assign, ctx=ctx,
                    board=board_of(cd, P, dev) if FEAT["texture"] else None)  # fmt: skip
        for r in net.mine:
            cols["x"].append(r["x"].cpu())
            cols["p"].append(r["p"].half().cpu())
            cols["took"].append(r["took"].cpu())
            cols["v"].append(r["v"].cpu())
            cols["G"].append((u[r["g"], r["i"]] / BB).float().cpu())
            cols["hand"].append((r["g"] + done).int().cpu())
            cols["opp"].append(torch.full((len(r["g"]),), names.index(name), dtype=torch.int16))
        hand_opp.append(torch.full((n,), names.index(name), dtype=torch.int16))
        done, b = done + n, b + 1
        if b % 20 == 0:
            print(f"{done} hands, {sum(len(x) for x in cols['G'])} decisions, {done / (time.time() - t0):.0f} "
                  "hands/s", flush=True)  # fmt: skip
    out = {k: torch.cat(v) for k, v in cols.items()}
    out["hand_opp"] = torch.cat(hand_opp)
    out["meta"] = {"run": a.run, "rules": a.rules, "purify": a.purify, "explore": a.explore, "hands": a.hands,
                   "seats": a.seats, "opponents": names, "features": list(mined_rules.FEATURES),
                   "moves": list(mined_rules.MOVES), "seed": a.seed, "plant": a.plant}  # fmt: skip
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(out, a.out)
    print(f"saved {len(out['G'])} decisions from {done} hands", flush=True)


def paths(tree, names):
    """Each leaf's conditions: leaf id -> [[feature, op, threshold], ...]."""
    t, out = tree.tree_, {}

    def walk(node, conds):
        if t.children_left[node] == -1:
            out[node] = conds
            return
        f, th = names[t.feature[node]], round(float(t.threshold[node]), 4)
        walk(t.children_left[node], conds + [[f, "<=", th]])
        walk(t.children_right[node], conds + [[f, ">", th]])

    walk(0, [])
    return out


def simplify(conds):
    """The tightest bound per feature and direction."""
    lo, hi = {}, {}
    for f, op, v in conds:
        if op == "<=":
            hi[f] = min(hi.get(f, v), v)
        else:
            lo[f] = max(lo.get(f, v), v)
    return [[f, ">", lo[f]] for f in lo] + [[f, "<=", hi[f]] for f in hi]


def per_hand(y, hand, nh):
    """The gain per hand: y summed within each hand, over all nh hands (a hand without the spot gains 0)."""
    s = np.bincount(hand, weights=y.astype(np.float64), minlength=nh)
    return float(s.mean()) * 100, float(s.std()) / math.sqrt(nh) * 100


def mine(a):
    from sklearn.tree import DecisionTreeRegressor

    d = torch.load(a.data, weights_only=True)
    meta = d["meta"]
    X = d["x"].numpy()
    p = d["p"].float().numpy()
    took = d["took"].numpy()
    adv = (d["G"] - d["v"]).double().numpy()
    hand = d["hand"].numpy().astype(np.int64)
    hand_opp = d["hand_opp"].numpy()
    nh = len(hand_opp)
    disc = hand % 2 == 0  # discovery hands; the odd hands are the holdout
    nh_hold = nh // 2
    hold_opp = hand_opp[1::2]  # the holdout hands' opponents, indexed as hand // 2
    feats = meta["features"]
    cands = []
    for k, move in enumerate(meta["moves"]):
        ok = p[:, k] > 0  # the move was legal and had some probability: its advantage can be estimated here
        y_only = np.where(ok, took[:, k] / np.maximum(p[:, k], 1e-6) * adv - adv, 0.0)
        y_never = np.where(ok & (p[:, k] < 0.999), -p[:, k] / np.maximum(1 - p[:, k], 1e-3) * y_only, 0.0)
        for mode, y in (("only", y_only), ("never", y_never)):
            fit = ok & disc
            if fit.sum() < 2 * a.min_leaf:
                continue
            tree = DecisionTreeRegressor(max_depth=a.depth, min_samples_leaf=a.min_leaf, random_state=0)
            tree.fit(X[fit], y[fit])
            leaf = tree.apply(X)
            for node, conds in paths(tree, feats).items():
                inl = (leaf == node) & ok
                gd = float(y[inl & disc].sum()) / (nh - nh_hold) * 100  # discovery gain, bb/100
                if gd <= 0:
                    continue
                h = inl & ~disc
                m, se = per_hand(y[h], hand[h] // 2, nh_hold)  # holdout hands are the odd ones: index them densely
                s_h = np.bincount(hand[h] // 2, weights=y[h], minlength=nh_hold)  # each holdout hand's gain
                by_opp = {
                    meta["opponents"][o]: round(float(s_h[hold_opp == o].mean()) * 100, 3)
                    for o in range(len(meta["opponents"]))
                    if (hold_opp == o).any()
                }
                rule = {"when": simplify(conds), "do": move, "mode": mode}
                rule["id"] = "m-" + hashlib.sha1(json.dumps(rule, sort_keys=True).encode()).hexdigest()[:8]
                cands.append({**rule, "discovery_bb100": round(gd, 3), "holdout_bb100": round(m, 3),
                              "holdout_se": round(se, 3), "decisions_per_100": round(float(inl.sum()) / nh * 100, 2),
                              "holdout_by_opponent": by_opp, "text": mined_rules.text(rule)})  # fmt: skip
    z = statistics.NormalDist().inv_cdf(1 - 0.025 / max(len(cands), 1))  # two-sided 95%, Bonferroni
    for c in cands:
        c["holdout_lower"] = round(c["holdout_bb100"] - z * c["holdout_se"], 3)
        c["survives"] = c["holdout_lower"] > 0
    cands.sort(key=lambda c: -c["holdout_lower"])
    out = {"data": a.data, "meta": meta, "depth": a.depth, "min_leaf": a.min_leaf, "bonferroni_z": round(z, 3),
           "candidates": cands}  # fmt: skip
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{len(cands)} candidates, {sum(c['survives'] for c in cands)} survive the holdout (z {z:.2f})")
    for c in cands[:15]:
        print(f"  {'*' if c['survives'] else ' '} {c['holdout_bb100']:+7.3f} [lower {c['holdout_lower']:+.3f}] "
              f"{c['decisions_per_100']:6.1f}/100  {c['text']}")  # fmt: skip


def holm(ps):
    """Holm's step-down: for p-values in order, which are rejected at 0.05."""
    order = sorted(range(len(ps)), key=lambda k: ps[k])
    rej, m = [False] * len(ps), len(ps)
    for r, k in enumerate(order):
        if ps[k] > 0.05 / (m - r):
            break
        rej[k] = True
    return rej


def pval(m, se, side):
    """One-sided normal p-value of m > 0 (side 1) or m < 0 (side -1)."""
    zz = side * m / max(se, 1e-12)
    return 0.5 * math.erfc(zz / math.sqrt(2))


def test(a, dev):
    dealer, menu, B = setup(a, dev)
    base, _ = load(a.run, B, dev)
    base.rules, base.purify = spec(a.rules), a.purify
    cands = [c for c in json.load(open(a.cands))["candidates"] if c["survives"]][: a.top]
    opps = field(base, a.human)
    seed0 = dealer.seed
    report = []
    for c in cands:
        rule = {k: c[k] for k in ("id", "when", "do", "mode")}
        hero = copy.copy(base)
        hero.rules = base.rules + (rule,)
        row = {"id": c["id"], "text": c["text"], "seeds": {}}
        for s in a.seeds:
            diffs = {}
            for k, (name, opp) in enumerate(opps.items()):
                per = {}
                for who, pol in (("rule", hero), ("base", base)):
                    dealer.seed = s * 100_000 + 1000 * k  # the same cards for both
                    torch.manual_seed(s + k)
                    if name == "self":
                        opp = base  # the field's copies of the model are the model without the rule
                    *_, per[who] = duplicate(dealer, menu, pol, opp, a.hands, dev, per_deal=True)
                d = per["rule"] - per["base"]
                diffs[name] = d
            nm = len(diffs)
            pooled = sum(diffs.values()) / nm  # the mean over opponents of independent paired differences
            m, se = float(pooled.mean()) * 100, float(pooled.std()) / math.sqrt(len(pooled)) * 100
            each = {n: (float(d.mean()) * 100, float(d.std()) / math.sqrt(len(d)) * 100) for n, d in diffs.items()}
            worse = holm([pval(mm, ss, -1) for mm, ss in each.values()])
            row["seeds"][str(s)] = {"mean": round(m, 3), "ci": [round(m - 1.96 * se, 3), round(m + 1.96 * se, 3)],
                                    "p": pval(m, se, 1),
                                    "by_opponent": {n: [round(mm, 3), round(ss, 3)] for n, (mm, ss) in each.items()},
                                    "significantly_worse": [n for n, w in zip(each, worse) if w]}  # fmt: skip
            print(f"{c['id']} seed {s}: {m:+.3f} bb/100 [{m - 1.96 * se:+.3f}, {m + 1.96 * se:+.3f}]  worse: "
                  f"{row['seeds'][str(s)]['significantly_worse']}  {c['text']}", flush=True)  # fmt: skip
        report.append(row)
        dealer.seed = seed0
    for s in a.seeds:  # Holm over the candidates, per seed
        rej = holm([r["seeds"][str(s)]["p"] for r in report])
        for r, ok in zip(report, rej):
            r["seeds"][str(s)]["better"] = ok
    acc = json.load(open(a.accepted)) if os.path.exists(a.accepted) else {"rules": []}
    have = {r["id"] for r in acc["rules"]}
    for r, c in zip(report, cands):
        r["accepted"] = all(v["better"] and not v["significantly_worse"] for v in r["seeds"].values())
        if r["accepted"] and c["id"] not in have:
            acc["rules"].append({**{k: c[k] for k in ("id", "when", "do", "mode", "text")}, "run": a.run,
                                 "mined_from": a.cands, "holdout_bb100": c["holdout_bb100"],
                                 "test": r["seeds"], "added": time.strftime("%Y-%m-%d")})  # fmt: skip
    json.dump(acc, open(a.accepted, "w"), indent=1)
    json.dump({"run": a.run, "rules": a.rules, "hands": a.hands, "seeds": a.seeds, "tested": report},
              open(a.report or a.accepted.replace(".json", "_test.json"), "w"), indent=1)  # fmt: skip
    print(f"accepted {sum(r['accepted'] for r in report)} of {len(report)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "test"):
        s = sub.add_parser(name)
        s.add_argument("run")
        s.add_argument("--rules", default="PRO", help="the model's rule spec (PRO: the pro's six; mined JSON files)")
        s.add_argument("--purify", type=float, default=0.05)
        s.add_argument("--human", default="results/human_styles/styles.json")
        s.add_argument("--players", type=int, default=9)
        s.add_argument("--menu", default="mtt")
        s.add_argument("--abs", default="blueprint/out")
        s.add_argument("--lib", default="blueprint/libbp7.so")
        s.add_argument("--seed", type=int, default=7)
    c = sub.choices["collect"]
    c.add_argument("out")
    c.add_argument("--hands", type=int, default=2_000_000)
    c.add_argument("--batch", type=int, default=20000)
    c.add_argument("--plant", default="", help="positive control: a JSON file of leak rules (mode mix) for the model")
    c.add_argument("--seats", type=int, default=3, help="the model's seats per table; the field holds the rest")
    # exploration also randomises the later decisions of the hand, so it prices every move against a worse
    # continuation than the model plays and favours ending hands early (a 5% share made "fold every weak hand
    # multiway" look like +10 bb/100, 2026-12-06): the default prices the model's own policy, exactly
    c.add_argument("--explore", type=float, default=0.0)
    m = sub.add_parser("mine")
    m.add_argument("data")
    m.add_argument("out")
    m.add_argument("--depth", type=int, default=4)
    m.add_argument("--min-leaf", type=int, default=5000)
    t = sub.choices["test"]
    t.add_argument("cands")
    t.add_argument("accepted")
    t.add_argument("--top", type=int, default=6)
    t.add_argument("--hands", type=int, default=20000)
    t.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[101, 202])
    t.add_argument("--report")
    a = ap.parse_args()
    torch.manual_seed(getattr(a, "seed", 0))
    if a.cmd == "collect":
        collect(a, "cuda")
    elif a.cmd == "mine":
        mine(a)
    else:
        test(a, "cuda")


if __name__ == "__main__":
    main()
