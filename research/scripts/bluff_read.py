"""Can a bluff read be made on real players? (HandHQ, 2009 online cash games; 2026-12-02)

Kestrel's adapted network calls down an over-bluffer (bluffer_test.py: +15 to +38 bb/100 against rule bluffers, at
most -1.6 when wrong), but needs a read that finds one. On the test platform neither candidate separated its bluffer
bots. Here, on people: each player's hands in time order, split in half; the reads are measured on the first half
only and the outcome on the second half only, so nothing overlaps.

The outcome: river bets or raises by the player that were called (the last on the river, so a showdown), and the share
the player lost (net for the hand below zero; no cards need be shown). That is what a caller of that player's river bets wins, the thing calling down exploits.

Reads (first half):
  called_lost   the same outcome, on the first half (does a player's own record carry forward?)
  open_bet      after the flop, with no bet yet on the street: bets made / chances
  aggression    after the flop: bets and raises / (bets, raises and calls); Kestrel's station read
  river_bet     river: bets and raises / river actions

Each read sorts players into fifths (players with at least --min first-half chances); the second-half river bets
called are pooled by fifth, with Wilson 95% intervals. A placebo: the same with the reads shuffled between players
within a folder (site and stake), so the fifths' spread from chance alone is shown alongside.

Usage (lab, from research):
  .venv-gpu/bin/python scripts/bluff_read.py ~/research/handhq_30k.pkl results/rules/bluff_read_handhq.json
"""

import json
import math
import pickle
import random
import sys
from collections import defaultdict

import numpy as np


def wilson(k, n):
    if n == 0:
        return [float("nan")] * 3
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [p, c - h, c + h]


def hand_events(hd):
    """Per player in one hand: dict of counts (open chances and bets, aggressive, passive, river acts and bets,
    river bets called to a showdown and lost)."""
    ev = defaultdict(lambda: defaultdict(int))
    street, bet_on_street = None, False
    last_river_bettor, river_called = None, False
    for r in hd["rows"]:
        st, p, a = r["street"], r["player"], r["action"]
        if st == "preflop":
            continue
        if st != street:
            street, bet_on_street = st, False
        e = ev[p]
        aggr = a == "cbr"
        if not bet_on_street and r["to_call"] == 0:
            e["open_n"] += 1
            e["open_b"] += aggr
        if aggr:
            e["aggr"] += 1
        elif a == "cc" and r["to_call"] > 0:
            e["pass"] += 1
        if st == "river":
            e["river_n"] += 1
            e["river_b"] += aggr
            if aggr:
                last_river_bettor, river_called = r["seat"], False
            elif a == "cc" and r["to_call"] > 0 and last_river_bettor is not None:
                river_called = True
        bet_on_street |= aggr
    # the last river bet or raise was called: a showdown, which the bettor lost if their net is below zero. Not by the
    # cards shown: a caller who loses usually mucks, so requiring two hands shown keeps mostly the callers' wins (that
    # read 0.712 lost; by cards and by net agreed on 99.95% of those hands)
    if last_river_bettor is not None and river_called:
        p = hd["players"][last_river_bettor]
        ev[p]["called"] += 1
        ev[p]["lost"] += hd["net"][last_river_bettor] < 0
    return ev


READS = {
    "called_lost": ("lost", "called"),
    "open_bet": ("open_b", "open_n"),
    "aggression": ("aggr", None),  # aggr / (aggr + pass)
    "river_bet": ("river_b", "river_n"),
}


def rate(c, read):
    x, n = READS[read]
    den = c["aggr"] + c["pass"] if n is None else c[n]
    return (c[x] / den if den else float("nan")), den


def fifths(players, read, min_n, shuffle_rng=None):
    """Pool second-half called river bets by the fifth of the first-half read."""
    rows = [(rate(first, read), second) for first, second, _ in players]
    rows = [(r, s) for (r, n), s in rows if n >= min_n and not math.isnan(r)]
    if shuffle_rng is not None:  # placebo: reads shuffled within folder
        by = defaultdict(list)
        keep = [(r, s, f) for ((r, n), s), (_, _, f) in zip(((rate(a, read), b) for a, b, _ in players), players)
                if n >= min_n and not math.isnan(r)]  # fmt: skip
        for r, s, f in keep:
            by[f].append([r, s])
        rows = []
        for f, lst in by.items():
            rs = [r for r, _ in lst]
            shuffle_rng.shuffle(rs)
            rows += [(r, s) for r, (_, s) in zip(rs, lst)]
    if len(rows) < 5:
        return None
    qs = np.quantile([r for r, _ in rows], [0.2, 0.4, 0.6, 0.8])
    out = []
    for q in range(5):
        sel = [(r, s) for r, s in rows if (q == 0 or r > qs[q - 1]) and (q == 4 or r <= qs[q])]
        k = sum(s["lost"] for _, s in sel)
        n = sum(s["called"] for _, s in sel)
        out.append({"players": len(sel), "read_mean": float(np.mean([r for r, _ in sel])) if sel else None,
                    "called": n, "lost": wilson(k, n)})  # fmt: skip
    return out


def main(cache, out_path, min_n=30):
    data = pickle.load(open(cache, "rb"))  # our own cache, written by behaviour.py on the lab: trusted input
    players = []  # (first-half counts, second-half counts, folder)
    total_hands = 0
    for folder, hands in data.items():
        per = defaultdict(list)
        for hd in hands:
            total_hands += 1
            for p, c in hand_events(hd).items():
                per[p].append(c)
        for p, evs in per.items():
            if len(evs) < 40:
                continue
            h = len(evs) // 2
            a, b = defaultdict(int), defaultdict(int)
            for c in evs[:h]:
                for k, v in c.items():
                    a[k] += v
            for c in evs[h:]:
                for k, v in c.items():
                    b[k] += v
            players.append((a, b, folder))
    allk = sum(s["lost"] for _, s, _ in players)
    alln = sum(s["called"] for _, s, _ in players)
    rep = {"cache": "handhq_30k.pkl", "hands": total_hands, "players": len(players), "min_first_half_chances": min_n,
           "population_second_half": {"called": alln, "lost": wilson(allk, alln)}, "reads": {}}  # fmt: skip
    print(f"{total_hands} hands, {len(players)} players with 40+ postflop hands; second half: {alln} river bets "
          f"called, lost {allk / max(1, alln):.3f}")  # fmt: skip
    rng = random.Random(1)
    for read in READS:
        real = fifths(players, read, min_n)
        plac = [fifths(players, read, min_n, rng) for _ in range(20)]
        if real is None:
            continue
        spread = real[4]["lost"][0] - real[0]["lost"][0]
        pl = [p[4]["lost"][0] - p[0]["lost"][0] for p in plac if p]
        rep["reads"][read] = {"fifths": real, "top_minus_bottom": spread,
                              "placebo_top_minus_bottom": [float(np.mean(pl)), float(np.std(pl))]}  # fmt: skip
        print(f"\n{read}: top fifth minus bottom {spread:+.3f}; placebo {np.mean(pl):+.3f} sd {np.std(pl):.3f}")
        for q, f in enumerate(real):
            lo, a, b = f["lost"][0], f["lost"][1], f["lost"][2]
            print(f"  fifth {q + 1}: {f['players']:5d} players, read {f['read_mean']:.3f}, {f['called']:6d} called, "
                  f"lost {lo:.3f} [{a:.3f}, {b:.3f}]")  # fmt: skip
    json.dump(rep, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(x) for x in sys.argv[3:4]))
