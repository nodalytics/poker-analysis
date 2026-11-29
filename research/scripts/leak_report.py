"""Pre-flop leak reports for HandHQ players against nm28, the 6-max cash network (2026-11-29).

Version 1, pre-flop and by frequency: a human's hole cards are known only at showdown, so a decision cannot be scored
against nm28's policy for that hand. What can be compared is how often a player folds, calls (or checks) and raises in
each pre-flop spot, against how often nm28 does in the same spot:

  spot  the position counted from the button (BTN, CO, MP, UTG; SB, BB) and the situation: first in (only the
        blinds in), limped (no raise, a limper or the small blind completed), facing one raise, facing a 3-bet or more
  ref   nm28 playing itself at 6-handed 100bb-ish cash tables (its own game, --sims tables), the same classification

For a player, the deviation in a spot is the total variation between their frequencies (shrunk to the population's
with --prior pseudo-decisions) and nm28's; their deviation D is its average over their decisions (each spot weighted
by how often they are in it). The leak report lists each player's spots with the largest weighted deviation.

Does it mean anything? (pre-registered in docs/2026-11-27-poker-foundation-model.md, "Leak reports"): each player's
hands are split in time; D on the first half against their win rate on the second half (bb/100), over players with
at least --min-hands hands in each half. Kept if the rank correlation is below 0 with its 95% bootstrap interval
(over players) below 0, and below the same correlation for D_pop, the deviation from the population's frequencies
(so nm28 adds something beyond "plays unlike most players").

Only hands dealt to exactly 6 players, no straddles, with winnings recorded (many HandHQ hands have none).

Usage (lab, from research):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=scripts .venv-gpu/bin/python scripts/leak_report.py \\
      ~/datasets/phh-dataset/data/handhq/*NLH* --out results/leaks/report.json
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import torch

POS = ("BTN", "CO", "MP", "UTG", "SB", "BB")
SIT = ("first_in", "limped", "vs_raise", "vs_3bet")
ACT = ("fold", "call", "raise")
NCELL = len(POS) * len(SIT)


def cell(pos, sit):
    return pos * len(SIT) + sit


def pos_index(k, n):
    """Seat k (0 the small blind, 1 the big blind, then in order to the button, n - 1) at an n-handed table."""
    if k == 0:
        return 4
    if k == 1:
        return 5
    return min(n - 1 - k, 3)  # 0 the button, 1 the cut-off, 2 MP, 3 UTG (and earlier)


def situation(raises, limped):
    if raises >= 2:
        return 3
    if raises == 1:
        return 2
    return 1 if limped else 0


# ---- the humans ----


def _hands(path):
    from hand_histories import parse_phh

    m = re.search(r"_(\d+)NLH", path)
    stake = int(m.group(1)) if m else 0
    text = open(path, errors="replace").read()
    parts = re.split(r"(?m)^\[\d+\]\s*$", text) if path.endswith(".phhs") else [text]
    out = []
    for part in parts:
        if not part.strip():
            continue
        d = parse_phh(part)
        names, acts = d.get("players"), d.get("actions")
        blinds, win = d.get("blinds_or_straddles"), d.get("winnings")
        if not all(isinstance(x, list) for x in (names, acts, blinds, win)) or len(names) != 6:
            continue
        if len(blinds) < 2 or not blinds[1] or any(float(x) for x in blinds[2:]):
            continue
        if sum(float(x) for x in win) <= 0:  # many HandHQ hands carry no winnings (all zero): no result to score
            continue
        bb = float(blinds[1])
        key = (int(d.get("year", 0)), int(d.get("month", 0)), int(d.get("day", 0)), str(d.get("time", "")),
               str(d.get("hand", "")))  # fmt: skip
        n = 6
        bets = [float(blinds[0]), float(blinds[1])] + [0.0] * (n - 2)
        put = [0.0] * n
        raises, pre, dec = 0, True, []
        try:
            for a in acts:
                f = a.split()
                if f[0] == "d":
                    if f[1] == "db":
                        pre = False
                        for j in range(n):
                            put[j] += bets[j]
                        bets = [0.0] * n
                    continue
                if len(f) < 2 or f[1] not in ("f", "cc", "cbr"):
                    continue
                i = int(f[0][1:]) - 1
                if pre:
                    limped = sum(bets) > float(blinds[0]) + bb + 1e-9
                    c = cell(pos_index(i, n), situation(raises, limped))
                    dec.append((i, c, ("f", "cc", "cbr").index(f[1])))
                if f[1] == "cc":
                    bets[i] = max(bets)
                elif f[1] == "cbr":
                    bets[i] = float(f[2])
                    if pre:
                        raises += 1
            # the last street's uncalled excess goes back to its bettor; sites differ on whether winnings include it
            # (PartyPoker does, PokerStars does not), so the reading that matches the pot (less a little rake) is used
            top = max(range(n), key=lambda j: bets[j])
            refund = bets[top] - max(bets[j] for j in range(n) if j != top)
            for j in range(n):
                put[j] += bets[j]
            pot, won = sum(put), sum(float(x) for x in win)
            if refund > 0 and abs(won - (pot - refund)) < abs(won - pot):
                put[top] -= refund
            net = [(float(win[j]) - put[j]) / bb for j in range(n)]
        except (ValueError, IndexError):
            continue
        out.append((key, stake, [names[j] for j in range(n)], dec, net))
    return out


# ---- nm28 ----


def reference(run, sims, a, dev):
    """nm28's pre-flop frequencies per spot, playing itself at 6-handed tables of its own game."""
    from ninemax_engine import BB, Tables, strength
    from ninemax_eval import load, setup
    from ninemax_selfplay import FEAT, context, features, masked

    a.menu = json.load(open(os.path.join(run, "config.json"))).get("menu", "medium")
    dealer, menu, B = setup(a, dev)
    net, _ = load(run, B, dev)
    FEAT["short"] = 0.0  # every cash table seats its full complement (6), as the human sample
    counts = np.zeros((NCELL, 3))
    done_tables = 0
    while done_tables < sims:
        G = min(20000, sims - done_tables)
        stacks, pay = context(G, dealer.P, dev)
        bk, rk, cd = dealer.deal(G, cards=FEAT["texture"])
        T = Tables(G, dealer.P, menu, dev, stacks=stacks)
        seated = T.stack > 0
        nseat = seated.sum(1)
        keep_t = nseat == 6
        while True:
            act = (~T.done) & (T.street == 0)
            g = act.nonzero().squeeze(1)
            if len(g) == 0:
                break
            i = T.actor[g]
            s = strength(dealer, bk[g], T.street[g]).gather(1, i[:, None]).squeeze(1)
            feat, legal = features(T, g, i)
            with torch.no_grad():
                lg, _ = net(feat, bk[g, i], T.street[g], s)
            p = torch.softmax(masked(lg, legal), 1)
            a_ = torch.multinomial(p, 1).squeeze(1)
            # the spot: position among the seated, counted from the button (the last seated seat)
            st = seated[g]
            later = (st & (torch.arange(dealer.P, device=dev)[None, :] > i[:, None])).sum(1)
            pos = torch.where(i == 0, 4, torch.where(i == 1, 5, later.clamp(max=3)))
            c = T.contrib[g].float()
            limped = c.sum(1) > 1.5 * BB + 1e-6  # more than the blinds in (cash: no ante)
            sit = torch.where(T.raises[g] >= 2, 3, torch.where(T.raises[g] == 1, 2, torch.where(limped, 1, 0)))
            cls = torch.where(a_ == 0, 0, torch.where(a_ == 1, 1, 2))
            ok = keep_t[g]
            idx = (pos * len(SIT) + sit)[ok].cpu().numpy()
            np.add.at(counts, (idx, cls[ok].cpu().numpy()), 1)
            T.step(g, a_)
        done_tables += G
    return counts


# ---- the report ----


def freqs(cnt, prior_p, k):
    """Shrunk frequencies [NCELL, 3] from counts and a prior per spot."""
    return (cnt + k * prior_p) / (cnt.sum(1, keepdims=True) + k)


def deviation(cnt, ref_p, prior_p, k):
    """Average total variation from ref over the decisions counted (spots weighted by their share)."""
    n = cnt.sum(1)
    if n.sum() == 0:
        return np.nan, np.zeros(NCELL)
    tv = 0.5 * np.abs(freqs(cnt, prior_p, k) - ref_p).sum(1)
    w = n / n.sum()
    return float((w * tv).sum()), w * tv


def counts_of(hs):
    """Decision counts [NCELL, 3] over a player's hands (each a list of (spot, action))."""
    cnt = np.zeros((NCELL, 3))
    for dec, _ in hs:
        for cl, ac in dec:
            cnt[cl, ac] += 1
    return cnt


def describe(c, cnt, ref_p, prior_p, k):
    f = freqs(cnt[None, c], prior_p[None, c], k)[0]
    pos, sit = POS[c // len(SIT)], SIT[c % len(SIT)]
    gaps = ", ".join(f"{ACT[j]} {100 * f[j]:.0f}% (nm28 {100 * ref_p[c, j]:.0f}%)" for j in range(3))
    return f"{pos} {sit.replace('_', ' ')}: {gaps}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default="blueprint/nm28")
    ap.add_argument("--sims", type=int, default=200000)
    ap.add_argument("--prior", type=float, default=10.0)
    ap.add_argument("--min-hands", type=int, default=200, help="per half, for the validation")
    ap.add_argument("--report-players", type=int, default=20)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--players", type=int, default=9)
    ap.add_argument("--abs", default="blueprint/out")
    ap.add_argument("--lib", default="blueprint/libbp7.so")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    ref_cnt = reference(a.run, a.sims, a, "cuda")
    files = []
    for d in a.dirs:
        files += sorted(glob.glob(os.path.join(d, "**", "*.phh*"), recursive=True))
    hands = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(_hands, files, chunksize=8):
            hands += r
    hands.sort(key=lambda h: h[0])
    n_hands = len(hands)
    # per player: their hands in time order, each (decision counts [NCELL, 3], result in bb)
    per = defaultdict(list)
    pop = np.zeros((NCELL, 3))
    for key, stake, names, dec, net in hands:
        mine = [[] for _ in range(6)]
        for i, cl, ac in dec:
            mine[i].append((cl, ac))
            pop[cl, ac] += 1
        for j in range(6):
            per[names[j]].append((mine[j], net[j]))
    del hands
    pop_p = pop / np.maximum(pop.sum(1, keepdims=True), 1)
    ref_p = np.where(ref_cnt.sum(1, keepdims=True) > 0, ref_cnt / np.maximum(ref_cnt.sum(1, keepdims=True), 1), pop_p)
    k = a.prior
    # validation: deviation on the first half, win rate on the second
    rows = []
    for name, hs in per.items():
        h = len(hs) // 2
        if h < a.min_hands:
            continue
        first = counts_of(hs[:h])
        later = np.array([x[1] for x in hs[h:]])
        d_ref, _ = deviation(first, ref_p, pop_p, k)
        d_pop, _ = deviation(first, pop_p, pop_p, k)
        rows.append((d_ref, d_pop, 100 * later.mean(), len(hs)))
    rows = np.array(rows)
    rng = np.random.default_rng(1)

    def rank(x):
        return np.argsort(np.argsort(x)).astype(float)

    def spearman(x, y):
        return float(np.corrcoef(rank(x), rank(y))[0, 1])

    res = {"hands": n_hands, "players": len(per), "validated_players": int(len(rows)), "prior": k,
           "min_hands_per_half": a.min_hands, "reference": a.run, "reference_decisions": int(ref_cnt.sum())}  # fmt: skip
    if len(rows) > 10:
        rs = {"nm28": spearman(rows[:, 0], rows[:, 2]), "population": spearman(rows[:, 1], rows[:, 2])}
        bs = {"nm28": [], "population": [], "difference": []}
        for _ in range(a.boot):
            ix = rng.integers(0, len(rows), len(rows))
            x, y, z = rows[ix, 0], rows[ix, 1], rows[ix, 2]
            r1, r2 = spearman(x, z), spearman(y, z)
            bs["nm28"].append(r1), bs["population"].append(r2), bs["difference"].append(r1 - r2)
        res["rank_correlation_with_later_bb100"] = {
            key: [rs.get(key, rs["nm28"] - rs["population"]), *np.percentile(v, [2.5, 97.5]).tolist()]
            for key, v in bs.items()
        }
        q = np.quantile(rows[:, 0], [0.25, 0.75])
        res["later_bb100_by_deviation_quartile"] = {
            "lowest quarter": float(rows[rows[:, 0] <= q[0], 2].mean()),
            "middle half": float(rows[(rows[:, 0] > q[0]) & (rows[:, 0] < q[1]), 2].mean()),
            "highest quarter": float(rows[rows[:, 0] >= q[1], 2].mean()),
        }
        r = res["rank_correlation_with_later_bb100"]
        res["kept"] = bool(r["nm28"][2] < 0 and r["difference"][2] < 0)
    res["spots"] = {f"{POS[c // len(SIT)]} {SIT[c % len(SIT)]}": {
        "nm28": dict(zip(ACT, ref_p[c].round(3).tolist())), "population": dict(zip(ACT, pop_p[c].round(3).tolist())),
        "decisions": int(pop[c].sum()), "nm28_decisions": int(ref_cnt[c].sum())} for c in range(NCELL)}  # fmt: skip
    # the leak reports: the players with the most hands, their three largest weighted deviations
    top = sorted(per.items(), key=lambda kv: -len(kv[1]))[: a.report_players]
    reports = []
    for name, hs in top:
        cnt = counts_of(hs)
        d, contrib = deviation(cnt, ref_p, pop_p, k)
        worst = np.argsort(-contrib)[:3]
        reports.append({"player": name, "hands": len(hs), "bb_per_100": 100 * float(np.mean([x[1] for x in hs])),
                        "deviation": d, "leaks": [describe(int(c), cnt, ref_p, pop_p, k) for c in worst]})  # fmt: skip
    res["reports"] = reports
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({x: res[x] for x in res if x not in ("spots", "reports")}, indent=1), flush=True)
    for r in reports[:5]:
        print(f"{r['player'][:10]} {r['hands']} hands {r['bb_per_100']:+.1f} bb/100, D {r['deviation']:.3f}: "
              + "; ".join(r["leaks"]), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
