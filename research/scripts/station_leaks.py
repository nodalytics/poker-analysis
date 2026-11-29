"""Where do the 9-max models lose to the calling station? (2026-11-29)

nm45 (-16.5), nm49 (-13.3) and nm50 (-13.0) lost most of nm25's win against the station, nm47, nm48 and nm51 did not.
Each model plays in every seat in turn against 8 copies of the station, on the same deals; its own decisions are
recorded and split by street, by whether it faces a bet, and by hand strength (the trainer's strength, 0..1):
  unopened   how often it bets or raises (a station calls almost everything, so a weak bet is a lost bet)
  facing     how often it folds, calls or raises (a station rarely bets, so its bets are strong)
and the result is split by hand: hands where the model bet or raised after the flop with a weak hand (strength below
--weak), hands where it called a bet after the flop with a weak hand, and the rest. Each part is bb per 100 deals, so
the parts add up to the total.

Usage (lab, from research):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=scripts .venv-gpu/bin/python \\
      scripts/station_leaks.py --runs nm25,nm45,nm47,nm48,nm49,nm51 --out results/station/leaks.json
"""

import argparse
import json
import os

import numpy as np
import torch

from ninemax_engine import BB
from ninemax_eval import load, setup
from ninemax_selfplay import FEAT, board_of, context, play

BINS = (0.0, 0.3, 0.5, 0.7, 0.85, 1.01)
STREETS = ("preflop", "flop", "turn", "river")


def run_one(run, opp, hands, a, dev):
    a.menu = json.load(open(os.path.join("blueprint", run, "config.json"))).get("menu", "medium")
    dealer, menu, B = setup(a, dev)
    net, _ = load(os.path.join("blueprint", run), B, dev)
    P = dealer.P
    dealer.seed = a.seed  # the same deals for every model
    bk, rk, cd = dealer.deal(hands, cards=FEAT["texture"])
    ctx = context(hands, P, dev)
    board = board_of(cd, P, dev)
    nb = len(BINS) - 1
    # [street, unopened 0 / facing 1, bin, action class: fold, check-call, bet-raise]
    cnt = np.zeros((4, 2, nb, 3))
    parts = {"weak_aggression": 0.0, "weak_calls": 0.0, "both": 0.0, "rest": 0.0}
    nparts = dict.fromkeys(parts, 0)
    total = 0.0
    for seat in range(P):
        pols = [opp] * P
        pols[seat] = net
        u, rec = play(dealer, menu, pols, bk, rk, record=True, dev=dev, learner=net, ctx=ctx, board=board)
        res = (u[:, seat] / BB).cpu().numpy()
        total += res.sum()
        agg_weak = np.zeros(hands, bool)
        call_weak = np.zeros(hands, bool)
        for g, i, f, legal, mybk, street, s, act, who in rec:
            g, st, s, act = g.cpu().numpy(), street.cpu().numpy(), s.float().cpu().numpy(), act.cpu().numpy()
            facing = legal[:, 0].cpu().numpy().astype(int)  # fold is legal only when there is a bet to call
            cls = np.where(act == 0, 0, np.where(act == 1, 1, 2))
            b = np.clip(np.searchsorted(BINS, s, side="right") - 1, 0, nb - 1)
            np.add.at(cnt, (st, facing, b, cls), 1)
            post_weak = (st > 0) & (s < a.weak)
            agg_weak[g[post_weak & (cls == 2)]] = True
            call_weak[g[post_weak & (facing == 1) & (cls == 1)]] = True
        for k, m in (("both", agg_weak & call_weak), ("weak_aggression", agg_weak & ~call_weak),
                     ("weak_calls", call_weak & ~agg_weak), ("rest", ~agg_weak & ~call_weak)):  # fmt: skip
            parts[k] += res[m].sum()
            nparts[k] += int(m.sum())
    n = hands * P  # hand-seatings
    out = {"bb_per_100": 100 * total / n, "hands": hands, "seatings": P}
    out["parts_bb_per_100"] = {k: 100 * v / n for k, v in parts.items()}
    out["parts_share_of_hands"] = {k: v / n for k, v in nparts.items()}
    freq = {}
    for si, sn in enumerate(STREETS):
        for fi, fn in enumerate(("unopened", "facing")):
            for bi in range(nb):
                c = cnt[si, fi, bi]
                tot = c.sum()
                if tot == 0:
                    continue
                key = f"{sn}/{fn}/{BINS[bi]:.2f}-{min(BINS[bi + 1], 1.0):.2f}"
                freq[key] = {"n": int(tot), "fold": c[0] / tot, "check_call": c[1] / tot, "bet_raise": c[2] / tot}
    out["frequencies"] = freq
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="nm25,nm45,nm47,nm48,nm49,nm51")
    ap.add_argument("--against", default="station")
    ap.add_argument("--hands", type=int, default=20000)
    ap.add_argument("--weak", type=float, default=0.5, help="below this strength a post-flop hand is weak")
    ap.add_argument("--out", required=True)
    ap.add_argument("--players", type=int, default=9)
    ap.add_argument("--abs", default="blueprint/out")
    ap.add_argument("--lib", default="blueprint/libbp7.so")
    ap.add_argument("--seed", type=int, default=31)
    a = ap.parse_args()
    dev = "cuda"
    res = {"against": a.against, "weak": a.weak, "bins": BINS, "runs": {}}
    for run in [r for r in a.runs.split(",") if r]:
        torch.manual_seed(a.seed)
        r = run_one(run, a.against, a.hands, a, dev)
        res["runs"][run] = r
        p = r["parts_bb_per_100"]
        print(f"{run:<6} vs 8 x {a.against}: {r['bb_per_100']:+.1f} bb/100; weak bets/raises after the flop "
              f"{p['weak_aggression']:+.1f}, weak calls {p['weak_calls']:+.1f}, both {p['both']:+.1f}, "
              f"rest {p['rest']:+.1f}", flush=True)  # fmt: skip
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
