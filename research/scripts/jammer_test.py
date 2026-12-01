"""The pro's experiment, measured: one player who moves all in whenever it can (the `jammer` rule player) at a table of
eight copies of a network, the jammer rotating through all nine seats on the same deals. Reports what the jammer
wins from them (bb/100, tournament equity in the network's game), with the network as it is and with an adapted
network that, facing an all-in before the flop, calls with preflop strength (equity against a random hand) of at
least T and folds the rest (pro_rules "call_jam"), for a sweep of T. The best T is what adapting to this player
could be worth; the network's own result is what it gives away by not adapting.

Usage (lab, from research):
  PYTHONPATH=scripts .venv-gpu/bin/python scripts/jammer_test.py blueprint/nm51 --deals 20000 --out results/rules/jammer.json
"""

import argparse
import copy
import json
import os

import numpy as np
import torch

from ninemax_engine import BB, Menu, run_dealer
from ninemax_eval import load
from ninemax_selfplay import FEAT, board_of, context, play
from seqtest import run_lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--deals", type=int, default=20000)
    ap.add_argument("--thresholds", default="0.40,0.45,0.50,0.55,0.60,0.65")
    ap.add_argument("--seed", type=int, default=4101)
    ap.add_argument("--opponents", default="jammer", help="rule players: jammer, or jamNN (shoves its top NN%%)")
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda"
    dealer = run_dealer(a.run, run_lib(a.run), None, 9, 0, dev, a.seed, "/tmp/jammer_test")
    net, _ = load(a.run, dealer.B, dev)
    menu = Menu(json.load(open(os.path.join(a.run, "config.json"))).get("menu", "medium"), dev)
    arms = {"network": net}
    for t in [float(x) for x in a.thresholds.split(",")]:
        p = copy.copy(net)  # the same weights; play() reads the rule attributes off this object
        p.rules, p.jam_call = ("call_jam",), t
        arms[f"call_jam {t:.2f}"] = p
    bk, rk, cd = dealer.deal(a.deals, cards=True)
    board = board_of(cd, dealer.P, dev) if FEAT["texture"] else None
    holes = torch.as_tensor(cd[:, : 2 * dealer.P], device=dev).view(-1, dealer.P, 2)
    ctx = context(a.deals, dealer.P, dev)
    res = {}
    with torch.no_grad():
        for opp in a.opponents.split(","):
            res[opp] = {}
            for name, pol in arms.items():
                pol.holes = holes
                jam = torch.zeros(a.deals, device=dev)
                for seat in range(dealer.P):
                    pols = [pol] * dealer.P
                    pols[seat] = opp
                    u, _ = play(dealer, menu, pols, bk, rk, dev=dev, ctx=ctx, board=board)
                    jam += u[:, seat] / BB
                x = (jam / dealer.P * 100).cpu().numpy()  # the jammer's bb/100, averaged over its nine seats
                m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
                res[opp][name] = {"jammer_bb100": m, "ci95": [m - 1.96 * se, m + 1.96 * se]}
                print(
                    f"{opp:7s} {name:16s} jammer {m:+8.1f} bb/100 [{m - 1.96 * se:+.1f}, {m + 1.96 * se:+.1f}]",
                    flush=True,
                )
    out = {"run": a.run, "deals": a.deals, "seed": a.seed, "arms": res}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
