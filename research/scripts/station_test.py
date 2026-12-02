"""Exploiting a calling station: one rule player that never bets or raises after the flop and calls any bet (`station`:
every hand before the flop too; `stationNN`: its top NN% before the flop, folding the rest) at a table of eight
copies of a network, the station rotating through all nine seats on the same deals. Reports what the station wins
from them (bb/100; negative is what they take from it), with the network as it is and with adapted networks that,
after the flop with the station still in the hand, bet or raise their biggest size with strength of at least V (value
bets the station pays off) and never bet or raise below B (bluffs it calls). pro_rules "vs_station". The arms are
pairs B/V; B = 0 is value only, V = 2 (never reached) is no-bluff only.

Usage (lab, from research):
  PYTHONPATH=scripts .venv-gpu/bin/python scripts/station_test.py blueprint/nm51 --deals 20000 \\
      --out results/rules/station_nm51.json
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
    ap.add_argument("--arms", default="0.5/2,0/0.6,0/0.7,0/0.8,0.5/0.6,0.5/0.7,0.5/0.8,0.6/0.7", help="B/V pairs")
    ap.add_argument("--seed", type=int, default=4201)
    ap.add_argument("--opponents", default="station,station50,station30", help="rule players, or network (a misread)")
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda"
    dealer = run_dealer(a.run, run_lib(a.run), None, 9, 0, dev, a.seed, "/tmp/station_test")
    bk0, _, _ = dealer.raw(1 << 16)  # the tag and reg rule players' pre-flop thresholds, as in the trainer
    pre_s = dealer.pre_strength[torch.tensor(bk0[:, :, 0].ravel(), device=dev)]
    dealer.pre_q = (torch.quantile(pre_s, 0.88).item(), torch.quantile(pre_s, 0.65).item())
    net, _ = load(a.run, dealer.B, dev)
    menu = Menu(json.load(open(os.path.join(a.run, "config.json"))).get("menu", "medium"), dev)
    arms = {"network": net}
    for pair in a.arms.split(","):
        b, v = (float(x) for x in pair.split("/"))
        p = copy.copy(net)  # the same weights; play() reads the rule attributes off this object
        p.rules, p.bluff_t, p.value_t = ("vs_station",), b, v
        arms[f"B{b:.2f} V{v:.2f}"] = p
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
                won = torch.zeros(a.deals, device=dev)
                for seat in range(dealer.P):
                    pol.target_seat = seat
                    pols = [pol] * dealer.P
                    pols[seat] = net if opp == "network" else opp  # "network": a misread, the target plays normally
                    u, _ = play(dealer, menu, pols, bk, rk, dev=dev, ctx=ctx, board=board)
                    won += u[:, seat] / BB
                x = (won / dealer.P * 100).cpu().numpy()  # the station's bb/100, averaged over its nine seats
                m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
                res[opp][name] = {"station_bb100": m, "ci95": [m - 1.96 * se, m + 1.96 * se]}
                if name == "network":
                    base = x
                d = base - x  # the gain over the network as it is, paired on the same deals
                dm, dse = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
                res[opp][name]["gain_bb100"], res[opp][name]["gain_ci95"] = dm, [dm - 1.96 * dse, dm + 1.96 * dse]
                print(
                    f"{opp:10s} {name:12s} station {m:+8.1f} bb/100 [{m - 1.96 * se:+.1f}, {m + 1.96 * se:+.1f}]"
                    f"  gain {dm:+7.1f} [{dm - 1.96 * dse:+.1f}, {dm + 1.96 * dse:+.1f}]",
                    flush=True,
                )
    out = {"run": a.run, "deals": a.deals, "seed": a.seed, "arms": res}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
