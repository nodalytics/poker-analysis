"""A model family's league (2026-12-06, the pro models): every model with its family's play rules, on duplicate deals.

  mixed   all the models at one table: a lineup that fills the nine seats in turn (A B C D A B C D A for four), played
          in all nine rotations on the same deals, so every model sits in every seat; each model's result is its
          average per seat it held, per deal (bb/100 and a 95% interval over deals)
  pairs   one model against eight copies of another, in each of the nine seats (ninemax_selfplay.duplicate), for every
          ordered pair: the head-to-head matrix

Every model follows the rules (default pro_rules.PRO) with purify 0.05, as Kestrel plays a pro model. The models must
share a game and an abstraction: one dealer deals for all (libbp5 and libbp7 bucket every street identically, checked
on 4,000 deals, 2026-12-06).

Usage (lab, from research):
  PYTHONPATH=scripts .venv-gpu/bin/python scripts/pro_league.py blueprint/nm51pro blueprint/nm25pro ... \\
      [--hands 20000] [--modes mixed,pairs] [--rules PRO] [--purify 0.05] [--out results/pro_model/league.json]
"""

import argparse
import itertools
import json
import math
import os

import torch

import mined_rules
import pro_rules
from ninemax_engine import BB, Menu, run_dealer
from ninemax_eval import load
from ninemax_selfplay import FEAT, board_of, context, duplicate, play
from seqtest import run_lib


def name_of(run):
    return os.path.basename(run.rstrip("/"))


def mixed(dealer, menu, nets, n, dev):
    P = dealer.P
    names = list(nets)
    lineup = [names[k % len(names)] for k in range(P)]
    bk, rk, cd = dealer.deal(n, cards=True)
    board = board_of(cd, P, dev) if FEAT["texture"] else None
    holes = torch.as_tensor(cd[:, : 2 * P], device=dev).view(-1, P, 2)
    for net in nets.values():
        net.holes = holes
    ctx = context(n, P, dev)  # the same stacks and payouts in every rotation
    tot = {m: torch.zeros(n, device=dev) for m in names}
    cnt = dict.fromkeys(names, 0)
    for r in range(P):
        seats = lineup[r:] + lineup[:r]
        u, _ = play(dealer, menu, [nets[m] for m in seats], bk, rk, dev=dev, ctx=ctx, board=board)
        for s, m in enumerate(seats):
            tot[m] += u[:, s] / BB
            cnt[m] += 1
    out = {}
    for m in names:
        x = (tot[m] / cnt[m]).cpu().numpy()
        mean, se = x.mean() * 100, x.std() / math.sqrt(len(x)) * 100
        out[m] = [round(float(v), 2) for v in (mean, mean - 1.96 * se, mean + 1.96 * se)]
    return {"lineup": lineup, "results": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--hands", type=int, default=20000, help="deals per match (each played in nine seatings)")
    ap.add_argument("--modes", default="mixed,pairs")
    ap.add_argument("--rules", default=",".join(pro_rules.PRO), help="every model's rules: names, mined-rule files")
    ap.add_argument("--purify", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    dealer = run_dealer(a.runs[0], run_lib(a.runs[0]), None, 9, 0, dev, a.seed, "/tmp/pro_league")
    nets = {}
    for r in a.runs:
        net, hands = load(r, dealer.B, dev)  # every run is the same game (checked by the caller); the last sets it
        net.rules = mined_rules.parse(a.rules)  # names, and JSON files of mined rules
        net.purify = a.purify
        nets[name_of(r)] = net
        print(f"{r}: {hands / 1e9:.2f} B hands", flush=True)
    menu = Menu(json.load(open(os.path.join(a.runs[0], "config.json"))).get("menu", "medium"), dev)
    res = {"runs": a.runs, "hands": a.hands, "rules": list(nets[name_of(a.runs[0])].rules), "purify": a.purify}
    modes = a.modes.split(",")
    if "mixed" in modes:
        res["mixed"] = mixed(dealer, menu, nets, a.hands, dev)
        print("mixed table, lineup", " ".join(res["mixed"]["lineup"]), flush=True)
        for m, (v, lo, hi) in sorted(res["mixed"]["results"].items(), key=lambda kv: -kv[1][0]):
            print(f"  {m:>10} {v:+7.2f} bb/100 [{lo:+.2f}, {hi:+.2f}]", flush=True)
    if "pairs" in modes:
        res["pairs"] = {}
        for h, v in itertools.permutations(nets, 2):
            m, lo, hi = duplicate(dealer, menu, nets[h], nets[v], a.hands, dev)
            res["pairs"][f"{h} vs {v}"] = [round(float(x), 2) for x in (m, lo, hi)]
            print(f"  {h:>10} vs 8 x {v:<10} {m:+7.2f} bb/100 [{lo:+.2f}, {hi:+.2f}]", flush=True)
        res["pairs_mean"] = {
            h: round(sum(res["pairs"][f"{h} vs {v}"][0] for v in nets if v != h) / (len(nets) - 1), 2) for h in nets
        }
    res["rule_spots"] = dict(pro_rules.FIRED)  # decisions each rule's spot came up in: proof the rules were on
    print("rule spots", res["rule_spots"], flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
