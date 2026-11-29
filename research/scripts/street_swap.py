"""Which street carries a model's loss against an opponent? Street swaps (2026-11-29).

A frequency table says how a model plays differently, not what it costs. Here two models trained in the same game, A
(the good one, nm25) and B (the one that loses, nm49), are combined: a player that plays B's policy on some streets and
A's on the others. Each combination plays 1-vs-8 against the opponent on the same deals as A and B themselves, so
"A everywhere but B on the flop" minus A is what B's flop play costs (with A's play on the other streets), deal by
deal paired, with a 95% interval.

Usage (lab, from research):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=scripts .venv-gpu/bin/python \\
      scripts/street_swap.py --a nm25 --b nm49 --against station --out results/station/swap_nm49.json
"""

import argparse
import json
import math
import os

import torch
import torch.nn as nn

from ninemax_eval import load, setup
from ninemax_selfplay import duplicate

STREETS = ("preflop", "flop", "turn", "river")


class StreetMix(nn.Module):
    """b's policy on the streets in b_streets, a's on the others (the same inputs: both trained in one game)."""

    def __init__(self, a, b, b_streets, raised=None):
        super().__init__()
        self.a, self.b, self.bs, self.raised = a, b, sorted(b_streets), raised
        for k in ("menu_name", "texture", "seat_angles", "history"):
            if hasattr(a, k):
                setattr(self, k, getattr(a, k))

    def forward(self, feat, bk, street, st):
        la, va = self.a(feat, bk, street, st)
        lb, vb = self.b(feat, bk, street, st)
        m = torch.zeros_like(street, dtype=torch.bool)
        for s in self.bs:
            m |= street == s
        if self.raised is not None:  # only before any raise this street (False) or facing one (True)
            P = getattr(self.a, "P", 9)
            raises = feat[:, P + 4 + 5] * 4  # features(): seat one-hot, street one-hot, five scalars, raises / 4
            m &= (raises > 0.5) if self.raised else (raises < 0.5)
        return torch.where(m[:, None], lb, la), torch.where(m, vb, va)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="nm25")
    ap.add_argument("--b", default="nm49")
    ap.add_argument("--against", default="station")
    ap.add_argument("--hands", type=int, default=20000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--players", type=int, default=9)
    ap.add_argument("--menu", default="mtt")
    ap.add_argument("--abs", default="blueprint/out")
    ap.add_argument("--lib", default="blueprint/libbp7.so")
    ap.add_argument("--seed", type=int, default=41)
    a = ap.parse_args()
    dev = "cuda"
    dealer, menu, B = setup(a, dev)
    na, _ = load(os.path.join("blueprint", a.a), B, dev)
    nb, _ = load(os.path.join("blueprint", a.b), B, dev)
    arms = {a.a: na, a.b: nb}
    for s in range(4):  # b on one street, a elsewhere
        arms[f"{a.a} with {a.b} {STREETS[s]}"] = StreetMix(na, nb, [s])
    arms[f"{a.a} with {a.b} after the flop"] = StreetMix(na, nb, [1, 2, 3])
    arms[f"{a.a} with {a.b} preflop unraised"] = StreetMix(na, nb, [0], raised=False)
    arms[f"{a.a} with {a.b} preflop raised"] = StreetMix(na, nb, [0], raised=True)
    seed0 = dealer.seed
    per = {}
    for name, pol in arms.items():
        dealer.seed = seed0  # the same deals, stacks and rule draws for every arm
        torch.manual_seed(a.seed)
        m, lo, hi, per[name] = duplicate(dealer, menu, pol, a.against, a.hands, dev, per_deal=True)
        print(f"{name:<34} vs 8 x {a.against}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] bb/100", flush=True)
    out = {"a": a.a, "b": a.b, "against": a.against, "hands": a.hands, "arms": {}}
    for name, x in per.items():
        d = x - per[a.a]
        md, sd = float(d.mean()) * 100, float(d.std()) / math.sqrt(len(d)) * 100
        out["arms"][name] = {"bb_per_100": float(x.mean()) * 100,
                             "minus_a": [round(md, 2), round(md - 1.96 * sd, 2), round(md + 1.96 * sd, 2)]}  # fmt: skip
        print(f"  {name:<34} minus {a.a}: {md:+.2f} [{md - 1.96 * sd:+.2f}, {md + 1.96 * sd:+.2f}]", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
