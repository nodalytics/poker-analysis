"""Does reading the opponent help nm25? Stage 1: a counted read of how often they fold (2026-11-28).

The HandHQ bluff test (opp_exploit.py) found a player's fold rate worth money to a bluffer: +3.78 bb per 100 spots
[+3.45, +4.13]. Here the same idea inside nm25's own game. nm25's bluffing is tuned to how players like itself fold;
the read moves it by how much more (or less) often THIS table's players fold to a bet after the flop:

  shift = k * (logit f_opp - logit f_ref)

added to the logits of nm25's bet and raise sizes (not the all-in) after the flop when its hand is weak (st < thr),
where f_opp is the opponents' fold rate facing a bet after the flop, counted on separate calibration deals, and f_ref
the same rate of nm25's own copies (what nm25 is tuned for). A station (who never folds) gets fewer bluffs, a nit
more. Stage 1 gives the read full knowledge of the opponent type (counted over 4,000 deals: the 50-or-more-hands case
of the bluff test); stage 2 replaces the count with the opponent model (the Mamba-attention hybrid) reading hands as
they come.

Pre-registered (docs/2026-11-27-poker-foundation-model.md, "Reading the opponent inside nm25"): nm25 with the read
against nm25 on the same deals, 1-vs-8 against each opponent (the rule players, the partner's players, the named
archetypes and 20 generated styles); a placebo read takes the fold rate of a different opponent at random.
Kept if the mean difference over the opponents is above 0 (its 95% interval), the placebo's is not, and no opponent
is worse than -1.0 bb/100.

Usage (lab, from research):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=scripts .venv-gpu/bin/python \
      scripts/ninemax_read.py --out results/read/stage1.json
"""

import argparse
import json
import math
import random

import torch
import torch.nn as nn

from ninemax_eval import load, setup
import ninemax_selfplay
from ninemax_selfplay import FEAT, board_of, context, duplicate, play
from pipeline_opponents import Style, styles


class Reader(nn.Module):
    """base's policy, its bets and raises (not the all-in) after the flop with a weak hand moved by shift."""

    def __init__(self, base, shift, thr):
        super().__init__()
        self.base, self.shift, self.thr = base, float(shift), thr
        self.menu_name = getattr(base, "menu_name", None)
        self.size_head = getattr(base, "size_head", False)

    def forward(self, feat, bk, street, st):
        lg, v = self.base(feat, bk, street, st)
        if self.shift == 0.0:
            return lg, v
        m = (street > 0) & (st < self.thr)
        lg = lg.clone()
        lg[m, 2:-1] += self.shift
        return lg, v


def fold_rate(dealer, menu, hero, opp, n, dev):
    """The opponents' fold rate facing a bet after the flop, nm25 in seat 0 and eight copies of opp."""
    P = dealer.P
    bk, rk, cd = dealer.deal(n, cards=FEAT["texture"])
    pols = [hero] + [opp] * (P - 1)
    # the raise3x/5x/8x players open on their own menus, which cannot be recorded beside the table's: calibrated on
    # the table's menu (after the flop they play as the regular whatever their opens)
    own = ninemax_selfplay.RULE_OWN_MENU.pop(opp, None) if isinstance(opp, str) else None
    _, rec = play(dealer, menu, pols, bk, rk, record=True, dev=dev, learner=None, ctx=context(n, P, dev),
                  board=board_of(cd, P, dev))  # fmt: skip
    folds = faced = 0
    for g, i, f, legal, mybk, street, s, a, who in rec:
        m = (street > 0) & (i != 0) & legal[:, 0] & legal[:, 1]  # an opponent facing a bet after the flop
        faced += int(m.sum())
        folds += int((m & (a == 0)).sum())
    if own:
        ninemax_selfplay.RULE_OWN_MENU[opp] = own
    return folds / max(faced, 1), faced


def logit(p):
    p = min(max(p, 1e-3), 1 - 1e-3)
    return math.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="blueprint/nm25")
    ap.add_argument("--against", default="reg,tag,maniac,station,bluffer,jammer,raise3x,raise5x,raise8x")
    ap.add_argument("--styles", type=int, default=20)
    ap.add_argument("--style-seed", type=int, default=2026)
    ap.add_argument("--k", type=float, default=1.0)
    ap.add_argument("--thr", type=float, default=0.4)
    ap.add_argument("--calib", type=int, default=4000, help="calibration deals per opponent")
    ap.add_argument("--min-bets", type=int, default=50, help="fewer bets faced in calibration: no read (shift 0)")
    ap.add_argument("--hands", type=int, default=10000, help="deals per match (x 9 seatings)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--players", type=int, default=9)
    ap.add_argument("--menu", default="mtt")
    ap.add_argument("--abs", default="blueprint/out")
    ap.add_argument("--lib", default="blueprint/libbp7.so")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    dev = "cuda"
    dealer, menu, B = setup(a, dev)
    base, _ = load(a.run, B, dev)
    opps = {r: r for r in a.against.split(",") if r}
    opps.update({n: Style(base, p) for n, p in styles(a.styles, a.style_seed).items()})
    seed0 = dealer.seed
    dealer.seed = seed0 + 777_000  # calibration deals: never the match's
    f_ref, _ = fold_rate(dealer, menu, base, base, a.calib, dev)
    calib = {}
    for name, opp in opps.items():
        calib[name] = fold_rate(dealer, menu, base, opp, a.calib, dev)
        print(f"calibration {name:<14} folds {calib[name][0]:.3f} of {calib[name][1]} bets (nm25's copies {f_ref:.3f})",
              flush=True)  # fmt: skip
    rng = random.Random(5)
    names = list(opps)
    out = {"f_ref": f_ref, "k": a.k, "thr": a.thr, "hands": a.hands, "opponents": {}}
    diffs, pdiffs = [], []
    for j, (name, opp) in enumerate(opps.items()):
        other = rng.choice([x for x in names if x != name])

        def sh(x):
            return a.k * (logit(calib[x][0]) - logit(f_ref)) if calib[x][1] >= a.min_bets else 0.0

        shift, pshift = sh(name), sh(other)
        per = {}
        for who, pol in (
            ("nm25", base),
            ("read", Reader(base, shift, a.thr)),
            ("placebo", Reader(base, pshift, a.thr)),
        ):
            dealer.seed = seed0 + 1000 * j  # the same cards, stacks and rule draws for all three
            torch.manual_seed(a.seed + j)
            m, lo, hi, per[who] = duplicate(dealer, menu, pol, opp, a.hands, dev, per_deal=True)
        row = {
            "fold": calib[name][0],
            "shift": round(shift, 3),
            "placebo_from": other,
            "placebo_shift": round(pshift, 3),
        }
        for who in ("read", "placebo"):
            d = per[who] - per["nm25"]
            md, sd = float(d.mean()) * 100, float(d.std()) / math.sqrt(len(d)) * 100
            row[who] = [round(md, 2), round(md - 1.96 * sd, 2), round(md + 1.96 * sd, 2)]
        diffs.append(per["read"] - per["nm25"])
        pdiffs.append(per["placebo"] - per["nm25"])
        out["opponents"][name] = row
        print(f"vs 8 x {name:<14} fold {row['fold']:.3f} shift {shift:+.2f}  read {row['read']}  "
              f"placebo ({other}) {row['placebo']}", flush=True)  # fmt: skip
        json.dump(out, open(a.out, "w"), indent=1)
    for key, ds in (("mean_read", diffs), ("mean_placebo", pdiffs)):
        d = torch.stack([torch.as_tensor(x) for x in ds]).mean(0)  # each deal, averaged over the opponents
        md, sd = float(d.mean()) * 100, float(d.std()) / math.sqrt(len(d)) * 100
        out[key] = [round(md, 2), round(md - 1.96 * sd, 2), round(md + 1.96 * sd, 2)]
    out["worst_read"] = min(r["read"][0] for r in out["opponents"].values())
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("mean_read", "mean_placebo", "worst_read")}), flush=True)


if __name__ == "__main__":
    main()
