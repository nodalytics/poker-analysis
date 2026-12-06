"""The pro's model, step 1 (2026-12-05): distillation targets for the pro's six preflop rules (pro_rules.PRO).

A network plays itself with every seat following the pro's rules, and every decision a rule changed is kept: the
network's inputs at that moment and the rules' move as the target ("pnet", with q = 0, so the trainer's distillation
target is exactly the rules' move). ninemax_selfplay.py --distill on these shards then teaches a fine-tuned network
the pro's preflop itself, while its ordinary self-play adapts the rest of its game to those ranges (the rules are not
enforced in its own rollouts, so its policy gradient stays on-policy).

Also reports how often each rule's spot came up and how many decisions it changed, per 1,000 deals.

--measure (no shards): how far a network already plays the rules by itself. For each rule alone, the probability the
rule had to move in its spots ("moved"), so compliance = 1 - moved / spots. nm51 is the baseline; the pro's model
should be near 100%.

Usage (lab, from research):
  PYTHONPATH=scripts .venv-gpu/bin/python scripts/pro_model_data.py blueprint/nm51 results/pro_model/data \\
      [--decisions 400000] [--batch 20000] [--seed 1]
"""

import argparse
import json
import os

import torch

import pro_rules
from ninemax_engine import Menu, run_dealer
from ninemax_eval import load
from ninemax_selfplay import FEAT, board_of, context, play
from seqtest import run_lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--decisions", type=int, default=400000, help="rule-changed decisions to collect")
    ap.add_argument("--batch", type=int, default=20000, help="deals per batch")
    ap.add_argument("--shard", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rules", default=",".join(pro_rules.PRO))
    ap.add_argument("--measure", type=int, default=0, help="deals per rule: report compliance, save nothing")
    a = ap.parse_args()
    if a.measure:
        return measure(a)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    dealer = run_dealer(a.run, run_lib(a.run), None, 9, 0, dev, a.seed, "/tmp/pro_model_data")
    net, _ = load(a.run, dealer.B, dev)
    menu = Menu(json.load(open(os.path.join(a.run, "config.json"))).get("menu", "medium"), dev)
    net.rules = tuple(r for r in a.rules.split(",") if r)
    rows, n, shard, deals = [], 0, 0, 0

    def flush():
        nonlocal rows, shard
        if not rows:
            return
        cat = {k: torch.cat([r[k] for r in rows]).cpu() for k in rows[0] if k != "moved"}
        torch.save(cat, os.path.join(a.out, f"shard_{a.seed}_{shard:03d}.pt"))
        shard, rows = shard + 1, []

    with torch.no_grad():
        while n < a.decisions:
            bk, rk, cd = dealer.deal(a.batch, cards=True)
            board = board_of(cd, dealer.P, dev) if FEAT["texture"] else None
            net.holes = torch.as_tensor(cd[:, : 2 * dealer.P], device=dev).view(-1, dealer.P, 2)
            net.rule_rec = []
            play(dealer, menu, [net] * dealer.P, bk, rk, dev=dev, ctx=context(a.batch, dealer.P, dev), board=board)
            got = net.rule_rec
            net.rule_rec = None
            deals += a.batch
            rows += got
            n += sum(len(r["q"]) for r in got)
            if sum(len(r["q"]) for r in rows) >= a.shard:
                flush()
            print(f"{deals} deals, {n} rule-changed decisions", flush=True)
    flush()
    spots = {k: round(v * 1000 / deals, 1) for k, v in pro_rules.FIRED.items()}
    rep = {"run": a.run, "rules": list(net.rules), "deals": deals, "decisions": n,
           "changed_per_1000_deals": round(n * 1000 / deals, 1), "spots_per_1000_deals": spots}  # fmt: skip
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print(json.dumps(rep), flush=True)


def measure(a):
    dev = "cuda"
    dealer = run_dealer(a.run, run_lib(a.run), None, 9, 0, dev, a.seed, "/tmp/pro_model_data")
    net, _ = load(a.run, dealer.B, dev)
    menu = Menu(json.load(open(os.path.join(a.run, "config.json"))).get("menu", "medium"), dev)
    rep = {"run": a.run, "deals_per_rule": a.measure, "rules": {}}
    with torch.no_grad():
        for rule in a.rules.split(","):
            net.rules, moved, deals = (rule,), 0.0, 0
            pro_rules.FIRED.clear()
            while deals < a.measure:
                bk, rk, cd = dealer.deal(a.batch, cards=True)
                board = board_of(cd, dealer.P, dev) if FEAT["texture"] else None
                net.holes = torch.as_tensor(cd[:, : 2 * dealer.P], device=dev).view(-1, dealer.P, 2)
                net.rule_rec = []
                play(dealer, menu, [net] * dealer.P, bk, rk, dev=dev, ctx=context(a.batch, dealer.P, dev), board=board)
                moved += sum(float(r["moved"].sum()) for r in net.rule_rec)
                net.rule_rec, deals = None, deals + a.batch
            spots = pro_rules.FIRED.get(rule, 0)
            rep["rules"][rule] = {"spots": spots, "compliance": round(1 - moved / max(1, spots), 4)}
            print(rule, rep["rules"][rule], flush=True)
    json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
