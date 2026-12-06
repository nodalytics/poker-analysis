import json, sys, torch, mined_rules
from argparse import Namespace
from ninemax_eval import load, setup
from ninemax_selfplay import duplicate
a = Namespace(players=9, menu="mtt", abs="blueprint/out", lib="blueprint/libbp7.so", seed=5)
dealer, menu, B = setup(a, "cuda")
net, _ = load("blueprint/nm51pro", B, "cuda")
net.rules, net.purify = mined_rules.parse("PRO"), 0.05
leak = __import__("copy").copy(net); leak.rules = mined_rules.parse("PRO," + sys.argv[1])
out = {}
for opp in ("self", "tag", "reg", "station", "maniac"):
    v = net if opp == "self" else opp
    res = {}
    for who, pol in (("leak", leak), ("clean", net)):
        dealer.seed = 777; torch.manual_seed(3)
        *_, res[who] = duplicate(dealer, menu, pol, v, 10000, "cuda", per_deal=True)
    d = res["leak"] - res["clean"]
    out[opp] = [round(float(d.mean()) * 100, 2), round(float(d.std()) / len(d) ** 0.5 * 196, 2)]
out["mean"] = round(sum(x[0] for x in out.values()) / len(out), 2)
print(json.dumps(out)); json.dump(out, open(sys.argv[2], "w"))
