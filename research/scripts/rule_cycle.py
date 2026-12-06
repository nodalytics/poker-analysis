"""The rule cycle (2026-12-06): a model family mines rules, trains with them on, and keeps the stronger model, in rounds.

Each round, from the cycle's champion (state file, resumable at any step):
  1. collect and mine   rule_mine.py collect + mine on the champion playing by the family's rules and every rule
                        accepted so far, against the field (copies of itself, the rule players, the human-fitted styles)
  2. test               rule_mine.py test: candidates must win by duplicate deals on two seeds with no opponent
                        significantly worse; the accepted ones are appended to the family's rule file (--rules-file)
  3. train              only when step 2 accepted a new rule (otherwise the cycle has converged and stops): a new
                        generation from the champion, playing by the family's rules and a frozen copy of the rule file
                        in its own games (ninemax_selfplay --play-rules; the moves rules choose get no gradient), with
                        the champion's settings, --train-minutes long. Waits first for --after (a file and a text in
                        it), so the cycle queues behind other GPU work.
  4. evaluate           the new generation against the champion, both playing by the same rules: pro_league pairs
                        (new vs 8 x champion, --league-hands), the field (pipeline_opponents, human styles and rule
                        players) and the family's gate (model_pipeline.py gate --recipe)
  5. promote            the new generation becomes the cycle's champion if, as registered in
                        results/prereg/2026-12-06-rule-cycle.json: pairs mean > 0 with the lower end of its 95% interval
                        above -0.5 bb/100; the field's mean difference >= 0 and no opponent significantly worse
                        (Holm); the gate passes. Otherwise the champion stays. Nothing is released by the cycle.

Usage (lab, from research):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONPATH=scripts .venv-gpu/bin/python scripts/rule_cycle.py \\
      --champion blueprint/nm51pro --rules-file results/rules/mined_pro.json --family-rules PRO \\
      --recipe pipeline/recipes/mtt9-nm51-pro.yaml --rounds 3 --after results/pro_model/nm51pro2/status:DONE
"""

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

PY = sys.executable


def run(cmd, log):
    print(time.strftime("%H:%M"), " ".join(cmd), flush=True)
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode not in (0, 1):  # the gate exits 1 when a model fails it: a verdict, not a crash
        sys.exit(f"failed ({r.returncode}): {' '.join(cmd)}; see {log}")
    return r.returncode


def wait(after):
    if not after:
        return
    path, text = after.rsplit(":", 1)
    while not (os.path.exists(path) and text in open(path).read()):
        time.sleep(60)


def next_name(champion):
    base = re.match(r"(nm\d+)", os.path.basename(champion.rstrip("/"))).group(1)
    k = 2
    while os.path.exists(f"blueprint/{base}pro{k}"):
        k += 1
    return f"{base}pro{k}"


def train_args(champion, name, rules, a):
    c = json.load(open(os.path.join(champion, "config.json")))
    c.update({"init": os.path.join(champion, "checkpoint.pt"), "minutes": float(a.train_minutes), "play_rules": rules})
    if a.distill:
        c.update({"distill": a.distill, "distill_weight": a.distill_weight})
    out = [f"blueprint/{name}"]
    for k, v in c.items():
        if k in ("nfeat", "actions", "buckets", "nbase", "out") or v is None:
            continue
        f = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            out += [f] if v else []
        else:
            out += [f, str(v)]
    return out


def promote(d):
    """The registered decision: pairs, field and gate."""
    pm, plo, _ = d["pairs"]
    field = d["field"]
    diffs = [r["difference"] for r in field.values()]
    lows = sorted(
        (0.5 * math.erfc((-(r["difference"]) / max((r["difference_ci"][1] - r["difference_ci"][0]) / 3.92, 1e-9))
                         / math.sqrt(2)), n)
        for n, r in field.items()
    )  # fmt: skip
    worse = []  # Holm, one-sided: is the new generation significantly worse against this opponent
    for k, (p, n) in enumerate(lows):
        if p > 0.05 / (len(lows) - k):
            break
        worse.append(n)
    ok = pm > 0 and plo > -0.5 and sum(diffs) / len(diffs) >= 0 and not worse and d["gate"]
    return ok, worse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", required=True)
    ap.add_argument("--rules-file", required=True, help="the family's accepted mined rules (grows each round)")
    ap.add_argument("--family-rules", default="PRO")
    ap.add_argument("--recipe", required=True, help="the family's gate recipe")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--state", default="results/rules/cycle_state.json")
    ap.add_argument("--after", default="", help="FILE:TEXT: train only once FILE contains TEXT")
    ap.add_argument("--hands", type=int, default=2_000_000, help="hands collected for mining")
    ap.add_argument("--min-leaf", type=int, default=5000)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--test-hands", type=int, default=20000)
    ap.add_argument("--train-minutes", type=float, default=360)
    ap.add_argument("--distill", default="results/pro_model/data")
    ap.add_argument("--distill-weight", type=float, default=2.0)
    ap.add_argument("--league-hands", type=int, default=40000)
    ap.add_argument("--field-hands", type=int, default=20000)
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--no-gate", action="store_true", help="testing the cycle only: skip the gate (counted as failed)")
    a = ap.parse_args()
    st = json.load(open(a.state)) if os.path.exists(a.state) else {"champion": a.champion, "round": 1, "step": "mine",
                                                                   "history": []}  # fmt: skip

    def save():
        os.makedirs(os.path.dirname(a.state) or ".", exist_ok=True)
        json.dump(st, open(a.state, "w"), indent=1)

    os.makedirs("results/rules/mine", exist_ok=True)
    if not os.path.exists(a.rules_file):
        json.dump({"rules": []}, open(a.rules_file, "w"), indent=1)
    while st["round"] <= a.rounds:
        r, champ = st["round"], st["champion"]
        cn = os.path.basename(champ.rstrip("/"))
        tag = f"results/rules/mine/{cn}_r{r}"
        spec = f"{a.family_rules},{a.rules_file}"
        if st["step"] == "mine":
            st["rules_before"] = len(json.load(open(a.rules_file))["rules"])
            run([PY, "scripts/rule_mine.py", "collect", champ, f"{tag}.pt", "--rules", spec, "--hands", str(a.hands),
                 "--seed", str(r)], f"{tag}_collect.log")  # fmt: skip
            run([PY, "scripts/rule_mine.py", "mine", f"{tag}.pt", f"{tag}_cand.json", "--min-leaf", str(a.min_leaf)],
                f"{tag}_mine.log")  # fmt: skip
            st["step"] = "test"
            save()
        if st["step"] == "test":
            run([PY, "scripts/rule_mine.py", "test", champ, f"{tag}_cand.json", a.rules_file, "--rules", spec,
                 "--top", str(a.top), "--hands", str(a.test_hands), "--seeds", f"{100 * r + 1},{100 * r + 2}",
                 "--report", f"{tag}_test.json"], f"{tag}_test.log")  # fmt: skip
            os.remove(f"{tag}.pt")  # the decisions are large; the candidates and the test keep the evidence
            new = len(json.load(open(a.rules_file))["rules"]) - st["rules_before"]
            st["history"].append({"round": r, "champion": champ, "new_rules": new})
            if new == 0:
                st["step"], st["stopped"] = "done", f"round {r}: no rule passed the test; the cycle has converged"
                save()
                print(st["stopped"])
                return
            st["step"] = "train"
            save()
        if st["step"] == "train":
            wait(a.after)
            name = st.get("training") or next_name(champ)
            frozen = f"results/rules/{name}_rules.json"
            if not os.path.exists(frozen):
                shutil.copy(a.rules_file, frozen)  # this generation's rules, fixed for its training and evaluation
            st["training"], st["frozen"] = name, frozen
            save()
            args = train_args(champ, name, f"{a.family_rules},{frozen}", a)
            open(f"{tag}_train_args.txt", "w").write(" ".join(shlex.quote(x) for x in args))
            if not os.path.exists(f"blueprint/{name}/checkpoint.pt") or not os.path.exists(f"{tag}_train.done"):
                run([PY, "scripts/ninemax_selfplay.py", *args], f"{tag}_train.log")
                open(f"{tag}_train.done", "w").write(time.strftime("%Y-%m-%d %H:%M"))
            st["step"] = "evaluate"
            save()
        if st["step"] == "evaluate":
            name, frozen = st["training"], st["frozen"]
            spec_f = f"{a.family_rules},{frozen}"
            run([PY, "scripts/pro_league.py", f"blueprint/{name}", champ, "--modes", "pairs", "--rules", spec_f,
                 "--hands", str(a.league_hands), "--out", f"{tag}_league.json"], f"{tag}_league.log")  # fmt: skip
            run([PY, "scripts/pipeline_opponents.py", f"blueprint/{name}", "--baseline", champ, "--against",
                 "reg,tag,maniac,station", "--human", "results/human_styles/styles.json", "--hands",
                 str(a.field_hands), "--run-rules", spec_f, "--base-rules", spec_f, "--run-purify", "0.05",
                 "--base-purify", "0.05", "--out", f"{tag}_field.json"], f"{tag}_field.log")  # fmt: skip
            g = 1 if a.no_gate else run([PY, "scripts/model_pipeline.py", "gate", f"blueprint/{name}", "--recipe",
                                         a.recipe, "--gpu", a.gpu, "--kestrel", os.path.expanduser("~/scratch/kgate")],
                                        f"{tag}_gate.log")  # fmt: skip
            lg = json.load(open(f"{tag}_league.json"))["pairs"][f"{name} vs {cn}"]
            d = {"pairs": lg, "field": json.load(open(f"{tag}_field.json")), "gate": g == 0}
            ok, worse = promote(d)
            st["history"][-1].update({"trained": name, "rules": frozen, "pairs": lg, "gate": g == 0,
                                      "field_worse": worse, "promoted": ok})  # fmt: skip
            if ok:
                st["champion"] = f"blueprint/{name}"
            print(f"round {r}: {name} {'promoted' if ok else 'not promoted'}; pairs {lg}, worse {worse}, gate {g == 0}")
            st.update({"round": r + 1, "step": "mine", "training": None})
            save()
    st["step"] = "done"
    save()


if __name__ == "__main__":
    main()
