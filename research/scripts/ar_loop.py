"""Autoresearch loop A's driver (docs/2026-11-28-autoresearch.md): try proposals for the opponent model's training,
one at a time, keep only clear wins.

A proposal (one JSON object per line of the queue file):
  {"id": "lr-up", "why": "one sentence", "args": {"lr": 4.5e-4}, "replace": [["old text", "new text"], ...]}
args override fm_train.py's options; replace edits a copy of fm_train.py (each old text must occur exactly once). The
scorer (ar_fm_score.py), fm_paired.py and the data are never edited. Every proposal starts from the best so far
(best.json: its args and the replacements kept before it, in order).

For each proposal: train for --minutes on the GPU from the best's settings plus the proposal, score it on the
held-out sequences (bits an action of the focus players). Kept if the score is below the best's by more than 2 sigma
(sigma: the score's spread between seeds of one setting, measured as 0.0008 on 2026-11-28), and again with a second
training seed; a first win the second seed does not repeat is "lucky". A kept proposal becomes the best (its score:
the mean of the two seeds). Every attempt is a row of results.tsv; the confirmation part's scores (data the loop never
chooses by) go to confirm.tsv. Only the best's model is kept on disk.

Usage (lab):
  ~/scratch/fmenv/.venv/bin/python scripts/ar_loop.py --queue Q.jsonl --state DIR [--minutes 15]
"""

import argparse
import json
import os
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = ["--mix", "players:0.5,control:0.5", "--ctx", "2048", "--batch", "16", "--val-tokens", "4000000",
          "--d", "512", "--layers", "13", "--heads", "8"]  # fmt: skip
# the best on 2026-11-28 (docs/2026-11-27-poker-foundation-model.md, "A better hybrid: Mamba-2"): two seeds
START = {"args": {"arch": "hybrid", "attn-every": 4, "mamba": 2, "d-state": 64}, "replace": [],
         "score": (1.3152322854845682 + 1.3142860590408263) / 2, "id": "m2_s64", "history": ["m2_s64"]}  # fmt: skip
SIGMA = 0.0008


def arg_list(args):
    out = []
    for k, v in args.items():
        if v is True:
            out.append(f"--{k}")
        elif v not in (False, None):
            out += [f"--{k}", str(v)]
    return out


def merged(best, prop):
    """The common options, the best's, then the proposal's (later wins)."""
    a = dict(zip(COMMON[::2], COMMON[1::2]))
    a = {k.lstrip("-"): v for k, v in a.items()}
    a.update(best["args"])
    a.update(prop.get("args", {}))
    return a


def scripts_for(state, prop, replaces):
    """A scripts folder with fm_train.py edited by the replacements (the best's, then the proposal's), or HERE."""
    if not replaces:
        return HERE
    d = os.path.join(state, "work", prop["id"], "scripts")
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(HERE, d, ignore=shutil.ignore_patterns("__pycache__"))
    p = os.path.join(d, "fm_train.py")
    s = open(p).read()
    for old, new in replaces:
        if s.count(old) != 1:
            raise ValueError(f"a replacement's text occurs {s.count(old)} times in fm_train.py: {old[:60]!r}")
        s = s.replace(old, new)
    open(p, "w").write(s)
    return d


def train_and_score(py, data, out, scripts, args, minutes, seed, env):
    a = dict(args, seed=seed)
    cmd = [py, os.path.join(scripts, "fm_train.py"), data, out, "--minutes", str(minutes), *arg_list(a)]
    with open(out + ".out", "w") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0:
        return None, None
    score = os.path.join(HERE, "ar_fm_score.py")  # the fixed scorer, never the proposal's copy
    res = {}
    for part, extra in (("held_out", []), ("confirm", ["--confirm"])):
        o = subprocess.run([py, score, data, out, *extra], capture_output=True, text=True, env=env)
        if o.returncode != 0:
            return None, None
        res[part] = json.loads(o.stdout.strip().splitlines()[-1])
    return res["held_out"], res["confirm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--data", default=os.path.expanduser("~/scratch/fm/players"))
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES with PCI order: 0 is the 3090 (never the 4090)")
    ap.add_argument("--py", default=os.path.expanduser("~/scratch/fmenv/.venv/bin/python"))
    a = ap.parse_args()
    os.makedirs(a.state, exist_ok=True)
    bp = os.path.join(a.state, "best.json")
    best = json.load(open(bp)) if os.path.exists(bp) else dict(START)
    rt, ct = os.path.join(a.state, "results.tsv"), os.path.join(a.state, "confirm.tsv")
    if not os.path.exists(rt):
        open(rt, "w").write("time\tid\tchange\tscore\tsecond_seed\tbest_before\tbar\tstatus\tminutes\n")
        open(ct, "w").write("id\tseed\tconfirm_action_bits\thistory_gain\n")
    done = {line.split("\t")[1] for line in open(rt).read().splitlines()[1:]}
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": a.gpu, "PYTHONPATH": HERE,
           "OMP_NUM_THREADS": "4"}  # fmt: skip
    for line in open(a.queue):
        if not line.strip():
            continue
        prop = json.loads(line)
        if prop["id"] in done:
            continue
        t0 = time.time()
        bar = best["score"] - 2 * SIGMA
        args = merged(best, prop)
        replaces = best["replace"] + prop.get("replace", [])
        row = {"score": "", "second": "", "status": ""}
        try:
            scripts = scripts_for(a.state, prop, replaces)
        except ValueError as e:
            row["status"] = f"bad replacement: {e}"
            scripts = None
        outs = []
        if scripts:
            for seed in (1, 2):
                out = os.path.join(a.state, "models", f"{prop['id']}_s{seed}")
                os.makedirs(os.path.dirname(out), exist_ok=True)
                held, conf = train_and_score(a.py, a.data, out, scripts, args, a.minutes, seed, env)
                outs.append(out)
                if held is None:
                    row["status"] = "crashed"
                    break
                row["score" if seed == 1 else "second"] = f"{held['action_bits']:.4f}"
                with open(ct, "a") as f:
                    f.write(f"{prop['id']}\t{seed}\t{conf['action_bits']:.4f}\t{held['history_gain'][0]:.4f}\n")
                if held["action_bits"] >= bar:
                    row["status"] = "reset" if seed == 1 else "lucky"
                    break
            else:
                row["status"] = "kept"
                s1, s2 = float(row["score"]), float(row["second"])
                best = {"args": {**best["args"], **prop.get("args", {})}, "replace": replaces, "score": (s1 + s2) / 2,
                        "id": prop["id"], "history": best.get("history", []) + [prop["id"]]}  # fmt: skip
                json.dump(best, open(bp, "w"), indent=1)
        with open(rt, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M')}\t{prop['id']}\t{prop.get('why', '')}\t{row['score']}\t"
                    f"{row['second']}\t{bar + 2 * SIGMA:.4f}\t{bar:.4f}\t{row['status']}\t"
                    f"{(time.time() - t0) / 60:.0f}\n")  # fmt: skip
        for out in outs:  # only the best's models stay (the disk is shared)
            if row["status"] != "kept":
                shutil.rmtree(out, ignore_errors=True)
        print(f"{prop['id']}: {row['status']} ({row['score']} / {row['second']}, bar {bar:.4f})", flush=True)


if __name__ == "__main__":
    main()
