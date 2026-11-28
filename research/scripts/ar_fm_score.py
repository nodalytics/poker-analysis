"""Autoresearch loop A's fixed score (docs/2026-11-28-autoresearch.md): out of the agent's reach, like
autoresearch's prepare.py. One JSON line for a model trained by fm_train.py on the players' sequences:

  action_bits    the focus players' bits an action on the held-out sequences (lower is better): the score
  token_bits     bits a token on the same tokens
  history_gain   own minus random at 20 earlier hands (fm_paired), negative is better, with its standard error

--confirm scores the confirmation part instead (the second fifth of the first shard, never scored in the loop).

Usage (lab): PYTHONPATH=scripts python scripts/ar_fm_score.py ~/scratch/fm/players MODEL_DIR [--confirm]
"""

import argparse
import json
import os

import numpy as np
import torch

from fm_paired import load_model, paired
from fm_train import score
from poker_tokens import ID, VOCAB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("model_dir")
    ap.add_argument("--val-tokens", type=int, default=4_000_000)
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args()
    model, g = load_model(a.model_dir)
    arr = np.load(os.path.join(a.data, "players_000.npy"), mmap_mode="r")
    n = min(a.val_tokens, len(arr) // 5)
    if a.confirm:  # the next n tokens, from the first sequence start after n
        sep = np.nonzero(np.asarray(arr[n : 2 * n + 100_000]) == ID["SEP"])[0]
        seq = np.asarray(arr[n + sep[0] + 1 : 2 * n])
    else:
        seq = np.asarray(arr[:n])
    tab = np.ones((len(VOCAB), 4, len(VOCAB)))  # no count model: its bits are not part of the score
    with torch.no_grad():
        r = score(model, seq, tab, "cuda", g["ctx"])
    focus_n = sum(v for k, v in r.items() if k.startswith("focus_n_"))
    focus_bits = sum(r[k.replace("_n_", "_bits_")] * v for k, v in r.items() if k.startswith("focus_n_"))
    p = paired(model, g, seq, [20])["L20"]
    out = {"model_dir": a.model_dir, "part": "confirm" if a.confirm else "held_out",
           "action_bits": focus_bits / max(focus_n, 1), "actions": focus_n, "token_bits": r["bits_a_token"],
           "history_gain": p["own_minus_random"], "arch": g["arch"],
           "parameters": sum(x.numel() for x in model.parameters())}  # fmt: skip
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
