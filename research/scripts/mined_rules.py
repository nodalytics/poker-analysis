"""Mined play rules (2026-12-06): rules found by rule_mine.py, kept as data so any model can play by them.

A rule is a dict: {"id", "when": [[descriptor, op, value], ...], "do": move, "mode": "only" | "never", ...provenance}.
"when" is a conjunction over the decision's descriptors (FEATURES, computed by describe); op is "<=", ">" or "==".
"only" plays the move whenever it is legal; "never" removes it and spreads its probability over the other moves in
proportion; "mix" (with "w") moves a share w of the probability onto the move (a planted leak for rule_mine.py's
positive control). Moves are classes (MOVES), mapped onto each menu's slots by slots().

A policy plays by mined rules when its `rules` tuple holds them (pro_rules.apply hands the dicts here), so seqtest,
ninemax_selfplay.duplicate, pro_league.py, pipeline_opponents.py and training (--play-rules) all take them;
parse() reads a rule spec: names, and JSON files of mined rules, comma-separated.

Descriptors use pro_rules' conventions: the button is the last seated seat, a stack is its size at the start of the
hand in big blinds, cards are rank * 4 + suit (rank 0 a deuce, 12 an ace), strength is the hand-strength input.
"""

import json

import torch

import pro_rules
from ninemax_engine import BB

FEATURES = (
    "street",  # 0 preflop .. 3 river
    "blind",  # 1 small blind, 2 big blind, 0 neither
    "to_button",  # seats from the button (0 the button, 1 the cutoff, ...); -1 in the blinds
    "stack_bb",  # stack at the start of the hand
    "to_call_bb",  # chips to call
    "pot_bb",  # the pot now, the ante included
    "odds",  # to call / (pot + to call)
    "spr",  # chips behind / pot
    "raises",  # raises on this street
    "pre_raises",  # complete raises before the flop (1 opened, 2 a 3-bet pot)
    "live",  # players still in the hand
    "others_in",  # other players who have put in the current bet
    "first_in",  # before the flop, unraised, from UTG to the button
    "facing_allin",  # a live player is all in and there is a bet to call
    "aggressor_me",  # this player made the last bet or raise
    "hi",  # the higher hole card's rank
    "lo",  # the lower one's
    "pair",
    "suited",
    "gap",  # hi - lo
    "strength",  # the hand-strength input (0..1)
)
IDX = {f: k for k, f in enumerate(FEATURES)}
MOVES = ("fold", "call", "raise_min", "raise_max", "allin")


def describe(T, g, i, holes, st):
    """[n, len(FEATURES)] floats: the decisions (tables g, actors i) as the rules see them."""
    hi, lo, pair, suited = pro_rules._hand(holes, g, i)
    bet, mine = T.bet[g], T.contrib[g, i]
    to_call = (bet - mine).clamp(min=0).float()
    pot = (T.contrib[g].sum(1) + T.dead[g]).float()
    live = ~T.folded[g]
    button = (T.seated[g] * torch.arange(T.P, device=g.device)[None, :]).max(1).values
    blind = torch.where(i == 0, 1, torch.where(i == 1, 2, 0))
    pre = T.street[g] == 0
    cols = (
        T.street[g],
        blind,
        torch.where(i >= 2, button - i, torch.full_like(i, -1)),
        (T.avail[g, i] + mine).float() / BB,
        to_call / BB,
        pot / BB,
        to_call / (pot + to_call).clamp(min=1),
        T.avail[g, i].float() / pot.clamp(min=1),
        T.raises[g],
        T.pre_raises[g],
        live.sum(1),
        (live & (T.contrib[g] == bet[:, None])).sum(1) - (mine == bet).long(),
        pre & (T.pre_raises[g] == 0) & (bet == BB) & (i >= 2),
        (T.allin[g] & live).any(1) & (to_call > 0),
        T.aggressor[g] == i,
        hi,
        lo,
        pair,
        suited,
        hi - lo,
        st if st is not None else torch.zeros_like(to_call),
    )
    return torch.stack([c.float() for c in cols], 1)


def slots(legal):
    """[n, len(MOVES)] the menu slot of each move class, -1 where it is not legal. Slots: 0 fold, 1 check or call,
    2 .. A-2 the bet and raise sizes, A-1 all in."""
    n, A = legal.shape
    r = legal[:, 2 : A - 1]
    S = r.shape[1]
    anyr = r.any(1)
    none = torch.full((n,), -1, dtype=torch.long, device=legal.device)
    rmin = torch.where(anyr, r.float().argmax(1) + 2, none)
    rmax = torch.where(anyr, S - 1 - r.flip(1).float().argmax(1) + 2, none)
    return torch.stack(
        (
            torch.where(legal[:, 0], 0, none),
            torch.where(legal[:, 1], 1, none),
            rmin,
            rmax,
            torch.where(legal[:, A - 1], A - 1, none),
        ),
        1,
    )


def where(rule, X):
    m = torch.ones(len(X), dtype=torch.bool, device=X.device)
    for f, op, v in rule["when"]:
        c = X[:, IDX[f]]
        m = m & ((c <= v) if op == "<=" else (c > v) if op == ">" else (c == v))
    return m


def apply(rules, holes, T, g, i, probs, legal, st=None):
    """probs with the mined rules applied in order (each counted in pro_rules.FIRED by id when its spot comes up)."""
    X = describe(T, g, i, holes, st)
    sl = slots(legal)
    probs = probs.clone()
    for r in rules:
        m = where(r, X)
        pro_rules.FIRED[r["id"]] = pro_rules.FIRED.get(r["id"], 0) + int(m.sum())
        s = sl[:, MOVES.index(r["do"])]
        ok = m & (s >= 0)
        if not ok.any():
            continue
        if r["mode"] in ("only", "mix"):
            one = torch.zeros_like(probs[ok])
            one.scatter_(1, s[ok][:, None], 1.0)
            w = 1.0 if r["mode"] == "only" else float(r["w"])
            probs[ok] = (1 - w) * probs[ok] + w * one
        else:
            p = probs[ok].scatter(1, s[ok][:, None], 0.0)
            tot = p.sum(1, keepdim=True)
            probs[ok] = torch.where(tot > 0, p / tot.clamp(min=1e-12), probs[ok])
    return probs


def parse(spec):
    """A rule spec, comma-separated: pro_rules names (PRO: the pro's six), and JSON files of mined rules ({"rules":
    [...]}, or a list)."""
    out = []
    for x in (s.strip() for s in (spec or "").split(",")):
        if not x:
            continue
        if x == "PRO":
            out += list(pro_rules.PRO)
        elif x.endswith(".json"):
            d = json.load(open(x))
            out += d["rules"] if isinstance(d, dict) else d
        else:
            out.append(x)
    return tuple(out)


def text(rule):
    """A rule as one readable line."""
    cond = " and ".join(f"{f} {op} {v:g}" for f, op, v in rule["when"]) or "always"
    return f"{rule['mode']} {rule['do']} when {cond}"
