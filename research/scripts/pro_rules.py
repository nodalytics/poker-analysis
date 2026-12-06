"""The poker pro's six preflop corrections (2026-11-30, from reviewing Kestrel's practice tables), as rules one player
can follow in play(): each rewrites that player's action probabilities in its spot, so a duplicate match (seqtest.py
match --rules ...) prices it against the network alone.

  bb_defend   heads up in the big blind against one raise to at most 2.5bb (everyone else folded): never fold
  mp_open     first in from UTG to the hijack with 88+ or AQ+: never fold (open)
  btn_steal   folded to the button: always raise, to the size nearest 2bb
  set_mine    20bb or more, a pair 55-TT, facing a raise to at most 3bb: call
  bb_no_shove the big blind with 15bb or more facing a raise: call instead of moving all in
  fold_3way   two or more players already in a raised pot before the flop: fold unless premium (JJ+, AK)
  fold_3way_pro  the same with the pro's own premiums, AA KK QQ AK (2026-12-05; the pro's model, pro_model_data.py)

Cards are rank * 4 + suit (rank 0 is a deuce, 12 an ace); a policy's `holes` [G, P, 2] are the table's hole cards.
"""

import torch

from ninemax_engine import BB

FIRED = {}  # rule -> decisions it changed or confirmed (its spot came up), for the match report
ALL = (
    "bb_defend",
    "bb_defend_min",
    "bb_defend_wide",
    "mp_open",
    "btn_steal",
    "set_mine",
    "bb_no_shove",
    "fold_3way",
    "fold_3way_pro",
)
PRO = ("bb_defend", "mp_open", "btn_steal", "set_mine", "bb_no_shove", "fold_3way_pro")  # the pro's six, as worded


def _hand(holes, g, i):
    c = holes[g, i]  # [n, 2]
    r = c // 4
    hi, lo = r.max(1).values, r.min(1).values
    return hi, lo, hi == lo, (c[:, 0] % 4) == (c[:, 1] % 4)


def _only(probs, mask, slot):
    """Rows in mask play slot (when it has probability support or is legal) instead of their mix."""
    if mask.any():
        one = torch.zeros_like(probs[mask])
        one[:, slot] = 1
        probs[mask] = one
    return probs


def _no(probs, mask, slot, to=None):
    """Rows in mask never play slot; its probability goes to slot `to` (or is spread over the others)."""
    if not mask.any():
        return probs
    p = probs[mask]
    moved = p[:, slot].clone()
    p[:, slot] = 0
    if to is not None:
        p[:, to] += moved
    s = p.sum(1, keepdim=True)
    probs[mask] = torch.where(s > 0, p / s.clamp(min=1e-12), probs[mask])
    return probs


def apply(rules, holes, T, g, i, probs, legal, menu, st=None, pol=None):
    probs = probs.clone()
    hi, lo, pair, suited = _hand(holes, g, i)
    pre = T.street[g] == 0
    bet = T.bet[g]
    first_in = pre & (T.pre_raises[g] == 0) & (bet == BB) & (i >= 2)
    live = ~T.folded[g]
    stack_bb = (T.avail[g, i] + T.contrib[g, i]).float() / BB
    raise_slots = legal[:, 2 : 2 + menu.S]
    seated = T.seated[g]
    button = (seated * torch.arange(T.P, device=g.device)[None, :]).max(1).values
    if "bb_defend" in rules:
        m = pre & (i == 1) & (T.pre_raises[g] == 1) & (live.sum(1) == 2) & (bet <= int(2.5 * BB))
        FIRED["bb_defend"] = FIRED.get("bb_defend", 0) + int(m.sum())
        probs = _no(probs, m & legal[:, 0], 0, to=1)
    for name, cap, playable in (("bb_defend_min", 2.0, None), ("bb_defend_wide", 2.5, True)):
        if name in rules:  # narrower forms: any two against a min-raise; or a playable hand up to 2.5bb
            m = pre & (i == 1) & (T.pre_raises[g] == 1) & (live.sum(1) == 2) & (bet <= int(cap * BB))
            if playable:
                m = m & ((hi >= 10) | suited | pair | (hi - lo <= 2))  # any queen or better, suited, paired, connected
            FIRED[name] = FIRED.get(name, 0) + int(m.sum())
            probs = _no(probs, m & legal[:, 0], 0, to=1)
    if "mp_open" in rules:
        strong = (pair & (hi >= 6)) | ((hi == 12) & (lo >= 10))  # 88+, AQ+
        m = first_in & (i < button - 1) & strong & raise_slots.any(1)  # UTG..HJ: before the cutoff
        FIRED["mp_open"] = FIRED.get("mp_open", 0) + int(m.sum())
        probs = _no(probs, m, 0)
    if "btn_steal" in rules:
        m = first_in & (i == button) & raise_slots.any(1)
        FIRED["btn_steal"] = FIRED.get("btn_steal", 0) + int(m.sum())
        if m.any():
            _, t = T.legal(g, i, menu)
            d = (t - 2 * BB).abs().masked_fill(~raise_slots, float("inf"))
            k = d.argmin(1)
            for kk in k[m].unique():
                probs = _only(probs, m & (k == kk), 2 + int(kk))
    if "set_mine" in rules:
        m = pre & (T.pre_raises[g] >= 1) & (bet <= 3 * BB) & pair & (hi >= 3) & (hi <= 8) & (stack_bb >= 20)
        FIRED["set_mine"] = FIRED.get("set_mine", 0) + int(m.sum())
        probs = _only(probs, m & legal[:, 1], 1)
    if "bb_no_shove" in rules:
        m = pre & (i == 1) & (T.pre_raises[g] >= 1) & (stack_bb >= 15) & legal[:, 1]
        FIRED["bb_no_shove"] = FIRED.get("bb_no_shove", 0) + int(m.sum())
        probs = _no(probs, m, menu.A - 1, to=1)
    if "call_jam" in rules:  # an adapted player against a known shover: facing an all-in before the flop, call with
        # preflop strength (equity against a random hand) of at least pol.jam_call, else fold (jammer_test.py)
        facing = pre & (T.allin[g] & live).any(1) & (bet > T.contrib[g, i]) & legal[:, 1]
        FIRED["call_jam"] = FIRED.get("call_jam", 0) + int(facing.sum())
        good = st >= pol.jam_call
        probs = _only(probs, facing & good, 1)
        probs = _only(probs, facing & ~good & legal[:, 0], 0)
    if "vs_station" in rules:  # an adapted player against a known calling station (seat pol.target_seat, still in and
        # not all in) after the flop (station_test.py): with strength of at least pol.value_t bet or raise the biggest
        # size short of all in (all in when it is the only raise); below pol.bluff_t never bet or raise (no bluffs)
        t = torch.full_like(g, int(pol.target_seat))
        on = ~pre & live.gather(1, t[:, None]).squeeze(1) & ~T.allin[g].gather(1, t[:, None]).squeeze(1)
        on = on & (i != t)
        FIRED["vs_station"] = FIRED.get("vs_station", 0) + int(on.sum())
        A = legal.shape[1]
        big = torch.where(
            raise_slots.any(1),
            (raise_slots.float() * torch.arange(1, menu.S + 1, device=g.device)).argmax(1) + 2,
            torch.full_like(g, A - 1),
        )
        can = raise_slots.any(1) | legal[:, A - 1]
        value = on & (st >= pol.value_t) & can
        for kk in big[value].unique():
            probs = _only(probs, value & (big == kk), int(kk))
        bluff = on & (st < pol.bluff_t)
        if bluff.any():  # the bets and raises go to the other moves in proportion; to check or call if they were all
            p = probs[bluff]
            p[:, 2:] = 0
            tot = p.sum(1, keepdim=True)
            p[:, 1] += (tot.squeeze(1) == 0).float()
            probs[bluff] = p / p.sum(1, keepdim=True)
    if "count_open" in rules:  # measure only (2026-12-02): after the flop with no bet yet on the street, the chances
        # and the probability of betting (Kestrel's bluffer read, play_rules.hpp open_bet_rate, on this network)
        m = ~pre & ~(bet > T.contrib[g, i])
        FIRED["open_n"] = FIRED.get("open_n", 0) + int(m.sum())
        FIRED["open_b"] = FIRED.get("open_b", 0.0) + float(probs[m, 2:].sum())
    if "vs_bluffer" in rules:  # an adapted player against a known over-bluffer (seat pol.target_seat) after the flop
        # (bluffer_test.py): facing a bet or raise whose last aggressor is that player, with strength of at least
        # pol.call_t, call instead of folding (the fold's share goes to the call)
        t = torch.full_like(g, int(pol.target_seat))
        m = ~pre & (T.aggressor[g] == t) & (i != t) & (bet > T.contrib[g, i]) & legal[:, 1]
        FIRED["vs_bluffer"] = FIRED.get("vs_bluffer", 0) + int(m.sum())
        probs = _no(probs, m & (st >= pol.call_t), 0, to=1)
    for name, top in (("fold_3way", 9), ("fold_3way_pro", 10)):  # JJ+ / the pro's QQ+, and AK
        if name in rules:
            others_in = (live & (T.contrib[g] == bet[:, None])).sum(1) - (T.contrib[g, i] == bet).long()
            premium = (pair & (hi >= top)) | ((hi == 12) & (lo == 11))
            m = pre & (T.pre_raises[g] >= 1) & (others_in >= 2) & ~premium & legal[:, 0]
            FIRED[name] = FIRED.get(name, 0) + int(m.sum())
            probs = _only(probs, m, 0)
    mined = [r for r in rules if isinstance(r, dict)]
    if mined:  # rules found by rule_mine.py, kept as data (mined_rules.py), after the named ones
        import mined_rules

        probs = mined_rules.apply(mined, holes, T, g, i, probs, legal, st)
    return probs
