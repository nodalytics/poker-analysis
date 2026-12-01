#include "kestrel/play_rules.hpp"

#include <algorithm>

namespace kestrel {

void apply_play_rules(const Table& T, int me, int hole0, int hole1, std::vector<float>& p) {
    // purify: drop moves under kPurify and renormalise (unless that would drop every move)
    double kept = 0;
    for (float x : p) kept += x >= kPurify ? x : 0.0;
    if (kept > 0)
        for (float& x : p) x = x >= kPurify ? float(x / kept) : 0.0f;
    // fold_3way: a raised pot before the flop that two or more others are already in (the raiser and a caller, or
    // more): fold unless premium. Only when folding is legal (there is something to call).
    if (T.street() != 0 || T.pre_raises < 1 || T.bet <= T.contrib[me]) return;
    int others = 0;
    for (int j = 0; j < int(T.folded.size()); ++j)
        if (j != me && T.seated[j] && !T.folded[j] && T.contrib[j] == T.bet) ++others;
    if (others < 2) return;
    const int hi = std::max(hole0, hole1) >> 2, lo = std::min(hole0, hole1) >> 2;
    const bool premium = (hi == lo && hi >= 9) || (hi == 12 && lo == 11);  // JJ+, AK
    if (premium) return;
    std::fill(p.begin(), p.end(), 0.0f);
    p[0] = 1.0f;
}

}  // namespace kestrel
