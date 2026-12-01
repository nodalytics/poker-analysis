#pragma once
// Rules on top of a 9-max network's move probabilities, for Kestrel's own moves (its bots and its advice). Each was
// measured in research/ before it was added (research/scripts/pro_rules.py and seqtest.py, 2026-12-01; the results
// are in research/docs/2026-11-23-review-and-plan.md, "The pro's corrections"):
//   purify     never play a move the network gives less than kPurify: the network's rare moves are noise, and
//              drawing one (a 1% fold of AQ under the gun) cost +0.58 and +0.54 bb/100 on two sets of fresh deals
//   fold_3way  before the flop, facing a raise with two or more players already in: fold unless JJ+ or AK
//              (+0.26 and +0.16 bb/100; with purify +0.83)
// Five other corrections were measured and not added (big blind defence, three forms; button steals of any two
// cards; set-mining 55-TT; calling instead of shoving from the big blind; opening AQ/88 early): see the doc.
#include <vector>

#include "kestrel/table.hpp"

namespace kestrel {

constexpr double kPurify = 0.05;

// p: the move probabilities of seat `me` at T (indexed by the menu's slots; 0 fold, 1 call or check). hole: its two
// cards (rank * 4 + suit). Rewrites p in place; the result still sums to 1 over legal moves.
void apply_play_rules(const Table& T, int me, int hole0, int hole1, std::vector<float>& p);

}  // namespace kestrel
