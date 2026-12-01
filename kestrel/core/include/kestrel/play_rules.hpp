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

// Reading an over-shover (2026-12-01, research/scripts/jammer_test.py): a player who moves all in before the flop
// with their top X% of hands, against eight nm51s. nm51 as it is takes 79, 20 and 9 bb/100 from X = 100, 50 and 30%;
// calling with pre-flop strength (equity against a random hand) of at least 0.50 / 0.55 / 0.55 takes 247, 74 and 28.
// At X = 15% the gain is small and a wrong threshold costs up to 30, so below 25% Kestrel does not adapt. Normal
// players shove in about 7.5% of the hands they act in (the bots at the practice tables; the highest of them 17.5%).
constexpr double kShovePrior = 0.075, kShovePriorHands = 30;  // the rate is shrunk towards 7.5% as if seen 30 hands
constexpr int kShoveMinHands = 15;

// a player's estimated pre-flop shove rate from the hands they acted in and shoved in, or -1 with too few hands
double shove_rate(int64_t shoves, int64_t hands);
// the pre-flop strength to call that player's all-in with, or 0 to leave the network's move alone
double shove_call_threshold(double rate);
// facing a pre-flop all-in from the last raiser, whose read is `rate`: call with strength0 (this seat's pre-flop
// strength) at least the threshold, else fold. Returns whether it changed p.
bool apply_shove_read(const Table& T, int me, double strength0, double rate, std::vector<float>& p);

}  // namespace kestrel
