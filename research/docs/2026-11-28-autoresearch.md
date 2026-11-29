# Autoresearch for poker: a loop that improves its own training (design, 2026-11-28)

Requested 2026-11-28 ("recursive self improvement", "AI builds a smarter version of AI"), after Karpathy's
[autoresearch](https://github.com/karpathy/autoresearch) (released 2026-03-07). Design only for now (the user's
choice); the scoring harness below is built, the loop is not.

## What autoresearch is

An agent edits one file (`train.py`: the model, the optimiser, the training loop), commits, trains for a fixed five
minutes of wall clock, and reads one score (validation bits per byte, lower is better). An improvement keeps the
commit; anything else is reset. Every attempt goes into a results table. The data and the scoring (`prepare.py`) are
outside the agent's reach, and the fixed wall-clock budget makes every change comparable whatever it does to speed.
About 100 experiments a night on one GPU.

## The two poker loops

| | A. the foundation model (first) | B. the playing network (second) |
|---|---|---|
| the one editable file | `scripts/fm_train.py` (backbone, tokens' embedding, optimiser, schedule) | a recipe file read by `ninemax_selfplay.py` (pool, learning rate, KL, entropy, menu), not the engine |
| fixed, out of reach | the shards, the held-out split, `fm_paired.py`, `ar_fm_score.py` | the engine, the rule players, the styles, the deals' seeds, the checks |
| budget | 10 minutes on the 3090 (`fm_train --minutes 10`) | 30 minutes from nm25 on one GPU |
| score | held-out human bits an action (HandHQ, the players' sequences), and the paired history gain at 20 hands | paired bb/100 against nm25 on fixed deals, and the worst of the station, tag and the five archetypes |
| noise of the score | small (about ±0.005 bits at 4M held-out tokens; measured below before the loop starts) | about ±0.3 bb/100 at 20,000 deals |
| what a kept change leads to | a longer run (300M tokens) and the paired test | a pre-registered 6-hour pipeline run |

## The danger: keeping noise

Karpathy's score barely moves between two runs of the same code; a poker match does. With 100 attempts at a noisy
score, the best few win by luck (the winner's curse; also the reason every pipeline run is pre-registered). The rules:

1. **Measure the noise first.** The unchanged file run 5 times with different seeds: the spread is the score's noise
   $\sigma$.
2. **Keep only a clear win:** an improvement of more than $2\sigma$ (loop A) or a paired interval above 0 (loop B).
3. **Confirm on fresh data.** A kept change is rerun with a new seed (A: a new training seed; B: deals never used) and
   must win again; otherwise it is reset and logged as "lucky".
4. **The agent never sees the confirmation data** (A: a second held-out shard; B: a seed range the loop never draws).
5. **Nothing reaches Kestrel from the loop.** Loop B's survivors become run files and go through the pipeline's
   checks against nm25 like any other run. The loop proposes; the pipeline adopts.
6. **Compute and disk caps:** one GPU (the 3090, never the 4090), a run's files deleted after scoring except the best,
   a stop when the disk falls under the pipeline's 25 GB.

With $N$ attempts and a false-keep rate $\alpha$ per attempt, about $N\alpha$ lucky keeps survive step 2; step 3 cuts
them to about $N\alpha^2$. At $N = 100$ and $\alpha = 0.025$ (one-sided $2\sigma$): 2.5 after step 2, 0.06 after step 3.

## The results table

`results/autoresearch/<loop>/results.tsv`: commit, the change in one line, score, its noise, confirmation score,
status (kept, reset, lucky, crashed), minutes, peak GPU memory. Committed with the kept diffs, as the record of what
the loop tried.

## Who drives it

To decide when it starts: Claude on a timer (strongest ideas, uses Claude usage) or an open coder model on the lab
(free, weaker, competes for GPUs). The harness is the same either way: `ar_fm_score.py` prints one JSON line.

## Built now

- `fm_train.py --minutes M`: stop on wall clock (the schedule is set from a measured step time, so the learning rate
  still anneals to zero within the budget), as autoresearch's fixed budget.
- `scripts/ar_fm_score.py MODEL_DIR`: the fixed score of loop A on the held-out players' sequences: bits an action
  (focus players), bits a token, the paired history gain at 20 hands; one JSON line.

## The driver (built 2026-11-29)

`scripts/ar_loop.py` runs a queue of proposals, one JSON object a line: an id, why, fm_train options (`args`) and
exact text replacements in `fm_train.py` (`replace`, each old text found exactly once). The scorer, fm_paired.py
and the data cannot be edited. Each proposal starts from the best so far (`best.json`), trains 15 minutes on the
3090 and is scored by `ar_fm_score.py`; it is kept if it beats the best by more than 2 sigma (0.0016 bits an
action) with two training seeds, else reset (first seed) or lucky (second seed). `results.tsv` holds every attempt,
`confirm.tsv` the confirmation part's scores (never used to choose). Only the best's model is kept on disk.

**Who proposes:** Claude, in batches (`results/autoresearch/A/queue_N.jsonl`), reading results.tsv between batches.
The coder model is not used: it runs on the 4090, which these runs never touch. Batch 1 (2026-11-29, 9 proposals):
learning rate up and down, batch 32, 1,024-token windows, state 32, 640 wide and 9 layers, 4 heads, weight decay
0.05, Adam beta2 0.99.

## Not built

Loop B (the playing network): its recipe file and its noise measurement.

## Loop A's noise, and a first hand-run round (2026-11-28)

The unchanged file with 3 seeds at 15 minutes: 1.3409, 1.3423, 1.3411 bits an action, sd 0.0008 (smaller than the
0.005 guessed above), so the keep bar is 1.3399. A hand-run round of six changes (the backbone's Mamba version, state
size and attention spacing) kept one, Mamba-2 with state 64, at 1.3152 and 1.3143 over two seeds and 1.2837 / 1.2813
on the confirmation part (baseline 1.3055); the table is in `2026-11-27-poker-foundation-model.md`. That is the
loop's new starting point.
