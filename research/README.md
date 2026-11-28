# Research

The research behind the bots (9-max networks, the heads-up blueprint, solvers, evaluations) and the local LLM agent studies, with the scripts, sandboxes and raw results needed to rerun them; the runs are on the lab.

Python is managed with uv: `uv sync`, then `uv run python scripts/<name>.py`.

**Running an experiment:** add a run file and open a pull request; once merged, the lab trains and judges it by
itself. How, and how the lab's side is switched on: [`pipeline/README.md`](pipeline/README.md).

Agents: read [`AGENTS.md`](AGENTS.md) first (models, lab rules, sandboxes, media limits, git). `CLAUDE.md` imports it.

| Path | Contents |
|---|---|
| `docs/` | Write-ups, one per study, dated |
| `pipeline/` | The research pipeline: run files (`runs/`), the model pipeline's recipes (`recipes/`) and the lab service (`deploy/`) |
| `scripts/` | Test harnesses (`llm_test.py`, `dc_agent_test.py`, `browser_agent_test.py`) |
| `sandboxes/` | Docker builds for the sealed test environments, the Windows GUI VM, and Ollama setup (`sandboxes/ollama/`) |
| `results/raw/` | JSON output from each run, including every model answer and tool call |
| `results/logs/` | Console logs from each run |
| `gui-skills/` | Per-application GUI navigation notes, loaded before and updated after each run |
| `media/` | Small GIF evidence of GUI runs (created with the first one; limits in `AGENTS.md`) |

Studies:

- [2026-11-05 — Local "uncensored" LLM evaluation](docs/2026-11-05-local-llm-evaluation.md):
  speed and refusals, Desktop Commander control, browser control; why Mistral Large was dropped.
- [2026-11-05 — Ladders and Windows GUI control](docs/2026-11-05-arena-gui.md): learners vs
  frozen twins at chess and poker, simulated and algorithmic players, and Windows-MCP results.
- [2026-11-05 — The solver stack under the LLM](docs/2026-11-05-solver-stack.md): solver advice makes every model
  play better (p 0.003-0.021); preflop charts heads-up and multi-way, multi-way Monte Carlo, the solver library and
  flop network, and human baselines from published hand histories.
- [2026-11-23 — LLMs that play poker: six outside sources](docs/2026-11-23-llm-poker-literature.md): PokerSkill,
  PokerBench (paper and arena), Husky Hold'em Bench and a screen-reading LLM bot, read against our results; the best
  LLM agent loses 5.7 bb/100 to an equilibrium bot, and solver agreement is not play strength.
- [2026-11-28 — Autoresearch for poker](docs/2026-11-28-autoresearch.md): Karpathy's loop (edit one training
  file, fixed budget, keep only what improves a fixed score) for the foundation model and the playing network, with
  the guards a noisy poker score needs; the scoring harness built, the loop not.
- [2026-11-28 — RLGF: reinforcement learning from game feedback](docs/2026-11-28-rlgf.md): RLHF's three steps
  with the game as the judge: every action of a decision valued by paired rollouts, a game reward model, a KL-regularised
  update towards a moving magnet (equilibrium, not best response); the maths, what exists, and the experiments.
- [2026-11-27 — A poker foundation model, after Kronos](docs/2026-11-27-poker-foundation-model.md): the hand
  language (a 166-token vocabulary for hands from self-play, HandHQ and Pluribus) and the token data; stage 1 a ~25 M
  decoder-only transformer, scored as an opponent model and a belief model.
- [2026-11-24 — Slumbot NL, DyypHoldem and a reading list](docs/2026-11-24-slumbot-nl.md): Slumbot's 2013 design set
  against our heads-up blueprint (11 first-bet sizes to our 4, buckets 10-20x ours, disk-based distributed CFR); DyypHoldem
  (DeepStack in PyTorch) cannot run as published; AV-AIVAT is the paper to read next for cheaper checks.

- [Ideas](ideas/README.md): techniques researched for our problems (old and new), each as a ranked proposal with its
  cheapest test, before anything is run.

- [Play-money and practice poker platforms](docs/poker-play-money-platforms.md): candidates for testing agents
  outside our own tables, and which ones allow bots.
- [Poker platforms with an API for agents](docs/poker-api-platforms.md): bot arenas and engines, and the
  play-money-only and untrusted-input rules for connecting ours.

To do:

- **Post-session hand review:** load your own saved hand histories after play ends and have TexasSolver mark the
  mistakes, as a study tool. Offline only: no live client is read while a hand is being played.
- **TexasSolver GPU** (github.com/bupticybee/TexasSolverGPU): the author says 20x+ faster, which could make live
  flop solves real time. Closed source (binary distribution, no open licence), Windows with an NVIDIA GPU only:
  needs one of the lab's idle GPUs passed through to the Windows VM (VFIO, needs root on the lab). Then benchmark
  it against the CPU solver on the same spots, including the textbook river game.

Sources:

- [Q&A: Is a Totally Uncensored LLM Technically Possible?](https://gist.github.com/danielrosehill/a631ca5a97718564944b5bdcb7fb12b6)
  (Daniel Rosehill, May 2025): the gist that named the models tested in the 2026-11-05 study.

Never commit credentials: the Windows login stays in `~/windows11/credentials.env` on the lab.
