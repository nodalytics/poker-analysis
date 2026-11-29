# The models in mathematics, and their versions (2026-11-17, updated 2026-11-27)

What every 9-max network computes, how it is trained, how it is measured and how Kestrel searches with it, written
as formulas and checked against the code (`scripts/ninemax_selfplay.py`, `ninemax_engine.py`, `icm.py`,
`ninemax_eval.py`, `ninemax_ladder.py`, `ninemax_search.py`; Kestrel's `core/src/net.cpp`,
`core/src/ninemax_search.cpp`, `connectors/src/profile.cpp`). The version table at the end gives each run's settings
from its `config.json`.

Notation: $P = 9$ seats, $A$ menu slots ($A = S + 3$ with $S$ raise sizes; $A = 6$ for `mtt`), $BB = 100$ chips, $STACK = 100\,BB$. Seat $i$ is the player to act,
$\mathbb{1}[\cdot]$ an indicator, $\lVert\cdot\rVert$ the Euclidean norm.

## 1. The game and the menu

No-limit hold'em at a table of 2 to 9 players (`--seats` 6 for 6-max), seats 0 and 1 the blinds and the button
last; on a short table the early seats are empty. Every decision chooses one of $A = 6$ slots:

$$a \in \{\text{fold},\ \text{check/call},\ \text{size}_1,\ \text{size}_2,\ \text{size}_3,\ \text{all-in}\}$$

The sizes come from the menu (`ninemax_engine.MENUS`): `mtt` opens to 2, 2.5 or 3 bb before the flop and re-raises
to 3x (then 2.3x) the current bet; after the flop it bets 0.33, 0.75 or 1.5 pot and raises 1 pot (`medium` opens
2.5 bb only). A slot is legal when the rules allow it ($\ell \in \{0,1\}^A$); `--no-open-limp` makes calling the big
blind first in illegal.

**Wider menus (bet sizing, 2026-11-27).** `wide` ($S = 5$, $A = 8$): opens 2, 2.5 or 3.5 bb; re-raises 2.5x or 3.5x,
then 2.2x or 3x; heads-up bets 0.25, 0.5, 0.75, 1.25 or 2 pot and raises 0.75 or 1.5 pot; multiway bets 0.33 or
0.75 pot, raises 1 pot. `grid16` ($S = 16$): 16 sizes log-spaced over each range, $x_k = x_{lo}(x_{hi}/x_{lo})^{k/15}$
(opens 2-4 bb, re-raises 2-4x, bets and raises 0.2-3 pot). The random menu `size8` ($S = 8$) draws its sizes afresh
at every decision, $u_1 \le \dots \le u_8$ sorted uniforms and $x_k = x_{lo}(x_{hi}/x_{lo})^{u_k}$ over the same ranges,
once per decision so the legal moves, the inputs and the step see the same sizes. A post-flop size $x$ is a raise to
$\beta + x\,(p + \beta - c_i)$; a pre-flop open is $x$ big blinds and a re-raise $x\beta$.

**Per-seat menus.** The table keeps only chips and betting; the legal moves, the raise targets and the step depend
on the actor's menu alone. So networks trained on different menus share a table, each playing its own (nm48 on
`wide` against nm25 on `mtt` in every check, and in Kestrel's practice tables, `Table::set_menu`); rule players play
the table's menu, or `mtt` when a run trains on a random menu.

## 2. The cards: buckets and strength

A player's private information at street $t \in \{0,1,2,3\}$ is a bucket $b_t$: before the flop one of the 169
starting-hand classes, after it one of $B_t$ buckets (200 each since nm21; nm22-23 tried 100/200/500 and
1000/500/200), equal-population cuts of hand strength (EHS² on the flop and turn, HS on the river). A scalar
strength enters as well:

$$s = \begin{cases} \mathrm{pre}(b_0) & t = 0 \\ b_t / (B_t - 1) & t \ge 1 \end{cases}$$

## 3. The inputs $\phi(x)$

The public state $x$ is described by a vector $\phi(x) \in \mathbb{R}^{F}$ (`features`), all relative to seat $i$,
with the other seats in table order after it ($r_1, \dots, r_{P-1}$). With $c_j$ chips committed, pot
$p = \sum_j c_j + \text{dead}$, current bet $\beta$, chips $\text{avail}_j$ a player can put in, $\text{left} =
\text{avail}_i - c_i$:

| Block | Entries | Count |
|---|---|---|
| seat, street | one-hot $i$, one-hot $t$ | 9 + 4 |
| pot and price | $p/(P\cdot STACK)$, $\frac{\beta - c_i}{p + \beta - c_i}$, $c_i/STACK$, $\text{left}/STACK$, $\min(\text{left}/p, 20)/20$, raises/4, pre-flop raises/4, live/P, all-in/P, still to act/P | 10 |
| the others | for each $r_k$: live, all-in, $c_{r_k}/STACK$, acted, is the aggressor | 5 × 8 |
| legal moves and sizes | $\ell$; for each size slot $\min\!\big(\tfrac{\text{target}-\beta}{p}, 10\big)/10 \cdot \ell$ | 6 + 3 |
| **base, $F = 72$** | | |
| stack depths (`--stacks` or tournaments) | $\log(\text{stack}_i/BB)/\log 200$; each other's chips behind $/STACK$ clipped to 3; the effective stack | 1 + 8 + 1 |
| **with stacks, $F = 82$** | | |
| tournament (`--tourney`) | the prize ladder $9\,\pi_k$; my and the others' start equity $9\,E^0_j$; my equity per chip $\min(E^0_i / \sigma_i, 5)$ with $\sigma_i$ my chip share | 9 + 1 + 8 + 1 |
| **tournament, $F = 101$** | | |
| bounties (`--bounty`) | my and the others' bounty $9\,b_j$ (as shares of all the money) | 1 + 8 |
| **PKO, $F = 110$** | | |

The size slots scale with the menu: `wide` has $A + S = 13$ legal-and-size inputs instead of 9, so $F = 105$ in the
tournament game.

**Seat angles** (`--seat-angles`, 2026-11-27). Seats sit in a circle. With $n$ players seated and $k_j$ seat $j$'s
position counted from the button (button 0, small blind 1, big blind 2, ...; heads-up the small blind is the button),
each seat enters as an angle, for me and then each other seat in table order (an empty seat reads 0, 0):

$$\big(\cos(2\pi k_j / n),\ \sin(2\pi k_j / n)\big)$$

$2P = 18$ inputs just before the legal moves. Every table size reads alike, and the last position wraps round to the
first as at a real table. This is the one place the constant $\pi$ enters; elsewhere in this note $\pi$ is the policy
$\pi_\theta$ or the prize ladder $\pi_k$. A network without them gets them stripped at a shared table (as `texture`).

**History tokens** (`--history H`, 2026-11-27). The hand so far as tokens, for the attention network: the last $H$
actions, oldest first (empty slots zero), each $e_t = [1,\ r_t/(P-1),\ \mathbb{1}[\text{me}],\ t/3,\ \text{onehot}(\text{fold},
\text{call}, \text{raise}, \text{all-in}),\ \min(x_t/10, 1)]$ with $r_t$ the actor's place after me (me $P-1$) and $x_t$
the chips it put in beyond the bet before it over the pot then; then every seat, the others in table order after me
and me last, $s_j = [\text{seated}, \text{is me}, k/(P-1), \text{live}, \text{all-in}, c_j/STACK, \min(\text{behind}_j/STACK, 3),
P\,E^0_j, \text{acted}, \text{is the aggressor}, \cos, \sin]$ (the seat angle). $9H + 12P$ inputs (24 actions: 324), just
before the legal moves; zero for an empty seat.

**The size-head layout** (plan B, `features(..., sizehead=True)`): the public inputs, then fold, call and all-in
legal, whether any raise is legal, the smallest and largest legal raise $x_{\min}/10$, $x_{\max}/10$, then each
offered size's pot fraction $x_k/10$ (0 when illegal) and its legal flag $\ell_k$: $F_{base} = 101 - 9 + 6 = 98$
inputs that do not depend on $S$, then $2S$.

## 4. The network $f_\theta$

One network for every seat (`NineNet`: 512 hidden, 4 residual blocks, 32-number embeddings). Each street's bucket
has a learned embedding $E_t[b_t] \in \mathbb{R}^{32}$, zeroed for streets not yet dealt:

$$h_0 = W_{in}\,\big[\phi(x);\ E_0[b_0]\,\mathbb{1}[t\ge0];\ \dots;\ E_3[b_3]\,\mathbb{1}[t\ge3];\ s\big] + c_{in}$$

$$h_{k+1} = h_k + W^{(k)}_2\,\mathrm{GELU}\big(W^{(k)}_1\,\mathrm{LN}(h_k) + c^{(k)}_1\big) + c^{(k)}_2, \qquad k = 0..3$$

$$\bar h = \mathrm{LN}(h_4), \qquad z = W_\pi \bar h + c_\pi \in \mathbb{R}^A, \qquad v = w_v^\top \bar h + c_v$$

The policy is the softmax over the legal slots, and $v$ estimates the result in big blinds:

$$\pi_\theta(a \mid x, b) = \frac{\ell_a\, e^{z_a}}{\sum_{a'} \ell_{a'}\, e^{z_{a'}}}$$

Kestrel runs the same arithmetic in C++ (`Net::forward`; `forward_batch` for many positions at once, checked equal
to it, worst difference 0).

**The attention network** (`--arch attn`, 2026-11-27). The history tokens are read by a small transformer instead of
entering the trunk directly. Each token is embedded, $u_t = W_e e_t + p_t$ and $u_j = W_s s_j + p_{H+j}$ ($d = 64$, $p$
learnt positions), and two pre-norm encoder layers (4 heads of 16, feed-forward 128) let every token attend to every
other valid one, so an action is read with the seat that took it and the rest of the hand:

$$\mathrm{Attn}(U) = \mathrm{softmax}\!\Big(\frac{(UW_Q)(UW_K)^\top}{\sqrt{16}} + \mathrm{mask}\Big)\,UW_V, \qquad
U' = U + \mathrm{Attn}(\mathrm{LN}(U)), \quad U'' = U' + W_2\,\mathrm{GELU}(W_1 \mathrm{LN}(U'))$$

with the empty action slots and empty seats masked out. The summary that replaces the tokens in the trunk's input is
the mean over the valid tokens and my own seat's token, $[\bar u;\ u_{me}] \in \mathbb{R}^{128}$. From nm25 the trunk's
input weights for the summary start at zero, so the network starts as nm25 and the transformer learns what to add.
A 3-minute run from nm25 played nm25 level (−0.73 bb/100 over 4,000 deals) at 16,000 hands a second (43,000 without)
and up to 93 GB of GPU memory at a batch of 16,384 tables.

**The size head** (`SizeHeadNet`, plan B, 2026-11-27). The trunk reads the $F_{base}$ inputs only, so it does not
depend on how many sizes are offered. Four type logits $t = W_\pi \bar h + c_\pi \in \mathbb{R}^4$ (fold, call, raise,
all-in), and a raise of pot fraction $x_k$ scores

$$g_k = w_3^\top \mathrm{GELU}\Big(W_2\,\mathrm{GELU}\big(W_h \bar h + W_z\,[x_k,\ \log(x_k + 0.01),\ \mathbb{1}[t = 0]] +
c_z\big) + c_2\Big) + c_3$$

a function of the size, so any size and any number of them can be scored. The joint logits over the menu's moves are

$$z = \Big[t_{fold},\ t_{call},\ t_{raise} + \log\frac{e^{g_k}}{\sum_{k' : \ell_{k'}} e^{g_{k'}}}\ (k = 1..S),\ t_{all\text{-}in}\Big]$$

so $\pi(\text{raise } k) = \pi(\text{raise}) \cdot \pi(k \mid \text{raise})$, and the chance of raising does not depend
on how many sizes are offered. Training offers `size8` (fresh random sizes every decision, so $g$ is learnt over the
whole range); evaluation and Kestrel offer `grid16`. NeuRD (section 6) is unchanged: each decision still has a finite
set of moves.

## 5. The reward

A hand ends with each player's chip change $u_j$ (`payoffs`).

**Cash** (nm1-6, nm9, nm11, nm28): $G_j = u_j / BB$.

**Tournament, ICM** (nm7-8, nm10, nm12-27): chips are worth their prize equity under the Malmuth-Harville model.
Place 1 goes to player $j$ with probability $s_j / \sum s$, each next place to a remaining player in proportion to
chips:

$$\Pr(\text{order } j_1, j_2, \dots) = \prod_{k} \frac{s_{j_k}}{\sum_{m \notin \{j_1..j_{k-1}\}} s_m}, \qquad
E_j(s) = \sum_{k} \pi_k \Pr(j \text{ finishes } k)$$

computed exactly over the $2^P$ subsets of placed players (`icm.icm`). The reward is the change in equity, in big
blinds at the table's average chip value:

$$G_j = \big(E_j(s + u) - E_j(s)\big) \cdot \frac{\sum_m s_m}{BB}$$

**Knockouts, PKO** (nm29-30): a share $\beta = 0.5$ of the money is in bounties $b_j$; a bust pays half its bounty
in cash to the winner(s) of the pot that took the player's last chips (the pot level at its contribution, among the
live players who put in at least as much, split on ties; until 2026-11-23 the hand's biggest winner) and adds the
other half to that winner's bounty. Each player's equity is ICM on
the regular prizes plus its chip share of the whole bounty pool (nm30's correction, 2026-11-16):

$$E^0_j = E_j^{ICM}(s) + \frac{s_j}{\sum s} \sum_m b_m, \qquad
E^1_j = E_j^{ICM}(s') + k_j + \frac{s'_j}{\sum s'} \sum_m b'_m$$

with $s'$ the stacks after the hand, $k_j$ the cash collected and $b'$ the bounties left. Then $\sum_j E^1_j =
\sum_j E^0_j$, so the reward sums to zero over the table. nm29 used $b_j\, s_j/\sum s$ (its own bounty only), which
created $+8.0$ bb a table a hand on average, and a copy of nm29 beat itself by $+90$ bb/100.

## 6. Training

Every decision $n$ of the learning network's seats in a batch of 16,384 tables gives $(\phi_n, b_n, \ell_n, a_n,
G_n)$. With the value baseline and a running scale,

$$A_n = \frac{G_n - v_n}{\hat\sigma}, \qquad \hat\sigma \leftarrow 0.99\,\hat\sigma + 0.01\,\overline{|G - v|}$$

**Policy term.** A2C / REINFORCE (nm1-3, nm5-8): $\mathcal{L}_{pg} = -A_n \log \pi_\theta(a_n)$.
NeuRD, Neural Replicator Dynamics (Hennes et al. 2020; nm4, nm9 onward) acts on the logits centred over the legal
slots, $y_a = z_a - \frac{1}{|\ell|}\sum_{a' \in \ell} z_{a'}$, with an importance-weighted value of the sampled
slot, and stops pushing a logit beyond $\pm\beta_N$:

$$\hat q_n = \frac{A_n}{\max(\pi_\theta(a_n), 0.05)}, \qquad
\mathcal{L}_{pg} = -\hat q_n\, y_{a_n}\; \mathbb{1}\big[(\hat q_n > 0 \wedge y_{a_n} < \beta_N) \vee (\hat q_n < 0 \wedge
y_{a_n} > -\beta_N)\big]$$

**The magnet and the loss.** A slowly moving copy $\theta_m$ pulls the policy back (regularised Nash dynamics, as in
R-NaD), with an entropy bonus and a value regression:

$$\mathrm{KL}_n = \sum_a \pi_\theta(a)\big(\log \pi_\theta(a) - \log \pi_{\theta_m}(a)\big), \qquad
H_n = -\sum_a \pi_\theta(a) \log \pi_\theta(a)$$

$$\mathcal{L}(\theta) = \frac{1}{N}\sum_n \Big[\mathcal{L}_{pg,n} + \tfrac{1}{2}\,\tfrac{(v_n - G_n)^2}{25} +
\lambda_{KL}\,\mathrm{KL}_n - c_H H_n\Big]$$

Adam (learning rate $3\cdot10^{-4}$), gradients clipped to norm 1. After each step

$$\theta_m \leftarrow (1-\tau_m)\,\theta_m + \tau_m\,\theta, \qquad \bar\theta \leftarrow (1-\tau_a)\,\bar\theta +
\tau_a\,\theta$$

with $\tau_m = 3\cdot10^{-4}$, $\tau_a = 10^{-3}$. **The shipped model is the average $\bar\theta$**, not $\theta$.

**Who it plays.** Each batch is split: a share (`exploit_share`, 0.25) of tables seat an exploiter in one seat, a
fresh copy trained by plain policy gradient against the network and reset every hour; a share (`pool_share`, 0.4-0.5)
seats the network in $k \sim U\{1..8\}$ seats against one population member holding the rest (rule players `reg`,
`tag`, `maniac`, `station`, `random`, past snapshots); the rest is self-play. The network learns only from its own
seats.

**A warm start across menus** (`remap_menu`, nm48). Each new size slot $j$ takes the old slot $m(j)$ whose size is
nearest on a log scale, by vote over the contexts the slots are used in (opens, each re-raise level, heads-up and
multiway bets and raises; ties to the smaller); `mtt` to `wide` gives $m = (1, 1, 2, 3, 3)$. With $n_k = |\{j : m(j) =
k\}|$ copies of old slot $k$, the policy rows and the legal and size input columns are copied and corrected so the new
network starts where the old one was:

$$z^{new}_{2+j} = z^{old}_{2+m(j)} - \log n_{m(j)}, \qquad W^{new}_{in}[:, \ell_{2+j}] = W^{old}_{in}[:, \ell_{2+m(j)}] /
n_{m(j)}$$

The copy of nm25 on `wide` read +0.13 [−0.33, +0.59] bb/100 against nm25 (20,000 deals × 9).

**A size-head copy of nm25** (`ninemax_sizehead_init.py`). The trunk, the embeddings, the value and the fold, call and
all-in rows are copied (the raise type row from nm25's smallest size); then the copy, offered exactly nm25's legal
moves and sizes, is distilled on nm25's self-play decisions:

$$\mathcal{L} = \mathrm{KL}\big(\pi_{nm25}(\cdot \mid x) \,\|\, \pi_\theta(\cdot \mid x)\big) + \tfrac12 (v_\theta - v_{nm25})^2$$

After 300 steps (about 11 M decisions) the KL was 0.008; the copy read −0.38 [−1.29, +0.54] bb/100 against nm25 when
offered nm25's sizes and +1.03 [+0.10, +1.95] on `grid16` (5,000 deals × 9). After 3,000 steps (11 minutes; what the pipeline runs
before a size-head run) the KL was 0.0013 and the copy read +0.24 [−0.22, +0.71] on nm25's sizes and +0.22 [−0.25,
+0.68] on `grid16` (20,000 deals × 9): level with nm25 on both, so the earlier +1.03 on the grid was the smaller
sample's noise.

## 7. Measurement

**Duplicate match** (`duplicate`): the hero in each seat in turn against 8 copies of the opponent on the same $n$
deals,

$$d_k = \frac{1}{P}\sum_{\text{seat}} \frac{u_{\text{seat},k}}{BB}, \qquad \text{bb/100} = 100\,\bar d, \qquad
\text{CI}_{95} = 100\,\big(\bar d \pm 1.96\, \mathrm{sd}(d)/\sqrt n\big)$$

A copy against itself must read about 0: the zero-sum check that caught nm29.

**The version ladder** (`ninemax_ladder.py`): each pair both ways, $\Delta_{AB} = \tfrac12(\mathrm{d}(A\text{ vs }8B) -
\mathrm{d}(B\text{ vs }8A))$ with standard error $\mathrm{se}_{AB}$, and ratings by weighted least squares with the
anchor (nm17) at 0:

$$\hat r = \arg\min_r \sum_{A<B} \frac{(r_A - r_B - \Delta_{AB})^2}{\mathrm{se}_{AB}^2}, \qquad r_{nm17} = 0$$

**Exploitability.** A fresh copy trained for 30 minutes against 8 copies of the model (same loss as section 6 with
$\lambda_{KL} = 0$); its duplicate result is the hole it found. **LBR**: a best response by enumeration of the
opponent's range after the flop, heads-up, assuming a check-down.

**The pipeline's checks** (`pipeline.py`, from nm45): no-harm is a sequential test against nm25 (8 looks, at most
40,000 deals, $\alpha = 0.025$, margin 0.5 bb/100); other players are paired, the run and the baseline on the same
deals against each rule player, the 95% interval of the per-deal difference above −2.0; the exploiter check is the
mean of four 30-minute exploiters (limit +1.25, nm25's +0.75 plus 0.5).

**What sizes say about the hand** (`ninemax_sizes.py`, the `sizes` report). Per context (pre-flop open, each re-raise
level, each street's heads-up and multiway bets and raises), over the decisions that bet or raise, with $s$ the
player's strength and the groups the sizes chosen:

$$\eta^2 = \frac{\sum_{\text{size } k} n_k\,(\bar s_k - \bar s)^2}{\sum_n (s_n - \bar s)^2}$$

0 when the size says nothing about the hand, 1 when it names it; reported overall and by street (weighted by bets),
against nm25's. nm25's river reads 0.100; a 3-minute wide-menu network 0.034 (8,000 deals; a check of the tool).

**Search gain** (`search_paired.py`, Kestrel's `search_match`): per deal, the hero's result with search minus without,
on the same cards; the interval is over deals.

## 8. Search at decision time

At the hero's decision with known cards $c$ and the opponents' earlier decisions $\{(x_t, a_t, j_t)\}$, draw $N$
completions $\omega^{(n)}$ of the unknown cards (opponents' holdings, rest of the board) uniformly, and weight each by
how likely the network was to act as the opponents did with those cards:

$$w_n \propto \prod_t \pi_\theta\big(a_t \mid x_t, b_{j_t}(\omega^{(n)})\big), \qquad \textstyle\sum_n w_n = 1,
\qquad \mathrm{ESS} = 1 / \sum_n w_n^2$$

For each legal slot $a$, play every completion out with the network for every seat (sampling the policy) and score
the hero's reward $R(a, \omega)$ of section 5:

$$Q(a) = \sum_n w_n\, R(a, \omega^{(n)}), \qquad a^* = \arg\max_a Q(a)$$

**Beliefs as the proposal** (`ninemax_belief.py`, `--proposal belief --over m`, 2026-11-27). The weights above are an
importance-sampling estimate of the posterior over the hidden cards from a uniform proposal; most uniform guesses get
almost no weight. A belief network $q_\phi(c_j \mid x)$ over each live opponent's 1,326 combinations, from the public
state at the hero's decision (trained on the network's self-play by cross-entropy on the opponents' real cards), gives
a better proposal: draw $mN$ guesses, the live opponents' cards from $q_\phi$ one after another so they never clash
and the rest uniformly from the cards left (the same count in every guess, a constant), weight

$$w_n \propto \frac{\prod_t \pi_\theta\big(a_t \mid x_t, b_{j_t}(\omega^{(n)})\big)}{\prod_{j\ \text{live}} q_\phi\big(c_j^{(n)}
\mid x\big)}$$

and resample $N$ of them in proportion to $w$ (systematic resampling) before the rollouts. The estimate is the same
posterior whatever $q_\phi$; a $q_\phi$ close to it raises the effective sample size, so the $N$ rollouts rest on more
distinct guesses. `--proposal uniform --over m` is the same with uniform guesses (no learning; the baseline).
`ninemax_belief_eval.py` compares the move values $Q$ of each version with a search many times larger on the same spots.

**Robust** (after Pluribus): every completion is played four times, the opponents continuing with $\pi_\theta$ or
with it tilted towards folding, calling or raising, $\tilde\pi_c(a) \propto \pi_\theta(a)\, \rho^{\mathbb{1}[a \in
K_c]}$ with $\rho = 5$; the slot's value is its worst case, $Q(a) = \min_c \sum_n w_n R_c(a, \omega^{(n)})$.

$Q$ is a Monte Carlo estimate with error about $\mathrm{sd}(R)/\sqrt{\mathrm{ESS}}$, and $\arg\max$ picks the largest
error as readily as the largest value: at $N = 256$ search lost 5-6.5 bb/100, at $N = 1{,}024$ it gained +3.7 to
+6.2 (Kestrel, 2026-11-17).

## 9. Embeddings and similarity (Kestrel)

**A spot's embedding** projects the last hidden layer with a fixed Gaussian matrix $R \in \mathbb{R}^{128 \times
512}$, $R_{ij} \sim \mathcal{N}(0, 1)$ from a fixed seed (Johnson-Lindenstrauss: inner products kept to about
$\pm0.1$):

$$e(x) = \frac{R\,\bar h(x)}{\lVert R\,\bar h(x) \rVert}, \qquad \mathrm{sim}(x, y) = e(x)^\top e(y) = \cos\angle\big(e(x),
e(y)\big)$$

**An opponent's profile** uses six rates (VPIP, pre-flop raise, 3-bet, fold to c-bet, aggression frequency, went to
showdown) with $x_d$ events in $n_d$ chances, shrunk towards the reference types' mean $\mu_d$ with $k = 8$ chances
of prior, standardised by their spread $\sigma_d$ and weighted $w = (2, 2, 1.5, 1, 1, 1)$:

$$\hat r_d = \frac{x_d + k\,\mu_d}{n_d + k}, \qquad v_d = w_d\,\frac{\hat r_d - \mu_d}{\sigma_d}, \qquad
\text{type} = \arg\max_\tau \cos(v, v_\tau)$$

## 10. The heads-up blueprint (for completeness)

The heads-up model is not a network but a blueprint strategy from counterfactual regret minimisation over an abstract
game (card buckets and a betting menu). At iteration $T$ the regret of not always playing $a$ at information set $I$
is $R^T(I, a) = \sum_{t \le T} \big(v^t(I, a) - v^t(I)\big)$ weighted by the opponent's reach, and the strategy is
regret matching, $\sigma^{T+1}(I, a) \propto \max(R^T(I, a), 0)$; the average strategy converges to equilibrium.
Kestrel's river re-solve runs CFR+ on the river subgame from both blueprint ranges with a gadget that keeps every
opponent hand at or below its blueprint value (safe subgame solving). The turn re-solve (`resolve_turn.cpp`, 2026-11-24)
solves from the turn with every river card exact; `../blueprint/model.md` section 5.5 has its arithmetic and results.

## 11. The versions

All 9-max runs: $P = 9$, $A = 6$ (nm48: 8), 512 hidden, 4 blocks, $\lambda_{KL} = 0.3$ (nm19: 0.05), $\tau_m = 3\cdot10^{-4}$,
$\tau_a = 10^{-3}$, batch 16,384. "Init" is the warm start. Ratings are the ladder's (bb/100 against nm17 in nm25's
game, ±0.15-0.17), where played.

| Run | Game | $F$ | Policy update | $c_H$ | Pool / exploiter | Hours | Init | Change tried | Ladder |
|---|---|---|---|---|---|---|---|---|---|
| nm1 | cash 100bb, `medium` | 72 | A2C | 0.01 | self-play only | 24 | — | the first network | |
| nm2-3 | cash 100bb | 72 | A2C | 0.01 | tag, maniac, station, random; 0.5 | 22-24 | — | a population of rule players | |
| nm4 | cash 100bb | 72 | NeuRD $\beta_N$ 2 | 0.01 | same | 24 | — | NeuRD | |
| nm5 | cash 100bb | 72 | A2C | 0.01 | 0.4; exploiter 0.25 | 24 | — | an exploiter in training | |
| nm6 | cash 5-200bb | 82 | A2C | 0.01 | same | 24 | — | stack depths | |
| nm7-8 | tournament (ICM) | 101 | A2C | 0.02 | same | 24, 20 | — | ICM reward | |
| nm9 | cash 100bb | 72 | NeuRD 2 | 0.01 | same | 24 | — | NeuRD with exploiter | |
| nm10 | tournament, `mtt`, 10-25bb (and 5-10bb) | 101 | NeuRD 2 | 0.02 | same | 24 | — | short stacks, no open-limp | |
| nm11 | cash 20-50bb | 82 | NeuRD 2 | 0.01 | same | 24 | — | shallow cash | |
| nm12 | tournament 10-25bb | 101 | NeuRD 2 | 0.02 | same | 24 | — | the 10-25bb game | −1.1 |
| nm13 | same | 101 | NeuRD 2 | 0.02 | reg ×2, tag, maniac | 12 | nm12 | regular players in the pool | −1.1 |
| nm14 | same | 101 | NeuRD 2 | 0.02 | same | 12 | — | from scratch | −1.1 |
| nm15 | + big-blind ante | 101 | NeuRD 2 | 0.02 | same | 12 | nm13 | the ante | −0.36 |
| nm16 | + ante | 101 | NeuRD 2 | 0.02 | same | 12 | — | from scratch | −0.26 |
| **nm17** | + ante, half the final tables short-handed | 101 | NeuRD 2 | 0.02 | same | 12 | nm15 2h30 | short tables | **0 (anchor)** |
| nm18 | ante, no short tables | 101 | NeuRD 2 | 0.02 | same | 2 | nm16 12h | fine-tune | −0.43 |
| nm19 | same | 101 | NeuRD 2 | 0.02 | same | 2 | nm16 12h | $\lambda_{KL}$ 0.05 | −0.36 |
| **nm20** | same | 101 | NeuRD **6** | 0.02 | same | 2 | nm16 12h | $\beta_N$ 6 | **+1.04** |
| nm21-24 | ante, short 0.5 | 101 | NeuRD 2 | 0.02 | same | 6 | — | bucket layouts (200/200/200, 100/200/500, 1000/500/200) | nm21 −0.56; layouts tied |
| **nm25** | ante, short 0.5 | 101 | NeuRD **4** | **0.04** | reg ×2, tag, maniac, station | 6 | nm20 | the champion's settings | **+0.96** |
| nm26 | same | 101 | NeuRD 4 | 0.04 | same | 12 | nm25 | longer | +1.03 |
| nm27 | 5-25bb | 101 | NeuRD 4 | 0.04 | same | 12 | nm25 | shorter stacks | +1.03 |
| nm28 | **6-max cash** 50-250bb, short 0.2 | 82 | NeuRD 4 | 0.04 | same | 12 | — | 6-max cash | (cash; not on the ladder) |
| nm29 | **PKO**, bounty 0.5 | 110 | NeuRD 4 | 0.04 | same | 12 | — | knockouts (reward not zero-sum: void) | |
| nm30 | PKO, conserved bounty equity | 110 | NeuRD 4 | 0.04 | same | 8 | nm29 | the corrected reward | |
| nm45 | ante, short 0.5 | 101 | NeuRD 4 | 0.04 | + league 0.15, PFSP, 8 frozen, archetype styles | 6 | nm25 | the league on fixed seating | not adopted: station −16.5 [−17.2, −15.8] |
| nm46 | ante, short 0.5 | 101 | NeuRD 4 | 0.04 | maniac ×2, tag, station, reg; 0.6; exploiter 0.35, reset 45 min | 6 | nm25 | an aggressive pool (by hand, checks after) | passed nm45's checks; exploiter +1.10 |
| nm47 | same as nm46 | 101 | NeuRD 4 | 0.04 | same as nm46 | 6 | nm25 | nm46's recipe, pre-registered | not adopted: no-harm inconclusive (−0.39), styles −0.14 |
| nm48 | ante, short 0.5, **`wide` menu** | 105 | NeuRD 4 | 0.04 | nm25's | 6 | nm25 (remapped) | bet sizing A: 8 moves | not adopted: styles worst −2.63, raise-any breaks even |
| nm49 | ante, short 0.5 | 101 | NeuRD 4 | 0.04 | nm25's + bluffer ×2, jammer ×2, raise3x/5x ×2, raise8x | 6 | nm49 from nm25 | the partner's pool | not adopted: station −13.3 (the pool's players all beaten more) |
| nm50 | ante, short 0.5, **size head**, `size8` | 101 | NeuRD 4 | 0.04 | nm25's | 6 | nm25 (distilled size head) | bet sizing B | not adopted: no-harm −1.30, station −13.0, exploiter +3 |
| nm51 | as nm49 | 101 | NeuRD 4 | 0.04 | nm49's + station ×2 (3 of 16) | 6 | nm49 | the station's share restored | **adopted** (2026-11-29): station +2.09, styles +0.18 (worst −0.95), exploiter +1.1; head to head on fresh deals −0.11 [−0.19, −0.02]; Kestrel's default from 0.5.1 |
| nm52 | attn, history 16 | 101 + 16 actions, 9 seats as tokens | NeuRD 4 | 0.04 | as nm51 | 6 | nm51 | an attention reader over the hand's betting | **not adopted** (2026-11-29): head to head +0.05 after 200,000 fresh deals (needed ahead), tag −0.75 [−1.07, −0.43] |

nm25 is the champion (Kestrel's default) over nm26 and nm27 because they tie it on the ladder and nm26 left a larger
hole for the exploiter (+1.1 against +0.2). The road from nm12 (−1.1) to nm25 (+0.96) is about 2 bb/100: the ante,
NeuRD's larger $\beta_N$ and more entropy did most of it; buckets, longer training and shorter stacks did not.

## 12. Sequence models: the foundation model, Mamba and the opponent read

The networks above see one decision's features. The foundation model (`fm_train.py`; `2026-11-27-poker-foundation-model.md`)
reads whole hands, and a player's hands one after another, as a sequence of tokens, and is trained to predict the next.

### 12.1 Tokens and the objective

A hand is a token sequence $t_1, \dots, t_T$ over a vocabulary $V$ ($|V| = 188$, `poker_tokens.py`): the source, the
table, each seat's position and stack (and `FOCUS` on the seat a player sequence follows), then every action as a
position token followed by an action token (fold, check, call, a size bucket, all-in), the board cards, and the cards
shown. A model $p_\theta$ factorises the sequence left to right,

$$p_\theta(t_1, \dots, t_T) = \prod_{j=1}^{T} p_\theta(t_j \mid t_{<j}),$$

and training minimises the cross-entropy in bits a token,

$$\mathcal{L}(\theta) = -\frac{1}{T}\sum_{j=1}^{T}\log_2 p_\theta(t_j \mid t_{<j}).$$

The scores are this average restricted to a class of tokens: **bits an action** (the positions $j$ where $t_j$ is an
action and $t_{j-1}$ a position token), **bits a revealed card** (cards after `REVEAL`; guessing at random costs
$\log_2(52 - \text{seen})$, about 5.45). A count model $c(t_j \mid t_{j-1}, \text{street})$ gives the floor of what
nothing but the previous token and the street predicts (2.09 bits an action on HandHQ).

### 12.2 A layer of attention (the transformer)

With $h_j \in \mathbb{R}^d$ the token's state, a causal attention layer mixes every earlier position:

$$o_j = \sum_{i \le j} \frac{\exp(q_j^\top k_i/\sqrt{d_h})}{\sum_{i' \le j}\exp(q_j^\top k_{i'}/\sqrt{d_h})}\, v_i, \qquad q = W_q h,\ k = W_k h,\ v = W_v h,$$

per head, then a position-wise MLP; residual connections and layer norm around both. Cost $O(T^2 d)$ in time, and
exact recall: any earlier token can be read back. Positions come from a learned embedding of $j$ (so the context is
capped, here 2,048).

### 12.3 A state-space layer (Mamba)

A linear state-space model maps an input signal $x(t)$ to $y(t)$ through a hidden state $s(t) \in \mathbb{R}^N$:

$$\dot s(t) = A\, s(t) + B\, x(t), \qquad y(t) = C\, s(t).$$

Discretised with step $\Delta$ by zero-order hold, for a diagonal $A$:

$$\bar A = \exp(\Delta A), \qquad \bar B = (\Delta A)^{-1}(\exp(\Delta A) - I)\,\Delta B \approx \Delta B,$$

$$s_j = \bar A\, s_{j-1} + \bar B\, x_j, \qquad y_j = C\, s_j.$$

Unrolled, $y_j = \sum_{i \le j} C\, \bar A^{\,j-i}\, \bar B\, x_i$: every earlier input, weighted by a decay
$\bar A^{\,j-i}$. With fixed $(\Delta, B, C)$ this is a convolution and cannot choose what to keep. **Mamba makes them
functions of the input** (the *selective* SSM; Gu and Dao 2023):

$$\Delta_j = \mathrm{softplus}(W_\Delta x_j + b_\Delta), \qquad B_j = W_B x_j, \qquad C_j = W_C x_j,$$

$$s_j = \exp(\Delta_j A)\, s_{j-1} + \Delta_j B_j\, x_j, \qquad y_j = C_j\, s_j + D\, x_j,$$

per channel of $x$ (the layer's inner width $E d$, $E$ = `expand` = 2), with a state of size $N$ (`d_state`) per
channel. A large $\Delta_j$ resets the state towards the current input (a token that matters: a raise, a showdown);
a small one lets it pass unchanged (a fold that changes nothing). Around the scan: a projection of $h_j$ to $x_j$ and a
gate $z_j$, a short causal convolution (width 4) on $x$, and $\mathrm{out}_j = W_o\,(y_j \odot \mathrm{SiLU}(z_j))$.

The cost is $O(T\,E d\,N)$ in time, linear in the sequence, and $O(E d\, N)$ memory at inference whatever the length:
the whole history is carried in $s_j$. That is the property the opponent model wants (a player's hundreds of hands),
and the limit: recall is lossy, everything must fit into $s$.

No position embedding is used: order is in the recurrence itself.

### 12.4 Mamba-2: the same recurrence as masked attention

Mamba-2 (Dao and Gu 2024) restricts $A$ to a scalar per head, $A = a\, I$ with $a < 0$, so the decay is one number a
step, $\alpha_j = \exp(\Delta_j a) \in (0, 1)$. Then

$$y_j = \sum_{i \le j} \Big(\prod_{m=i+1}^{j} \alpha_m\Big)\,(C_j^\top B_i)\, \Delta_i\, x_i,$$

which is the attention form $y = (L \odot C B^\top)\,(\Delta x)$ with a causal *decay mask*
$L_{ji} = \prod_{m=i+1}^{j}\alpha_m$ in place of the softmax (the state-space duality). The sum can be computed in
blocks: attention-like matrix products inside a block, the recurrence between blocks. Matrix units do the work, so a
much larger state ($N$ = 64 to 256 instead of 16) costs little. On the lab's 3090 it ran 2.3 times the steps of
Mamba-1 in the same three minutes (8,452 against 3,622; 0.648 against 0.796 bits a token, one seed).

### 12.5 The hybrid

Layers $k = 1, \dots, L$ are Mamba layers except every $r$-th (`--attn-every r`), which is causal attention:

$$h^{(k)} = h^{(k-1)} + \begin{cases} \mathrm{Attn}(\mathrm{LN}(h^{(k-1)})) + \mathrm{MLP}(\cdot) & k \equiv 0 \pmod r \\ \mathrm{Mamba}(\mathrm{LN}(h^{(k-1)})) & \text{otherwise} \end{cases}$$

The state-space layers carry the long history cheaply; the attention layers give exact recall inside the context
(the pot, the line of the current hand). The output is tied to the token embedding: $p_\theta(\cdot \mid t_{<j}) =
\mathrm{softmax}(E\, \mathrm{LN}(h^{(L)}_j))$.

**The measured choice (2026-11-28).** With Mamba-2 layers ($N$ = 64, $r$ = 4, 13 layers, 26.1M parameters) the hybrid
reaches 1.3152 and 1.3143 bits an action (two seeds) in 15 minutes, against 1.3414 ± 0.0008 for Mamba-1 ($N$ = 16):
0.026 bits better, about 30 seed standard deviations, and 1.2837 / 1.2813 against 1.3055 on the confirmation part.
$N$ = 128 adds nothing (1.3170); $r$ = 2 ties (1.3146) with 4.5M more parameters; $r$ = 6 (1.3246) and no attention
(1.3263) lose. So the larger state pays up to 64, and one attention layer in four is enough exact recall. The
paired history gain at 20 hands is larger on average (−0.020 against −0.013 bits) but by only about 2 standard
errors. Kept as the backbone (`2026-11-27-poker-foundation-model.md`, "A better hybrid").

### 12.6 The paired history test

For a held-out player sequence $s$ with a target hand $H_s$ (the hand at index $L$) and the focus player's action
positions $\mathcal{J}_s$ in it, three contexts: the player's own $L$ earlier hands $O_s$, $L$ hands drawn at random from
other sequences $R_s$, and none. Per action, the paired difference in bits

$$\delta_j = -\log_2 p_\theta(t_j \mid O_s, H_{s,<j}) + \log_2 p_\theta(t_j \mid R_s, H_{s,<j}), \qquad j \in \mathcal{J}_s,$$

is averaged over all actions, $\bar\delta$, with standard error $\mathrm{sd}(\delta)/\sqrt{n}$. The target is the same in both
arms, so the hands' make-up cancels (the unpaired comparison by position did not: a 20th hand of a sequence is a
short hand more often than a random one). $\bar\delta < 0$: the player's own history predicts their action better than
history of the same length from anyone. Measured: attention $-0.019 \pm 0.005$, Mamba $-0.022 \pm 0.004$, hybrid
$-0.028 \pm 0.004$ at $L = 20$.

### 12.7 What a fold rate is worth (the bluff test)

A bluff of $b$ into a pot $P_0$ with a hand that never wins wins $P_0$ when the opponent folds and loses $b$ otherwise:

$$\mathrm{EV}(\text{bluff}) = f P_0 - (1 - f)\, b > 0 \iff f > f^\ast = \frac{b}{P_0 + b}.$$

A rule bluffs when its estimate $\hat f > f^\ast$; its result on a spot is $G = \mathbb{1}[\hat f > f^\ast]\,(F P_0 - (1-F)\,b)$
with $F \in \{0, 1\}$ what the player did. The player's estimate shrinks their offset from the population rate
$\bar f_c$ of the spot's cell $c$ (stake, street, size bucket) with $m$ pseudo-spots:

$$\hat f_{\text{player}} = \bar f_c + \frac{\sum_{\text{earlier hands}}(F - \bar f_{c'})}{n_{\text{earlier}} + m}.$$

The value of the history is $\mathbb{E}[G_{\text{player}} - G_{\text{population}}]$ per spot, with a bootstrap over players
(+3.78 bb per 100 spots [+3.45, +4.13]; placebo with players shuffled −0.63).

### 12.8 The read inside nm25

nm25's logits $z_a$ for the bet and raise sizes (not the all-in), after the flop with a weak hand ($\mathrm{st} < 0.4$),
move by

$$z_a \leftarrow z_a + k\,\big(\mathrm{logit}\, \hat f_{\text{opp}} - \mathrm{logit}\, f_{\text{ref}}\big),$$

with $f_{\text{ref}}$ the fold rate of nm25's own copies, the rate its bluffs are tuned to. In log-odds terms the bluff
frequency's odds are multiplied by $(\hat f_{\text{opp}}/(1-\hat f_{\text{opp}}))^k / (f_{\text{ref}}/(1-f_{\text{ref}}))^k$:
against a player who folds as nm25 does nothing changes. Stage 2 replaces $\hat f_{\text{opp}}$ by the hybrid's
predicted probability of a fold.

### 12.9 A fixed budget, and keeping noise (autoresearch)

Under a wall-clock budget $\tau$, a change is judged by the score $S(\theta_\tau)$ the model reaches in $\tau$, so faster
code counts as better. The learning rate follows the elapsed share $u = t/\tau$: $\eta(u) = \eta_0 \min(u/0.02, 1)\,
\tfrac12(1 + \cos \pi u)$. With the score's run-to-run noise $\sigma$ (measured from repeated runs of the same code),
a change is kept if $S_{\text{new}} < S_{\text{best}} - 2\sigma$, then confirmed on data the loop never scores. With $N$
attempts and a one-sided false keep rate $\alpha \approx 0.025$, about $N\alpha$ survive the first test and
$N\alpha^2$ the second.
