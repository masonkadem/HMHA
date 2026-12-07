"""Builds notebooks/algorithm_by_hand.ipynb: Algorithm 1 of the paper, line by line, by hand, from scratch in code,
and then the real results. Run:  python notebooks/make_algorithm_by_hand.py  (writes and executes the notebook)."""
import os
import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []
md = lambda s: cells.append(nbformat.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbformat.v4.new_code_cell(s.strip()))

md(r"""
# Hemodynamic attenuation, line by line

This notebook explains Algorithm 1 of *Self-Sizing Transformers*.

1. **Every symbol** in plain words.
2. **The one idea**: what $v_h$ and $J$ are, and why the rule closes a head when $v_h < \pi$.
3. **Algorithm 1 line by line**, exactly as printed in the paper.
4. **By hand**: three heads and four tokens, small enough for paper. Every number you work out is checked by `check`.
5. **From scratch in code**: the whole algorithm in about 30 lines, run on a toy model that trains.
6. **The real results**: what each panel of Figure 2 shows, with the numbers recomputed from the result files.

Each `my_...` value holds the answer. Cover it, work it out, then run the cell.
""")
code(r"""
import numpy as np

def check(name, mine, true, tol=1e-6):
    mine, true = np.asarray(mine, float), np.asarray(true, float)
    ok = mine.shape == true.shape and np.allclose(mine, true, atol=tol)
    print(("OK    " if ok else "CHECK ") + name + ":", np.round(true, 4).tolist())
""")

md(r"""
## 1. Every symbol, in plain words

Read this table once. Every later cell uses these symbols and nothing else.

| symbol | read it as | what it is |
|---|---|---|
| $h$ | "head $h$" | one attention head, numbered 1, 2, 3, ... |
| $S$ | "the open set" | the heads that are **open** (in use) right now, e.g. $S = \{1, 2, 3\}$ |
| $\lvert S\rvert$ | "size of $S$" | how many heads are open, e.g. $\lvert\{1,2,3\}\rvert = 3$ |
| $S\setminus h$ | "$S$ without $h$" | the open set with head $h$ taken out, e.g. $\{1,2,3\}\setminus 1 = \{2,3\}$ |
| $S\cup h$ | "$S$ with $h$" | the open set with head $h$ added back, e.g. $\{2,3\}\cup 1 = \{1,2,3\}$ |
| $h\in S$, $h\notin S$ | "$h$ is open", "$h$ is closed" | whether head $h$ is in the open set |
| $g_h$ | "the valve of $h$" | a number from 0 to 1 that multiplies head $h$'s output. 1 is fully open, 0 is fully closed |
| $z_h$ | "the output of $h$" | what head $h$ writes, one number per token in the toy below |
| $\hat y$ | "the prediction" | the read-out's weighted sum of the open heads' outputs, $\hat y = \sum_h w_h\, g_h\, z_h$ |
| $L$ | "the loss" | how wrong the prediction is. Here, the sum of squared errors $\sum (y - \hat y)^2$ |
| $L^\ast(S)$ | "best loss with $S$" | the loss when only the heads in $S$ are used **and the read-out weights $w$ are re-chosen to make the loss as small as possible**. The star means "best possible" |
| $v_h$ | "the value of $h$" | how much the best loss rises if open head $h$ is removed: $v_h = L^\ast(S\setminus h) - L^\ast(S)$ |
| $u_h$ | "the gain of $h$" | how much the best loss would fall if closed head $h$ were added back: $u_h = L^\ast(S) - L^\ast(S\cup h)$ |
| $\pi$ | "the upkeep" | a fixed charge for keeping one head open, the same for every head |
| $J(S)$ | "the total cost" | best loss plus upkeep of every open head: $J(S) = L^\ast(S) + \pi\,\lvert S\rvert$ |
| $t$ | "the step" | the training step, 1, 2, 3, ... |
| $t_0$ | "the warm-up" | the rule does nothing before step $t_0$ |
| $c$ | "the check interval" | after the warm-up the rule acts every $c$ steps, e.g. every 25 |
| $\tau$ | "the fade" | how many steps a valve takes to go from 1 to 0, e.g. 100 |
| $[h\in S]$ | "1 if open, else 0" | the valve's target: 1 for an open head, 0 for a closed one |
| $\arg\min_h v_h$ | "the head with the smallest value" | not the value itself, but **which head** has it |
| $\arg\max_h u_h$ | "the head with the largest gain" | which closed head would help most |

## 2. The one idea

**What $v_h$ means.** Take the open set $S$ and ask: if head $h$ were gone, and the remaining heads were allowed to
adjust (the read-out re-weighted as well as possible), how much worse would the model be? That rise in loss is
$v_h$, the head's **value**.

* A head nobody can replace has a large value: removing it loses something the others cannot do.
* A head that another head copies has value 0: the copy takes over its weight and the loss does not change.

**What $J$ means.** The model is charged for two things: being wrong, $L^\ast(S)$, and keeping heads open, $\pi$ per
head. Adding them gives the total cost

$$J(S) = L^\ast(S) + \pi\,\lvert S\rvert .$$

This is Murray's law for blood vessels: the work of pumping blood, plus the cost of keeping the vessel alive.

**Why "close $h$ when $v_h < \pi$".** Compare the total cost before and after removing head $h$:

$$J(S\setminus h) - J(S) = \Big(L^\ast(S\setminus h) + \pi\,(\lvert S\rvert - 1)\Big) - \Big(L^\ast(S) + \pi\,\lvert S\rvert\Big) = \underbrace{L^\ast(S\setminus h) - L^\ast(S)}_{v_h} - \pi .$$

The loss goes up by $v_h$ and the upkeep goes down by $\pi$. So removing $h$ **lowers the total cost exactly when
$v_h < \pi$**: the head saves less loss than it costs to keep. That is the whole rule. The rest of the algorithm
makes it safe while the heads are still learning.

## 3. Algorithm 1 from the paper, line by line

This is the algorithm exactly as printed in the paper, with each line explained.

| line | as printed | in words |
|---|---|---|
| | **Require:** upkeep $\pi$, warm-up $t_0$, check interval $c$, fade $\tau$ | the four settings, chosen before training (paper: $\pi = 0.03\,L_\text{triv}$, $t_0$ = 10% of training, $c = 25$, $\tau = 100$) |
| 1 | $S \leftarrow$ all heads, $g_h \leftarrow 1$ | every head starts open, every valve fully open. The arrow $\leftarrow$ means "set to" |
| 2 | **for** $t = 1, 2, \dots$ **do** | repeat for every training step |
| 3 | gradient step on the weights | ordinary training: every weight, in the heads and in the read-out, takes one step downhill on the loss. The valves multiply the heads' outputs, so a half-closed head counts half |
| 4 | **if** $t > t_0$ and $c$ divides $t$ **then** | only after the warm-up, and only every $c$-th step ("$c$ divides $t$" means $t$ is 25, 50, 75, ...) |
| 5 | $v_h \leftarrow L^\ast(S\setminus h) - L^\ast(S)$, $h\in S$ | for **every open head**, compute its value: re-fit without it, see how much the loss rises |
| 6 | $u_h \leftarrow L^\ast(S) - L^\ast(S\cup h)$, $h\notin S$ | for **every closed head**, compute its gain: re-fit with it back, see how much the loss falls |
| 7 | **if** $\min_h v_h < \pi$ and $\lvert S\rvert > 1$ **then** | is the least valuable open head worth less than its upkeep? (and is it not the last head?) |
| 8 | $S \leftarrow S\setminus\{\arg\min_h v_h\}$ | then close that one head: take it out of the open set |
| 9 | **else if** $\max_h u_h > 2\pi$ **then** | otherwise, would the most useful closed head save more than twice its upkeep? |
| 10 | $S \leftarrow S\cup\{\arg\max_h u_h\}$ | then reopen that one head: put it back in the open set |
| 11, 12 | **end if** | at most one head changes per check |
| 13 | move $g_h$ by $1/\tau$ toward $[h\in S]$ | every step, each valve takes a small step toward its target, 1 if the head is open and 0 if closed. A closed head fades out over $\tau$ steps instead of vanishing at once |
| 14 | **end for** | next step |

**Two things that are easy to mix up.**

* $S$ is the **decision** (which heads are open). $g_h$ is the **valve** that follows the decision slowly. When line 8
  removes a head from $S$, its $g_h$ is still 1 and only reaches 0 after $\tau$ steps.
* $v_h$ is a **number** (how much loss head $h$ saves). $\arg\min_h v_h$ is a **head** (which one saves least).

""")

md(r"""
## 4. By hand: three heads, four tokens

Each head gives one number per token. Head 2 is an exact copy of head 1, and head 3 carries something else.

| token | head 1 | head 2 | head 3 | target $y$ |
|---|---|---|---|---|
| 1 | 1 | 1 | 0 | 2 |
| 2 | 0 | 0 | 1 | 1 |
| 3 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 |

The loss is the sum of squared errors, $L = \sum_\text{tokens}(y - \hat y)^2$, and the read-out is a weighted sum of
the open heads, $\hat y = \sum_{h\in S} w_h\,z_h$. **Re-fitting** means choosing the weights $w$ that make $L$ smallest
(least squares). The upkeep is $\pi = 0.5$.

**The answer we expect.** $y = 2\cdot\text{head 1} + 1\cdot\text{head 3}$, so the task needs **two** heads. Head 2
copies head 1, so one of the pair is spare.
""")
code(r"""
z = np.array([[1, 1, 0],
              [0, 0, 1],
              [0, 0, 0],
              [0, 0, 0]], float)          # rows: tokens, columns: heads 1, 2, 3
y = np.array([2, 1, 0, 0], float)
pi = 0.5

def L_star(S):
    # loss after re-fitting the read-out on the heads in S (heads numbered 1, 2, 3)
    if not S:
        return float(y @ y)
    Z = z[:, [h - 1 for h in sorted(S)]]
    w = np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(((y - Z @ w) ** 2).sum())
""")

md(r"""
### Step 1. The loss with every head open

**By hand.** With all three heads, $w = (2, 0, 1)$ (or $(1,1,1)$, any split between the copies) reproduces $y$
exactly, so $L^\ast(\{1,2,3\}) = 0$.
""")
code(r"""
my_L123 = 0
check("L*({1,2,3})", my_L123, L_star({1, 2, 3}))
""")

md(r"""
### Step 2. Each head's value: remove it, let the others re-fit (lines 5 of Algorithm 1)

**Head 1.** Without it, head 2 takes over its weight: $w = (2, 1)$ on heads 2 and 3 still gives $y$ exactly.
So $L^\ast(\{2,3\}) = 0$ and $v_1 = 0 - 0 = 0$.

**Head 2.** The same by symmetry: $v_2 = 0$.

**Head 3.** Now only the copies are left. The best weight on head 1 alone is
$\frac{z_1\cdot y}{z_1\cdot z_1} = \frac{2}{1} = 2$, which predicts $(2,0,0,0)$. The miss is token 2:
$(1-0)^2 = 1$. So $v_3 = 1 - 0 = 1$.

**A copy is worth nothing.** The other copy does its job, so removing it costs no loss.
""")
code(r"""
v = {h: L_star({1, 2, 3} - {h}) - L_star({1, 2, 3}) for h in (1, 2, 3)}
my_v = [0, 0, 1]
check("values v1, v2, v3", my_v, [v[1], v[2], v[3]])
""")

md(r"""
### Step 3. Close or not (lines 7 and 8)

The smallest value is $0 < \pi = 0.5$, so **close a head**. Heads 1 and 2 tie, and we take the first, head 1.
Now $S = \{2, 3\}$.

### Step 4. The next check

**By hand.** Remove head 2: only head 3 remains, best weight 1, prediction $(0,1,0,0)$, miss $(2-0)^2 = 4$. So $v_2 = 4$.
Remove head 3: as in Step 2, $v_3 = 1$. Both are above $\pi$, so nothing closes.

**Reopen?** (lines 9 and 10) The gain of the closed head 1 is $u_1 = L^\ast(\{2,3\}) - L^\ast(\{1,2,3\}) = 0 - 0 = 0$,
not above $2\pi = 1$. Nothing reopens. **The rule stops at two heads, the number the task needs.**
""")
code(r"""
S = {2, 3}
v = {h: L_star(S - {h}) - L_star(S) for h in S}
u1 = L_star(S) - L_star(S | {1})
my_v2, my_v3, my_u1 = 4, 1, 0
check("v2, v3 after closing head 1", [my_v2, my_v3], [v[2], v[3]])
check("gain of reopening head 1", my_u1, u1)
""")

md(r"""
### Step 5. The cost $J$ confirms it

| open heads $S$ | $L^\ast(S)$ | $\pi\,|S|$ | $J(S)$ |
|---|---|---|---|
| {1, 2, 3} | 0 | 1.5 | 1.5 |
| {2, 3} | 0 | 1.0 | **1.0** |
| {2} | 1 | 0.5 | 1.5 |
| {3} | 4 | 0.5 | 4.5 |

Two heads is the cheapest. Closing one more saves 0.5 of upkeep but adds at least 1 of loss.
""")
code(r"""
J = lambda S: L_star(S) + pi * len(S)
my_J = [1.5, 1.0, 1.5, 4.5]
check("J for {1,2,3}, {2,3}, {2}, {3}", my_J, [J({1, 2, 3}), J({2, 3}), J({2}), J({3})])
""")

md(r"""
### Step 6. Why "let the others re-fit" matters

Suppose instead we value a head by removing it and **keeping the other weights fixed**. With all heads, the
smallest-norm fit splits the weight between the copies, $w = (1, 1, 1)$. Remove head 1 and keep $w_2 = 1, w_3 = 1$:
the prediction is $(1, 1, 0, 0)$, the miss is $(2-1)^2 = 1$. So the copy **looks** worth 1, above $\pi$, and
**both copies would be kept**. Re-fitting lets head 2 raise its weight to 2, which shows the copy is free.

This is the "no re-fit" ablation in Table 1. It almost never finds the right count, 2 of 30 runs.
""")
code(r"""
w_full = np.linalg.lstsq(z, y, rcond=None)[0]           # smallest-norm fit with all three heads
pred_without_1 = z[:, 1] * w_full[1] + z[:, 2] * w_full[2]
naive_v1 = ((y - pred_without_1) ** 2).sum()
my_w_full, my_naive_v1 = [1, 1, 1], 1
check("smallest-norm weights", my_w_full, w_full)
check("value of head 1 without re-fitting", my_naive_v1, naive_v1)
""")

md(r"""
### Step 7. The other lines of Algorithm 1

**Line 13, the fade.** A closing valve does not drop from 1 to 0 at once. It moves $1/\tau$ per step, so with
$\tau = 4$ it goes $1, 0.75, 0.5, 0.25, 0$. While it fades, the other heads keep training and take over its job,
so the loss never jumps. The "no fade" ablation closes heads at once: it still finds the count (30 of 30) but breaks
the task in every run (0 of 30 stayed solved).

**Lines 9 and 10, reopen only above $2\pi$.** A head closes below $\pi$ and reopens only above $2\pi$. The gap stops
a head worth almost exactly $\pi$ from closing and reopening at every check.

**Line 7, $|S| > 1$.** The last head is never closed, so the model always has something to predict with.

**Line 4, warm-up and interval.** Before the heads have learned anything their values are noise, so the rule waits
$t_0$ steps, and then checks every $c$ steps, giving the open heads time to adapt between decisions.
""")
code(r"""
tau, g, path = 4, 1.0, []
for step in range(6):
    path.append(round(g, 2))
    g = g + np.clip(0 - g, -1 / tau, 1 / tau)            # head is closed, so its target is 0
my_path = [1.0, 0.75, 0.5, 0.25, 0.0, 0.0]
check("valve of a closing head, step by step", my_path, path)
""")

md(r"""
### Algorithm 1, every line in one table

| line | what it does | in words | tested by |
|---|---|---|---|
| 1 | $S \leftarrow$ all heads, $g_h \leftarrow 1$ | start with every head open | |
| 2 | for each step $t$ | training goes on the whole time | |
| 3 | gradient step | heads and read-out keep learning | |
| 4 | if $t > t_0$ and $c$ divides $t$ | wait, then check every $c$ steps | sensitivity table |
| 5 | $v_h = L^\ast(S\setminus h) - L^\ast(S)$ | value: loss a head saves once the others re-fit | "no re-fit" ablation |
| 6 | $u_h = L^\ast(S) - L^\ast(S\cup h)$ | gain: loss a closed head would save | changing demand |
| 7, 8 | close the smallest $v_h$ if $< \pi$ | a head that does not pay its upkeep goes | "random head" ablation |
| 9, 10 | reopen the largest $u_h$ if $> 2\pi$ | a head that became valuable comes back | changing demand |
| 13 | move $g_h$ by $1/\tau$ | close and open gradually | "no fade" ablation |
""")

md(r"""
## 5. From scratch: the whole algorithm on a model that trains

A toy that trains: 8 heads, each giving one number $z_h = x\cdot w_h$ from a 6-number input. The target has 3 numbers,
$y = x A$, so it needs **3** heads (each head adds one direction, as each head in the paper's retrieval task adds one
answer). The read-out maps the heads to the 3 outputs. Each needed head should be worth $L_\text{triv}/3$, where
$L_\text{triv}$ is the loss of predicting nothing.
""")
code(r"""
import torch
import matplotlib.pyplot as plt

def run(seed, weight_decay, H=8, R=3, d=6, T=2000, t0=150, c=25, tau=50):
    torch.manual_seed(seed)
    A = torch.linalg.qr(torch.randn(d, R))[0]                  # the 3 directions the target needs
    batch = lambda n: (lambda x: (x, x @ A))(torch.randn(n, d))
    W_in = torch.nn.Parameter(torch.randn(d, H) * 0.5)         # head h computes z_h = x . w_h
    W_out = torch.nn.Parameter(torch.randn(H, R) * 0.1)        # read-out: heads -> 3 outputs
    opt = torch.optim.AdamW([W_in, W_out], lr=0.02, weight_decay=weight_decay)
    xp, yp = batch(512)                                        # a fixed batch for valuing heads
    L_triv = (yp ** 2).sum(1).mean().item()
    pi = 0.1 * L_triv / R                                      # upkeep: a tenth of one needed head

    def L_star(S):                                             # re-fit the read-out on the heads in S
        Z = (xp @ W_in.detach())[:, sorted(S)]
        B = torch.linalg.lstsq(Z, yp).solution
        return ((yp - Z @ B) ** 2).sum(1).mean().item()

    S, g, n_open = set(range(H)), torch.ones(H), []             # line 1
    for t in range(1, T + 1):                                  # line 2
        x, y = batch(128)                                      # line 3
        loss = ((y - ((x @ W_in) * g) @ W_out) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if t > t0 and t % c == 0:                              # line 4
            base = L_star(S)
            v = {h: L_star(S - {h}) - base for h in S}         # line 5
            u = {h: base - L_star(S | {h}) for h in set(range(H)) - S}   # line 6
            h_min = min(v, key=v.get)
            if v[h_min] < pi and len(S) > 1:                   # line 7
                S.remove(h_min)                                # line 8
            elif u and max(u.values()) > 2 * pi:               # line 9
                S.add(max(u, key=u.get))                       # line 10
        target = torch.tensor([float(h in S) for h in range(H)])
        g = g + torch.clamp(target - g, -1 / tau, 1 / tau)      # line 13
        n_open.append(len(S))
    kept_values = [round(L_star(S - {h}) - L_star(S), 3) for h in sorted(S)]
    return n_open, kept_values, round(L_triv / R, 3), round(loss.item(), 6)

fig, ax = plt.subplots(figsize=(5, 2.6))
for seed in range(3):
    n_open, kept_values, one_head, final_loss = run(seed, weight_decay=0.05)
    ax.step(range(len(n_open)), n_open, label=f"seed {seed}")
    print(f"seed {seed}: kept {n_open[-1]} heads, their values {kept_values}, one needed head is worth {one_head}, final loss {final_loss}")
ax.axhline(3, ls=":", color="gray"); ax.set(xlabel="training step", ylabel="open heads", ylim=(0, 9)); ax.legend()
plt.show()
""")

md(r"""
**What to see.** Every seed ends with exactly 3 heads, the loss is still 0, and each kept head is worth about
$L_\text{triv}/3$, the value one needed head should have (equation 1 of the paper). This is the retrieval result of
Figure 2a, in miniature.

**One honest detail.** This toy needs a little weight decay. Without it, the linear heads keep parts the target does
not need, and four or more heads can cancel those parts while three cannot, so extra heads often stay (run the cell below: 4, 5 and 3 heads).
In the real retrieval model a head that looks at a wrong slot returns a random item, which other heads cannot
cancel this way, and it trains without weight decay. This explanation is our reading of the difference.
""")
code(r"""
for seed in range(3):
    n_open, kept_values, one_head, _ = run(seed, weight_decay=0.0)
    print(f"no weight decay, seed {seed}: kept {n_open[-1]} heads, values {kept_values}")
""")

md(r"""
## 6. The real results, panel by panel (Figure 2)

**Retrieval (a, b).** The task needs $k^*$ heads by construction, the toy above at full size: 32 heads, one layer.
(a) Heads close until exactly $k^*$ remain, for $k^* = 2, 4, 8$. (b) The count does not move when the upkeep
changes, because any upkeep below the worth of one needed head leaves every needed head worth keeping and every
copy not. Only above that worth does it collapse, where the cost says it should.

**Induction (c, d).** Two attention-only layers. (c) Layer 2 closes to its one induction head, layer 1 keeps a
previous-token head and one backup, in all 10 seeds. (d) Dense models trained with only the listed heads: one layer
never solves the task, two layers with one head each always do. So 1 + 1 is the minimal circuit, and the rule kept it.

**Next character (e, f).** A small language model on Shakespeare. (e) It closes to 15 to 17 of 32 heads. (f) Its best
held-out loss equals the dense model's. There is no known right size here, so this shows the rule does not hurt a
real language model while it removes half its heads.

**Indirect object (g, h).** GPT-2 small, frozen, 144 heads. (g) The rule keeps 20 to 21 heads, 19 of them from the
26-head circuit Wang et al. found by hand, and every name mover. It closes the negative name movers, which push
against the answer. (h) So its accuracy matches the full model and its logit difference is higher.

**Greater-than (i, j).** The same GPT-2. (i) With 6 heads the model still puts its probability on later years, the
same pattern as the full model. (j) The 6 heads are as accurate as the 7 heads Hanna et al. published, 5 of which
they share.

The cell below recomputes the retrieval numbers of Figure 2a and Table 1 from the result files.
""")
code(r"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
src = open(os.path.join(ROOT, "experiments", "figure_neuroai.py"), encoding="utf-8").read().split("SIMPLE = ")[0]
src = src.replace("os.path.dirname(os.path.abspath(__file__))", repr(os.path.join(ROOT, "experiments")))
exec(src)
for name, kw in (("ours", RULE), ("Michel et al.", dict(supply="prune")),
                 ("ZipLM-style", {**RULE, "oneshot": 1, "budget_hold_frac": 0.3}),
                 ("no re-fit", {**RULE, "local_value": "ablate"}), ("no fade", {**RULE, "taper": 0})):
    ex, ok, n = score(kw)
    print(f"{name:14s} exact count {ex}/{n}, stayed solved {ok}/{n}")
""")

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = os.path.join(HERE, "algorithm_by_hand.ipynb")
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": HERE}}).execute()
nbformat.write(nb, out)
print("wrote", out)
