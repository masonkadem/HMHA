# Readability Review & Suggested Edits (`self_sizing_transformers.tex`)

> **4-Page Budget Note:** In the compiled `self_sizing_transformers.pdf`, `Limitations` ends ~2–3 lines above the bottom of Page 4. Every rewrite below is engineered to be **line-count neutral (or slightly shorter)** while substantially lowering cognitive load.

---

## 1. Style Target: *Attention Is All You Need* + Two Tailored Adjustments

Aiming for **Vaswani et al. (2017)** is an excellent target for **Section 2 (Hemodynamic Attenuation)** and **Section 3 (Benchmark)**. What makes *Attention Is All You Need* effortless to read on a first pass is three habits:
1. **Concept -> Clean Equation -> Why It Matters:** Every block states what a mechanism *does* in plain English first, displays one uncluttered equation, and immediately explains the design choice behind each piece (just as Vaswani et al. explain why they scale by $1/\sqrt{d_k}$ right after writing scaled dot-product attention).
2. **Strict Notation Diet:** Define index sets once without repeating `($h \in [H]$)` on every noun; give variables English names before or inside equations; never repeat pseudocode line-by-line in inline math when `Algorithm 1` sits in the adjacent column.
3. **Self-Contained Paragraphs:** Readers should never have to hold 35 words of setup parentheticals in working memory before reaching a sentence's main verb.

**Where a slightly broader blend works even better for *this* paper:**
Unlike Vaswani et al. (an 11-page pure architecture paper), `self_sizing_transformers.tex` is a **4-page NeuroAI + mechanistic interpretability** paper with a biological principle and a theoretical guarantee. Combining **Vaswani et al.** in Methods with **He et al. (*ResNet* / *MAE*)** in Abstract/Intro/Results—short declarative *Question -> Setup -> Number -> Takeaway* sentences, and translating the vascular metaphor cleanly into ML terms at the end of the Introduction—gives you maximum clarity throughout.

---

## 2. Priority Area: `Hemodynamic Attenuation` (lines 75–148)

### Why this section currently feels dense
1. **No top-level mental map:** Section 2 dives straight into index notation (`In an attention layer with $H$ heads indexed by $h\in [H]=\{1,\dots,H\}$...`) before naming the two core mechanisms (*collateral valuation* and *gradual fading*) that structure Table 1 and Proposition 1. Furthermore, in `self_sizing_transformers.pdf` (bottom of p. 2 -> p. 3), that opening sentence is split mid-phrase across a page break *and* two floats (Table 1 and Figure 3).
2. **Apparent gate contradiction (line 81):** Saying `$g=(g_1,\dots,g_H)$ is held fixed` and two sentences later `stepping down by $1/\tau$ per step` makes readers pause. What you mean is that gates are **non-trainable** (updated by a deterministic schedule rather than gradients, unlike $L_0$ or differentiable gates).
3. **Buried twin/copy punchline (lines 99–110):** `Collateral value` starts with validation-batch timing, states subset monotonicity three times (`$S\setminus\{h\}\subset S$`, `$L^\ast(S\setminus\{h\})\ge L^\ast(S)$`, `with reversed order so both are non-negative`, and `$\ge 0$`), discusses matrix-inverse complexity, OBS, ZipLM, and cross-entropy logits—and only on the *last line* reveals why the quantity is called collateral value (`If two open heads output the same signal ($O_i=O_j$)... giving $v_i=0$`). Moving the twin insight right under the definition of $v_h$ makes the equation click instantly.
4. **Single-layer vs. multi-layer tension (lines 101–110):** Line 102 defines $L^\ast(A)$ as *always* solved in closed form by linear least squares on $L_{\mathrm{val}}$, which is exact for a single squared-loss layer, whereas line 110 describes a readout logit-matching approximation for multi-layer cross-entropy models. Framing the multi-layer version explicitly as a fast readout approximation removes this friction.
5. **Prose duplicating Algorithm 1 (line 112):** Defining $h^-$, $h^+$, $S\leftarrow S\setminus\{h^-\}$, and $S\leftarrow S\cup\{h^+\}$ in inline prose repeats lines 7–10 of Algorithm 1 (which sits right next to it on p. 3) while omitting *why* reopening uses $2\kappa$ (hysteresis against oscillation—which was in `main_simple.tex` line 97 and got cut).
6. **78-word single sentence in Proposition 1b (line 140):** Part (b) packs 14 math expressions and 4 parentheticals into one sentence, hiding its clean result: fading shrinks the $\Delta_r/m^2$ abrupt-removal shock by $1/((m-1)\eta\tau)^2$—**quadratically in $\tau$**.

---

### Paragraph-by-Paragraph Comparison (Section 2)

#### 2A. Overview + Gated Multi-Head Attention (lines 75–97)

**Current:**
```latex
\section{Hemodynamic Attenuation}

\paragraph{Gated multi-head attention.} Hemodynamic attenuation prunes attention heads during training. In an attention layer with $H$ heads indexed by $h\in [H]=\{1,\dots,H\}$, each head's attention output $O_h\in\mathbb{R}^{n\times d_k}$ and output projection $W_O^h\in\mathbb{R}^{d_k\times d_{\mathrm{model}}}$ are scaled by a gate $g_h\in[0,1]$,
\[
\hat{T}=\textstyle\sum_{h=1}^H g_h\, O_h W_O^h .
\]
Let $\theta$ collect all trainable model weights (queries, keys, values and $\{W_O^h\}_{h=1}^H$). At every training step $t$, $\theta$ updates by gradient descent on the training loss $L_{\mathrm{train}}(\theta,g)$ while $g=(g_1,\dots,g_H)$ is held fixed. Each head $h\in [H]$ is in one of three states (Figure~\ref{fig:states}), \emph{open} ($h\in S$ with $g_h=1$, where $S\subseteq [H]$ is the active set), \emph{closing} ($h\notin S$ with $0<g_h<1$, stepping down by $1/\tau$ per step), or \emph{closed} ($h\notin S$ with $g_h=0$, contributing zero output and receiving zero gradient).
```

**Suggested:**
```latex
\section{Hemodynamic Attenuation}

Hemodynamic attenuation sizes attention during training using two mechanisms: \emph{collateral valuation}, which scores each head after the remaining heads linearly compensate, and \emph{gradual fading}, which closes redundant heads slowly enough for gradient descent to absorb their work.

\paragraph{Gated multi-head attention.}
In an attention layer with $H$ heads indexed by $[H]=\{1,\dots,H\}$, each head's attention output $O_h\in\mathbb{R}^{n\times d_k}$ and output projection $W_O^h\in\mathbb{R}^{d_k\times d_{\mathrm{model}}}$ are scaled by a non-trainable gate $g_h\in[0,1]$ to form the layer output
\[
\hat{T}=\textstyle\sum_{h=1}^H g_h\, O_h W_O^h .
\]
At each step $t$, model weights $\theta$ update by gradient descent on $L_{\mathrm{train}}(\theta,g)$; the gates $g=(g_1,\dots,g_H)$ receive no gradients and follow a deterministic schedule. An active set $S\subseteq [H]$ places each head in one of three states (Figure~\ref{fig:states}): \emph{open} ($h\in S$, $g_h=1$ at steady state), \emph{closing} ($h\notin S$, $0<g_h<1$, decaying by $1/\tau$ per step), or \emph{closed} ($h\notin S$, $g_h=0$). Because a closed head contributes zero output and receives zero gradient, a layer with $k$ open and $H-k$ closed heads runs identically to a $k$-head layer.
```

---

#### 2B. Collateral Value (lines 99–110)

**Current:**
```latex
\paragraph{Collateral value.} Every $c$ training steps, we hold $\theta$ fixed and score heads on a validation batch without running gradient steps or modifying $\theta$. For any subset $A\subseteq [H]$, let
\[
L^\ast(A)=\min_{\{\tilde{W}_O^h\}_{h\in A}} L_{\mathrm{val}}\bigl(\textstyle\sum_{h\in A} O_h \tilde{W}_O^h\bigr)
\]
be the minimum validation loss when $\tilde{W}_O^h$ is solved analytically in closed form by linear least squares with $O_h$ fixed. Since $S\setminus\{h\}\subset S\subset S\cup\{h\}$, minimum loss satisfies $L^\ast(S\setminus\{h\})\ge L^\ast(S)\ge L^\ast(S\cup\{h\})$. Each open head has a removal value $v_h$ and each closed head has an addition gain $u_h$ (with reversed order so both are non-negative),
\[
\begin{aligned}
v_h &= L^\ast(S\setminus\{h\})-L^\ast(S)\ge 0 &&\text{for } h\in S,\\[-2pt]
u_h &= L^\ast(S)-L^\ast(S\cup\{h\})\ge 0 &&\text{for } h\notin S.
\end{aligned}
\]
With squared loss, all $v_h$ and $u_h$ follow in closed form from one matrix inverse of size $|S|d_k$, matching the head-level Optimal Brain Surgeon score \citep{obs} used post-training in ZipLM \citep{ziplm}. In multi-layer cross-entropy models, we set $g_h=0$ for each $h\in S$ in turn on the validation batch, fit the final linear readout by least squares to the current logits, and set $v_h$ to the rise in cross-entropy loss. If two open heads output the same signal ($O_i=O_j$), the survivor absorbs its twin's weight in $L^\ast(S\setminus\{i\})$, giving $v_i=0$.
```

**Suggested:**
```latex
\paragraph{Collateral value.}
Zeroing a gate in isolation overstates the worth of duplicates, because nothing adjusts to replace the removed head. Instead, every $c$ steps we hold $\theta$ fixed on a validation batch and measure the best loss achievable by a subset $A\subseteq [H]$ after re-fitting only its output projections:
\[
L^\ast(A)=\min_{\{\tilde{W}_O^h\}_{h\in A}} L_{\mathrm{val}}\bigl(\textstyle\sum_{h\in A} O_h \tilde{W}_O^h\bigr).
\]
Because adding heads can only lower $L^\ast$, we define each open head's \emph{removal value} $v_h$ and closed head's \emph{addition gain} $u_h$ as
\[
\begin{aligned}
v_h &= L^\ast(S\setminus\{h\})-L^\ast(S)\ge 0 &&\text{for } h\in S,\\[-2pt]
u_h &= L^\ast(S)-L^\ast(S\cup\{h\})\ge 0 &&\text{for } h\notin S.
\end{aligned}
\]
If two open heads output the same signal ($O_i=O_j$), the survivor absorbs its twin's projection ($\tilde{W}_O^j=W_O^j+W_O^i$) in $L^\ast(S\setminus\{i\})$, giving $v_i=0$; only a head whose output the remaining heads cannot reconstruct has $v_h>0$. Under squared loss, $\tilde{W}_O^h$ is solved by linear least squares and all $\{v_h,u_h\}$ come in closed form from one $|S|d_k\times |S|d_k$ matrix inverse, matching the head-level Optimal Brain Surgeon score \citep{obs} used post-training in ZipLM \citep{ziplm}. In multi-layer cross-entropy models, we approximate this re-fit at the final linear readout: for each $h\in S$, we run a forward pass with $g_h=0$, fit the readout to the current logits by least squares, and set $v_h$ to the resulting rise in cross-entropy loss.
```

---

#### 2C. Schedule, Algorithm 1 Input, and Proposition 1 (lines 112–148)

**Current:**
```latex
\paragraph{Schedule.} Algorithm~\ref{alg:rule} gives the training loop. Every head $h\in [H]$ starts in $S$ with $g_h=1$. After $t_0$ warm-up steps ($10\%$ of training), every $c=25$ steps we compute $\{v_h\}_{h\in S}$ and $\{u_h\}_{h\notin S}$ and change $S$ by at most one head so twins are never removed together. With $h^-=\arg\min_{h\in S} v_h$ and $h^+=\arg\max_{h\notin S} u_h$, we set $S\leftarrow S\setminus\{h^-\}$ if $v_{h^-}<\kappa$ and $|S|>1$, or else set $S\leftarrow S\cup\{h^+\}$ if $u_{h^+}>2\kappa$. At every step $t$, each gate $g_h$ ($h\in [H]$) moves by $1/\tau$ ($\tau=100$) toward $1$ if $h\in S$ and $0$ if $h\notin S$. The upkeep $\kappa$ is a fixed fraction of chance-level loss $\Ltriv$ ($3\%$ on retrieval and induction, $1\%$ elsewhere). With $\{O_h\}_{h=1}^H$ fixed, each check descends Murray's cost $J(S)=L^\ast(S)+\kappa|S|$ (Figure~\ref{fig:hero}d) by forward--backward selection \citep{pudil1994floating,zhang2011foba}.
...
\begin{proposition}\label{prop1}
Let $[H]$ partition into $\kstar$ groups $G_1,\dots,G_{\kstar}$ with fixed outputs $O_h=F_r$ for $h\in G_r$ and group removal loss $\Delta_r=L^\ast([H]\setminus G_r)-L^\ast([H])>0$.
\textbf{(a)}\ Any copy $h\in S\cap G_r$ with $|S\cap G_r|\ge 2$ has $v_h=0$, stopping Algorithm~\ref{alg:rule} at $|S|=\kstar$ ($|S\cap G_r|=1$) for $0<\kappa<\min_r\Delta_r$.
\textbf{(b)}\ Under $L=\mathbb{E}\|\hat{T}-T\|_F^2/2$ with orthonormal $\{F_r\}$ and optimal group weights $\{W_r^\star\}$ ($\hat{T}^\star=\sum_r F_r W_r^\star$), if $m\ge 2$ open heads in $G_r$ share $W_O^h=W_r^\star/m$, removing head $1\in G_r$ without re-fit or at $\tau=1$ adds $\Delta_r/m^2$ to $L$, whereas fading $g_1(t)=1-t/\tau$ ($W_O^1$ fixed) while the $m-1$ open heads take gradient steps at rate $\eta\le 1/(m-1)$ keeps $L(t)-L^\ast([H])\le\Delta_r/(m(m-1)\eta\tau)^2$ for $0\le t\le\tau$.
\end{proposition}
```

**Suggested:**
```latex
\paragraph{Schedule.}
Algorithm~\ref{alg:rule} gives the training loop. All heads start open ($S=[H]$, $g_h=1$). After $t_0$ warm-up steps ($10\%$ of training), we score heads every $c=25$ steps and update $S$ by at most one head per check, so twins are never pruned together: once one closes, its survivor becomes unique. We close the lowest-value open head if $v_h<\kappa$ (keeping $|S|\ge 1$), and otherwise reopen the highest-gain closed head if $u_h>2\kappa$, where the $2\kappa$ bar prevents oscillation. At every step, gates move by $1/\tau$ ($\tau=100$) toward $1$ for $h\in S$ and $0$ for $h\notin S$. The upkeep $\kappa$ is a fixed fraction of chance-level loss $\Ltriv$ ($3\%$ on retrieval and induction, $1\%$ elsewhere). With $\{O_h\}$ fixed, each check takes a forward--backward selection step \citep{pudil1994floating,zhang2011foba} on Murray's cost $J(S)=L^\ast(S)+\kappa|S|$ (Figure~\ref{fig:hero}d).

% In Algorithm 1 line 118, make inputs self-documenting:
\REQUIRE $H$ heads, upkeep $\kappa$, warm-up $t_0$, interval $c$, fade $\tau$

\begin{proposition}\label{prop1}
Suppose $[H]$ partitions into $\kstar$ groups $G_1,\dots,G_{\kstar}$ with fixed outputs $O_h=F_r$ ($h\in G_r$) and group worth $\Delta_r=L^\ast([H]\setminus G_r)-L^\ast([H])>0$.
\textbf{(a) Exact count.}\ Any redundant copy ($h\in S\cap G_r$, $|S\cap G_r|\ge 2$) has $v_h=0$, whereas a sole survivor has $v_h=\Delta_r$, stopping Algorithm~\ref{alg:rule} at $|S|=\kstar$ ($|S\cap G_r|=1$) for any $0<\kappa<\min_r\Delta_r$.
\textbf{(b) Smooth handover.}\ Under $L=\tfrac{1}{2}\mathbb{E}\|\hat{T}-T\|_F^2$ with orthonormal $\{F_r\}$, optimal group weights $W_r^\star$, and $m\ge 2$ open copies in $G_r$ sharing $W_O^h=W_r^\star/m$, dropping head $1\in G_r$ abruptly ($\tau=1$, no re-fit) spikes loss by $\Delta_r/m^2$. Fading $g_1(t)=1-t/\tau$ ($W_O^1$ fixed) while the $m-1$ survivors take gradient steps at rate $\eta\le 1/(m-1)$ shrinks this spike quadratically in $\tau$, keeping $L(t)-L^\ast([H])\le \frac{\Delta_r}{m^2}\cdot\frac{1}{((m-1)\eta\tau)^2}$ for $0\le t\le\tau$.
\end{proposition}
\begin{proof}
For (a), shifting weight onto a copy leaves $\sum_{j\in S}O_j\tilde{W}_O^j$ unchanged ($v_h=0<\kappa$), whereas $|S\cap G_r|=1$ gives $v_h=\Delta_r>\kappa$ and closed copies have $u_h=0$. For (b), $\|W_r^\star\|_F^2=2\Delta_r$, so dropping $W_O^1=W_r^\star/m$ adds $\tfrac{1}{2}\|W_O^1\|_F^2=\Delta_r/m^2$. For the weight deficit $E_t=g_1(t)W_O^1+\sum_{j=2}^m W_O^j(t)-W_r^\star$ ($E_0=0$), gradient steps give
\[
E_{t+1}=\underbrace{(1-(m-1)\eta)E_t}_{\textrm{remaining deficit}}-\underbrace{W_O^1/\tau}_{\textrm{fade step}},
\]
so $\|E_t\|_F\le\|W_O^1\|_F/((m-1)\eta\tau)$ and $L(t)-L^\ast([H])=\tfrac{1}{2}\|E_t\|_F^2$.
\end{proof}
```

---

### Full Drop-In Section 2 (Ready to Paste, Including Float Placement Fix)

```latex
\section{Hemodynamic Attenuation}

Hemodynamic attenuation sizes attention during training using two mechanisms: \emph{collateral valuation}, which scores each head after the remaining heads linearly compensate, and \emph{gradual fading}, which closes redundant heads slowly enough for gradient descent to absorb their work.

\paragraph{Gated multi-head attention.}
In an attention layer with $H$ heads indexed by $[H]=\{1,\dots,H\}$, each head's attention output $O_h\in\mathbb{R}^{n\times d_k}$ and output projection $W_O^h\in\mathbb{R}^{d_k\times d_{\mathrm{model}}}$ are scaled by a non-trainable gate $g_h\in[0,1]$ to form the layer output
\[
\hat{T}=\textstyle\sum_{h=1}^H g_h\, O_h W_O^h .
\]
At each step $t$, model weights $\theta$ update by gradient descent on $L_{\mathrm{train}}(\theta,g)$; the gates $g=(g_1,\dots,g_H)$ receive no gradients and follow a deterministic schedule. An active set $S\subseteq [H]$ places each head in one of three states (Figure~\ref{fig:states}): \emph{open} ($h\in S$, $g_h=1$ at steady state), \emph{closing} ($h\notin S$, $0<g_h<1$, decaying by $1/\tau$ per step), or \emph{closed} ($h\notin S$, $g_h=0$). Because a closed head contributes zero output and receives zero gradient, a layer with $k$ open and $H-k$ closed heads runs identically to a $k$-head layer.

\paragraph{Collateral value.}
Zeroing a gate in isolation overstates the worth of duplicates, because nothing adjusts to replace the removed head. Instead, every $c$ steps we hold $\theta$ fixed on a validation batch and measure the best loss achievable by a subset $A\subseteq [H]$ after re-fitting only its output projections:
\[
L^\ast(A)=\min_{\{\tilde{W}_O^h\}_{h\in A}} L_{\mathrm{val}}\bigl(\textstyle\sum_{h\in A} O_h \tilde{W}_O^h\bigr).
\]
Because adding heads can only lower $L^\ast$, we define each open head's \emph{removal value} $v_h$ and closed head's \emph{addition gain} $u_h$ as
\[
\begin{aligned}
v_h &= L^\ast(S\setminus\{h\})-L^\ast(S)\ge 0 &&\text{for } h\in S,\\[-2pt]
u_h &= L^\ast(S)-L^\ast(S\cup\{h\})\ge 0 &&\text{for } h\notin S.
\end{aligned}
\]
If two open heads output the same signal ($O_i=O_j$), the survivor absorbs its twin's projection ($\tilde{W}_O^j=W_O^j+W_O^i$) in $L^\ast(S\setminus\{i\})$, giving $v_i=0$; only a head whose output the remaining heads cannot reconstruct has $v_h>0$. Under squared loss, $\tilde{W}_O^h$ is solved by linear least squares and all $\{v_h,u_h\}$ come in closed form from one $|S|d_k\times |S|d_k$ matrix inverse, matching the head-level Optimal Brain Surgeon score \citep{obs} used post-training in ZipLM \citep{ziplm}. In multi-layer cross-entropy models, we approximate this re-fit at the final linear readout: for each $h\in S$, we run a forward pass with $g_h=0$, fit the readout to the current logits by least squares, and set $v_h$ to the resulting rise in cross-entropy loss.

\begin{figure}[t]
\centering
\begin{tikzpicture}[font=\small, node distance=9mm,
  st/.style={draw, line width=0.8pt, minimum width=18.5mm, minimum height=7.8mm, inner sep=2pt, align=center},
  ar/.style={-{Latex[length=2.5mm,width=2.1mm]}, line width=1.1pt}]
\node[st, fill=red!10] (o) {open\\[-1pt]{\scriptsize $h\in S,\ g_h=1$}};
\node[st, right=of o] (c) {closing\\[-1pt]{\scriptsize $h\notin S,\ g_h\downarrow$}};
\node[st, fill=black!8, right=of c] (x) {closed\\[-1pt]{\scriptsize $h\notin S,\ g_h=0$}};
\draw[ar] (o) -- node[above, font=\scriptsize] {$v_h<\kappa$} (c);
\draw[ar] (c) -- node[above, font=\scriptsize] {$\tau$ steps} (x);
\draw[ar] (x.south) -- ++(0,-3.5mm) -| node[pos=0.25, below, font=\scriptsize] {reopen if $u_h>2\kappa$} (o.south);
\end{tikzpicture}
\caption{State transitions of head $h\in [H]$. Removing $h$ from $S$ fades $g_h$ toward $0$ at $1/\tau$ per step; re-adding $h$ ramps $g_h$ back to $1$.}
\label{fig:states}
\end{figure}

\paragraph{Schedule.}
Algorithm~\ref{alg:rule} gives the training loop. All heads start open ($S=[H]$, $g_h=1$). After $t_0$ warm-up steps ($10\%$ of training), we score heads every $c=25$ steps and update $S$ by at most one head per check, so twins are never pruned together: once one closes, its survivor becomes unique. We close the lowest-value open head if $v_h<\kappa$ (keeping $|S|\ge 1$), and otherwise reopen the highest-gain closed head if $u_h>2\kappa$, where the $2\kappa$ bar prevents oscillation. At every step, gates move by $1/\tau$ ($\tau=100$) toward $1$ for $h\in S$ and $0$ for $h\notin S$. The upkeep $\kappa$ is a fixed fraction of chance-level loss $\Ltriv$ ($3\%$ on retrieval and induction, $1\%$ elsewhere). With $\{O_h\}$ fixed, each check takes a forward--backward selection step \citep{pudil1994floating,zhang2011foba} on Murray's cost $J(S)=L^\ast(S)+\kappa|S|$ (Figure~\ref{fig:hero}d).

\begin{algorithm}[t]
\caption{Hemodynamic attenuation}
\label{alg:rule}
\begin{algorithmic}[1]
\REQUIRE $H$ heads, upkeep $\kappa$, warm-up $t_0$, interval $c$, fade $\tau$
\STATE $S \leftarrow [H]$,\ \ $g_h \leftarrow 1,\ \ \forall h\in [H]$ \hfill $\triangleright$ all open
\FOR{$t = 1, 2, \dots$}
\STATE $\theta \leftarrow \theta - \eta\nabla_\theta L_{\mathrm{train}}(\theta,g)$ \hfill $\triangleright$ weight step
\IF{$t > t_0$ and $c$ divides $t$}
\STATE $v_h \leftarrow L^\ast(S\setminus\{h\})-L^\ast(S),\ \ \forall h\in S$ \hfill $\triangleright$ value
\STATE $u_h \leftarrow L^\ast(S)-L^\ast(S\cup\{h\}),\ \ \forall h\notin S$ \hfill $\triangleright$ gain
\IF{$\min_{h\in S} v_h<\kappa$ and $|S|>1$}
\STATE $S \leftarrow S\setminus\{\arg\min_{h\in S} v_h\}$ \hfill $\triangleright$ close
\ELSIF{$\max_{h\notin S} u_h>2\kappa$}
\STATE $S \leftarrow S\cup\{\arg\max_{h\notin S} u_h\}$ \hfill $\triangleright$ reopen
\ENDIF
\ENDIF
\STATE $g_h\leftarrow\min(1,g_h+\tfrac{1}{\tau}),\ \ \forall h\in S$ \hfill $\triangleright$ restore
\STATE $g_h\leftarrow\max(0,g_h-\tfrac{1}{\tau}),\ \ \forall h\notin S$ \hfill $\triangleright$ fade
\ENDFOR
\end{algorithmic}
\end{algorithm}

\begin{proposition}\label{prop1}
Suppose $[H]$ partitions into $\kstar$ groups $G_1,\dots,G_{\kstar}$ with fixed outputs $O_h=F_r$ ($h\in G_r$) and group worth $\Delta_r=L^\ast([H]\setminus G_r)-L^\ast([H])>0$.
\textbf{(a) Exact count.}\ Any redundant copy ($h\in S\cap G_r$, $|S\cap G_r|\ge 2$) has $v_h=0$, whereas a sole survivor has $v_h=\Delta_r$, stopping Algorithm~\ref{alg:rule} at $|S|=\kstar$ ($|S\cap G_r|=1$) for any $0<\kappa<\min_r\Delta_r$.
\textbf{(b) Smooth handover.}\ Under $L=\tfrac{1}{2}\mathbb{E}\|\hat{T}-T\|_F^2$ with orthonormal $\{F_r\}$, optimal group weights $W_r^\star$, and $m\ge 2$ open copies in $G_r$ sharing $W_O^h=W_r^\star/m$, dropping head $1\in G_r$ abruptly ($\tau=1$, no re-fit) spikes loss by $\Delta_r/m^2$. Fading $g_1(t)=1-t/\tau$ ($W_O^1$ fixed) while the $m-1$ survivors take gradient steps at rate $\eta\le 1/(m-1)$ shrinks this spike quadratically in $\tau$, keeping $L(t)-L^\ast([H])\le \frac{\Delta_r}{m^2}\cdot\frac{1}{((m-1)\eta\tau)^2}$ for $0\le t\le\tau$.
\end{proposition}
\begin{proof}
For (a), shifting weight onto a copy leaves $\sum_{j\in S}O_j\tilde{W}_O^j$ unchanged ($v_h=0<\kappa$), whereas $|S\cap G_r|=1$ gives $v_h=\Delta_r>\kappa$ and closed copies have $u_h=0$. For (b), $\|W_r^\star\|_F^2=2\Delta_r$, so dropping $W_O^1=W_r^\star/m$ adds $\tfrac{1}{2}\|W_O^1\|_F^2=\Delta_r/m^2$. For the weight deficit $E_t=g_1(t)W_O^1+\sum_{j=2}^m W_O^j(t)-W_r^\star$ ($E_0=0$), gradient steps give
\[
E_{t+1}=\underbrace{(1-(m-1)\eta)E_t}_{\textrm{remaining deficit}}-\underbrace{W_O^1/\tau}_{\textrm{fade step}},
\]
so $\|E_t\|_F\le\|W_O^1\|_F/((m-1)\eta\tau)$ and $L(t)-L^\ast([H])=\tfrac{1}{2}\|E_t\|_F^2$.
\end{proof}
```

---

## 3. Five Subtle Consistency & Layout Catches

1. **Table 1 caption vs. Section 3 definition (line 71 vs. line 157):**
   - Table 1 caption says: `Exact count means the run ended with \kstar heads`
   - Section 3 says: `\emph{Exact count} means |S|=\kstar over the final 40% of training`
   - **Fix:** Update Table 1's caption to `|S|=\kstar over the final 40% of training`.
2. **Michel et al. description vs. `0/30 stayed solved` (line 163 vs. Table 1):**
   - Line 163 says Michel et al. `"iteratively prune the lowest gate-gradient head once trained while the task stays solved."` A careful reader looking at `0/30 stayed solved` in Table 1 will wonder how a rule that prunes *while the task stays solved* fails `stayed solved` in all 30 runs.
   - **Fix:** Clarify in 5 words that it prunes *until* a removal breaks the solved bar (and then restores the last head)—that overshoot is why loss leaves the solved range (`0/30`).
3. **Figure 3 caption vs. Algorithm 1 line 13 (line 95 vs. line 131):**
   - Figure 3 caption says `adding h back to S restores g_h to 1`, which sounds instantaneous, whereas Algorithm 1 line 13 (`min(1, g_h + 1/\tau)`) ramps $g_h$ back to $1$ at rate $1/\tau$ per step.
   - **Fix:** Change Figure 3 caption to `Removing h from S fades g_h toward 0 at 1/\tau per step; re-adding h ramps g_h back to 1.`
4. **Figure 2 row order vs. Results section order (line 50 vs. lines 161–173):**
   - Figure 2 (`fig_scorecard4.pdf`) orders rows as: **(a,b) Retrieval -> (c,d) Induction -> (e,f) Next character -> (g,h) Indirect object -> (i,j) Greater-than** (grouping the 3 trained-from-scratch models first, then the 2 frozen GPT-2 tasks).
   - In `Results`, `A language model` comes *after* `GPT-2 small`, so figure references jump `2a,b -> 2c,d -> 2g,h -> 2i,j -> 2e,f`.
   - **Optional structural win:** Moving the 5-line language-model paragraph right above `GPT-2 small` makes the prose follow Figure 2 strictly top-to-bottom (`a` through `j`) and cleanly separates *training from scratch* from *frozen-model circuit discovery*.
5. **Page 2 -> Page 3 float split:**
   - Moving `\begin{figure}[t]` (Figure 3, currently at line 83) down to right above `\paragraph{Schedule.}` prevents Figure 3 from stacking directly under Table 1 in Page 3's left column while `Gated multi-head attention` is mid-sentence.

---

## 4. Edits Across the Rest of the Paper

### Abstract (lines 37–39)
- **Issues:** Passive phrasing (`is valued after the other heads compensate`); `known ... known` repetition and `ran did` double verb; a 48-word GPT-2 sentence with two parentheticals; tangled closing transition (`When every head that another can replace has closed...`).
- **Suggested:**
```latex
\begin{abstract}
A neural network learns its weights, but its size is chosen by hand. We show that a transformer can set its own number of attention heads during training. Our method, hemodynamic attenuation, borrows the principle by which the brain sizes its blood supply, where vessels carrying little flow regress. Each attention head pays a fixed upkeep; we measure its value after the remaining heads linearly adjust to replace it, and gradually close any head whose saved loss falls below that upkeep. On a synthetic retrieval task where the minimal head count is set by construction, the method kept the exact count in 29 of 30 runs while keeping the task solved—a bar none of the baselines met. Trained from scratch on two-layer induction, it kept the known induction circuit plus one backup head in 10 of 10 runs; on character-level language modeling, it closed half of its 32 heads, matched the dense model's best loss, and overfit less. Applied to frozen GPT-2 small, it isolated 20--21 of 144 heads on indirect-object identification (19 in the 26-head hand-mapped circuit) at matching accuracy and 121--124\% of full-model logit difference, and 6 heads on greater-than (5 in the 7-head published circuit) at 99--100\% accuracy. Once every replaceable head closes, what remains is the circuit the task runs on. Sizing attention to a task and finding its circuit become the same step.
\end{abstract}
```

### Introduction (lines 55–66)
- **Issues:** Line 57 packs three distinct critiques of prior pruning into one 52-word sentence. In line 60, explicitly connecting *both* biological features (*collaterals* and *gradual regression*) to your *two* algorithmic pillars (*re-fitting* and *fading*) sets up Section 2 much more cleanly. Line 64 has a choppy triple-comma clause (`on which, of the methods we ran, only ours...`).
- **Suggested:**
```latex
\section{Introduction}

Transformers train with a fixed number of attention heads, yet most heads can be removed after training with little loss \citep{michel2019sixteen,voita2019analyzing,kadem2026interpreting}, and many act as backups that take over when others are ablated \citep{wang2023interpretability,mcgrath2023hydra}. How many heads does a task actually need, and which ones? Existing pruning methods (Table~\ref{tab:related}) struggle to answer this for two reasons. First, they require a target sparsity \citep{zhu2017prune}, stopping threshold \citep{michel2019sixteen,conmy2023towards}, or gate penalty \citep{voita2019analyzing,li2021differentiable,nam2025chg}, making size an input hyperparameter rather than an outcome. Second, most act only after training or score heads without letting remaining heads compensate, so redundant copies look as valuable as unique heads. Circuit benchmarks do not test this either, because they compile known circuits directly into minimal models with no redundant heads \citep{lindner2023tracr,gupta2024interpbench}.

Brain blood flow solves an analogous sizing problem. Cerebral vessels sense local demand and adjust their diameter \citep{iadecola2017nvu}: underused vessels regress gradually \citep{korn2015pruning}, while tissue survives vessel loss whenever collaterals supply its territory. \citet{murray1926} showed that vessel width balances pumping work, which falls as a vessel widens, against metabolic upkeep, which grows with vessel volume. By analogy, we trade task loss against a fixed upkeep per open head, valuing each head after collateral heads re-fit and fading low-value heads gradually (Figure~\ref{fig:hero}):
\begin{itemize}
\item \textbf{Hemodynamic attenuation:} a training rule that fades out any head whose post-compensation value falls below a fixed upkeep (Algorithm~\ref{alg:rule}).
\item \textbf{A ground-truth sizing benchmark:} a retrieval task with a known minimal head count, where only our method recovered the exact count without disrupting performance (Table~\ref{tab:related}).
\item \textbf{Circuit recovery:} automatic recovery of the two-layer induction circuit from scratch and compact subcircuits for two tasks in frozen GPT-2 small (Figure~\ref{fig:results}).
\end{itemize}
```

### Section 3: Retrieval Benchmark (lines 150–158)
- **Issues:** Never states that items $c_j$ are independent random vectors or that the loss is squared error (MSE), both of which are what make Eq. (1) $L^\ast(k) = (1-k/R)\Ltriv$ immediately obvious; `"which trained models confirm"` reads oddly right after stating a theoretical minimum.
- **Suggested:**
```latex
\section{A Benchmark with a Known Minimal Circuit}

We adapt sparse retrieval \citep{sanford2023representational} so that performance is bottlenecked strictly by head count. A memory of $N=16$ slots holds independent random vectors $c_j$ ($j\in\{0,\dots,N-1\}$), redrawn per example. Given query position $p$, the model must output the concatenation of $R$ items at fixed offsets modulo $N$, $(c_{(p+\delta_1)\bmod N},\dots,c_{(p+\delta_R)\bmod N})$, under squared loss (Figure~\ref{fig:results}, top row). Because each head computes a single attention-weighted average per query, one head can capture at most one item's variance ($\Ltriv/R$). Retrieving $R$ items therefore requires $\kstar=R$ heads at distinct offsets, and $k\le R$ heads achieve minimum loss
\begin{equation}
L^\ast(k)=\left(1-k/R\right)\Ltriv ,
\label{eq:law}
\end{equation}
matching dense baselines trained at each $k$. By Proposition~\ref{prop1}a, each offset group has worth $\Delta_r=\Ltriv/R$ while duplicates have $v_h=0$, so any $0<\kappa<\Ltriv/R$ stops at $\kstar=R$ heads. We train a single cross-attention layer ($H=32$ heads, no MLP) for 4000 steps and mark the task solved below $0.02\,\Ltriv$. \emph{Exact count} requires $|S|=\kstar$ across the final 40\% of training; \emph{stayed solved} requires loss never to rebound above $0.02\,\Ltriv$.
```

### Section 4: Results (lines 159–173)
- **Issues:**
  - Comma splice in line 161 (`five tasks (Figure 2), retrieval...`).
  - Michel et al. `while the task stays solved` vs. `0/30` ambiguity (see Catch #2 above).
  - Dangling participle in `Induction` (`Training an attention-only model..., 1+1 heads suffice`).
  - 57-word opening sentence in `GPT-2 small` with two nested setup clauses before the main verb `chose`.
- **Suggested (shown reordered to match Figure 2 rows a–j; keep original paragraph order if preferred):**
```latex
\section{Results}

We evaluate hemodynamic attenuation on five tasks (Figure~\ref{fig:results}): three trained from scratch (retrieval, induction, character language modeling) and two circuits in frozen GPT-2 small.

\paragraph{Retrieval benchmark.}
Across $\kstar\in\{2,4,8\}$ (10 seeds each), our method kept $\kstar$ heads in 29 of 30 runs and stayed solved in all 30 (Figure~\ref{fig:results}a, Table~\ref{tab:related}). We compared three baselines in the same codebase: \citet{michel2019sixteen}, which prunes the smallest gate-gradient head after training until a removal breaks the solved bar (then restores the last head); ZipLM-style pruning \citep{ziplm}, which applies our score and upkeep once post-training without fading; and $L_0$ gating \citep{voita2019analyzing}, trained jointly with a penalty on open gates. None met both criteria: Michel et al.\ and ZipLM-style pruning spiked loss above the solved bar during removal, while $L_0$ gates missed $\kstar$ or failed to solve the task.

Exact recovery held across a tenfold range of $\kappa$ (Figure~\ref{fig:results}b): across 36 runs, all 18 with $\kappa<\Ltriv/R$ kept $\kstar$ heads and all 18 with $\kappa>\Ltriv/R$ collapsed to 1 head, confirming Proposition~\ref{prop1}a. Varying $\tau\in\{25,400\}$, $t_0\in\{5\%,25\%\}$, or $c\in\{10,50\}$ at $\kstar=4$ (3 seeds each) also hit $\kstar$ in all 18 runs (17 stayed solved).

\paragraph{Induction.}
In two-layer induction \citep{olsson2022}, a random 8-token block repeats later in the sequence; a layer-1 previous-token head marks each token with its predecessor so a layer-2 induction head can match that mark and copy the following token. In a two-layer attention-only model ($8$ heads per layer) trained from scratch on repeat tokens, $1+1$ heads suffice (Figure~\ref{fig:results}d). Our method converged to $2$ layer-1 heads and $1$ layer-2 head while staying solved in all 10 runs (Figure~\ref{fig:results}c). Disabling the kept layer-2 head cut repeat accuracy from 99.9\% to 1.9\%; the second layer-1 head serves as a functional backup, cutting repeat error from $1/8$ with either layer-1 head alone to $1/850$ with both.

\paragraph{Character language modeling.}
Trained from scratch on tiny Shakespeare \citep{karpathy2015char}, a 4-layer, 8-head-per-layer transformer kept 15--17 of 32 heads, matched the dense model's best validation loss (1.575--1.579 vs.\ 1.569--1.579 nats/char across 3 seeds), and curbed late overfitting after step 3000, finishing at 1.577--1.603 versus 1.614--1.626 (Figure~\ref{fig:results}e,f).

\paragraph{GPT-2 small.}
To test circuit selection without weight updates, we ran our forward--backward schedule on frozen GPT-2 small ($144$ heads), replacing closed heads with their mean output on three-name prompts \citep{wang2023interpretability}. On indirect-object identification, selecting heads on 300 prompts kept 20--21 heads and achieved $\ge 98\%$ accuracy on 1500 held-out prompts across 5 seeds (Figure~\ref{fig:results}g,h). Nineteen kept heads belong to the 26-head hand-mapped circuit—including every name mover—while all negative name movers closed, lifting logit difference to 121--124\% of the full model (vs.\ 85--88\% for the 26-head circuit). One-shot initial ranking of 20--21 heads reached at most 38\% accuracy, because active backups mask primary heads' value. On greater-than \citep{hanna2023greater}, the same $\kappa$ kept the exact same 6 heads across all 5 seeds at 99--100\% accuracy, sharing 5 with the 7-head published circuit (97--100\%, Figure~\ref{fig:results}i,j).
```

### Section 5: Discussion & Limitations (lines 174–181)
- **Issues:** Sentence 2 says `"Both components are required"` when Sentence 1 only named re-fitting (not fading). In `Limitations`, cross-entropy checks only run over *open* heads $|S|$ on a validation batch, so `"at most $H/c$ validation forward passes"` is more accurate than `"$H/c$ forward passes"`.
- **Suggested:**
```latex
\section{Discussion}

Collateral re-fitting and gradual fading work as a pair to isolate minimal task circuits during training (Table~\ref{tab:related}, Proposition~\ref{prop1}). Re-fitting ensures each head is valued only for what no other head can provide—without it, duplicates retain positive value (2 of 30 exact)—while fading gives open heads time to absorb a closing head's share without spiking loss (0 of 30 stayed solved without fade).

Closing redundant or opposing heads can also sharpen task behavior and generalization: pruning negative name movers raised GPT-2's indirect-object logit difference above the full model's with fewer heads than hand-mapping, and pruning half of tiny Shakespeare's heads curbed late overfitting. At larger scale, the same rule could isolate unknown or harmful circuits \citep{kadem2026interpreting}, reallocate capacity as task demand shifts, and reveal a shared core of heads across tasks.

\paragraph{Limitations.}
We sized only attention heads in small models, GPT-2 was frozen, and cross-entropy checks add at most $H/c$ validation forward passes per step (with no backward pass). Scaling to large language models is next.
```

### Captions (lines 44, 51, 71, 95)
- **Figure 1 (`readout` consistency + clearer `(b)`):**
  ```latex
  \caption{\textbf{Heads that save less than their upkeep close, as vessels carrying little flow regress.} \textbf{(a)} Brain vessels with little flow regress (dashed, schematic). \textbf{(b)} When a head closes and the readout re-fits, a twin takes over so a duplicate has value zero, whereas a unique head is kept. \textbf{(c)} Murray's law minimizes pumping work plus vascular upkeep. \textbf{(d)} Our rule minimizes task loss plus head upkeep until only needed heads remain.}
  ```
- **Figure 2 (quicker orientation):**
  ```latex
  \caption{\textbf{Hemodynamic attenuation across five tasks.} Each row shows the task, kept heads in red (published circuits outlined), and task metrics. Rows 1--3 train from scratch; rows 4--5 prune frozen GPT-2 small. \textbf{(d)} Dense baselines trained with fixed head counts per layer. \textbf{(f)} Dense validation loss overfits after step 3000. \textbf{(h, j)} Accuracy (solid) and logit or probability difference relative to the full model (hatched). \textbf{(i)} Predicted end-year probability given start year YY (darker = higher).}
  ```
- **Table 1 (align with Section 3 metric):**
  ```latex
  \caption{Comparison on the 30 retrieval runs ($\kstar\in\{2,4,8\}$), all run in our codebase. \emph{Exact count}: $|S|=\kstar$ over the final 40\% of training; \emph{stayed solved}: loss never rebounded above $0.02\,\Ltriv$ once solved.}
  ```
- **Figure 3 (align with Algorithm 1 line 13):**
  ```latex
  \caption{State transitions of head $h\in [H]$. Removing $h$ from $S$ fades $g_h$ toward $0$ at $1/\tau$ per step; re-adding $h$ ramps $g_h$ back to $1$.}
  ```
