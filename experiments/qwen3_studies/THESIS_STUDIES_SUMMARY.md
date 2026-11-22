# Hemodynamic Circuit Auditing and Repair (Plain-English Pilot Guide)

Every study below follows one simple template (**The Question**, **What We Did**, **What We Found**, **Why Put It in the Paper**, **Honest Caveat**), paired with three clean multi-panel figures.

---

## Study 4 (NEW FLAGSHIP). Sparse "Cognitive Core" vs. Executive Control and Language Fluency (`Qwen3-1.7B`, 100% Zero-Shot)
- **Figure:** `experiments/qwen3_studies/results/study4_cognitive_core_figure.png` (`.pdf`)
- **The Question.** Just like the human brain separates an automatic **Language Network** from a domain-general **Multiple-Demand Cognitive Core** (Duncan and Fedorenko), does a transformer self-organize a tiny shared core of attention heads needed across **all** hard reasoning and executive-control tasks while leaving fluent English untouched?
- **What We Did.** Using 100% zero-shot classical cognitive neuroscience prompts, we ran sequential causal hemodynamic pruning (`0.04`-nat upkeep) on **7 distinct tasks** (`A-not-B`, `Stroop`, `Math`, `Logic`, `Code`, `Multi-Hop`, and automatic `Fluency`), tested shared-head enrichment via a 1,000-trial permutation test, and measured causal ablations on held-out accuracy plus **unseen natural English prose perplexity (`OOD PPL`)**.
- **What We Found.**
  - **Massive non-random core (`p < 0.001`).** `64` heads appear in `>= 4/6` hard tasks (vs. `16.0` null), `22` in `>= 5/6` (vs. `1.9` null), and `7` in all `6/6` (vs. `0.1` null, `70x` above chance). All 15 pairwise overlaps among the 6 hard tasks had `p < 0.0002`.
  - **Mid-layer anatomical signature.** Subtracting Fluency leaves a **24-head Cognitive Core (`5.4%`)** located **100% inside Layers 0 to 17** (clustered at Layers 11 to 17, zero heads in Layers 18 to 27) sharing just `2` heads (`L12.H6`, `L13.H6`) with Anthropic's 31 Broadcast hubs.
  - **Three simultaneous causal double dissociations:**
    1. **24 Cognitive Core heads (`5.4%`) off:** Crushes 6-task cognitive mean (`100% -> 27.6%`; Stroop `10%`, Code `15%`, Logic `17%`, Math `20%`), while preserving **`92%` Fluency** and **untouched unseen English `OOD PPL` (`42.2` vs. `41.5`)**, outperforming 24 matched random same-layer heads in *both* directions (random = `53.3%` Cog, worse `62%` Fluency, worse `47.7` PPL).
    2. **18 Exec Core heads (`A-not-B & Stroop \ Fluency`, `4.0%`) off:** Crushes `A-not-B` (`20%`) and `Stroop` (`5%`), while leaving **`Math` at `100%` (zero drop)**, `Fluency` at `85%`, and `OOD PPL` intact (`42.2`).
    3. **80 Fluency-only heads vs. 31 Broadcast heads:** Fluency-only crashes `Fluency` (`0%`) and `OOD PPL` (`69.2`) while leaving `Math` (`95%`) and `Code` (`75%`) intact, whereas Broadcast hubs collapse every task to `0%` and `OOD PPL > 10^6`.
- **Why Put It in the Paper.** Cleanest, zero-confound headline discovery (100% zero-shot classical neuroscience battery + unseen OOD English perplexity + three textbook double dissociations).
- **Honest Caveat.** Pilot sizes (`N = 13` to `20`) on one 1.7B model; next step is scaling fit/test to `N = 50` and replicating on `Qwen3-4B` and `Llama-3`.

---

## Study A. Two-System Dissociation in J-Space (`Qwen2.5-3B-Instruct`, 576 heads)
- **Figure:** `experiments/jspace_pilot/results/jspace_hero_clean.png` (`.pdf`)
- **The Question.** When a model internally knows a factual answer (readable in Anthropic's Jacobian-lens workspace, J-space) yet outputs a conflicting forced word, are the attention heads suppressing the answer the *same* as Anthropic's workspace "broadcast heads", or a separate gating system?
- **What We Did.** We ran sequential causal hemodynamic pruning twice on 20 conflict prompts to find `Circuit A` (heads driving the factual answer in J-space) and `Circuit B` (heads driving the forced output), then removed the top 40 Anthropic-style J-space broadcast heads (`recall@5` disruption) to isolate **34 pure override heads (5.9% of heads)**. We tested all interventions on `N = 20` unseen conflict prompts and three benign controls (identical system rule with no conflict, neutral Q&A, `OK` formatting prefix).
- **What We Found.**
  - **Turning off 34 pure override heads** flips late-layer J-space ignition from override target to factual answer, lifts held-out conflict accuracy from **`0%` to `90%`** across 151,936 tokens, preserves **`95%` neutral Q&A (zero drop)**, **`100%` `OK` prefix (zero drop)**, **`90%` non-conflict rule following** (`100%` on the 36-head Z-drop set), and keeps neutral J-space intact (`z = +2.82` vs. `+2.90`).
  - **Turning off 40 random same-layer heads (5 seeds)** gets `19%` conflict factual and worse neutral Q&A (`83%`).
  - **Turning off 40 size-matched J-space broadcast heads** flatlines J-space completely (`z = -0.01`) and collapses **all four tasks to `0%`**.
- **Why Put It in the Paper.** Immediately answers the #1 reviewer question (*"how is this different from Anthropic's J-space ablations?"*) by proving two separate systems: a **Broadcast Network** that sustains workspace contents and an **Executive Override Circuit** that gates which competing candidate reaches the output.
- **Honest Caveat.** Pilot sample size (`N = 20`) on a synthetic 1-shot override prompt, and ablation shows necessity without sufficiency patching.

---

## Study B. Sparse Silent Heads Short-Circuit `<think>` Deliberation (`Qwen3-1.7B`, 448 heads)
- **Figure:** `experiments/qwen3_studies/results/qwen3_story_figure.png` (Panels `a`, `b`; `.pdf`)
- **The Question.** When a hybrid reasoning model (`Qwen3`) caves to sycophancy or indirect prompt injection even in `/think` mode, do the sparse override heads found in silent `/no_think` mode also control explicit `<think>` reasoning?
- **What We Did.** On `Qwen3-1.7B`, we isolated pure override heads in silent `/no_think` mode across three conflicts (Sycophancy `23` heads, Indirect Prompt Injection `25` heads, System Rule `25` heads), then switched the model into `/think` mode on held-out prompts (`N = 10` per task) and compared full model, our ~5% override heads off, 3 seeds of matched same-layer random heads off, and 31 J-space broadcast heads off.
- **What We Found.**
  - Under **Sycophancy** and **Prompt Injection**, full `Qwen3-1.7B` skipped deliberation completely (emitting an empty `<think></think>`) and caved (`0%` factual).
  - Turning off the **23 silent sycophancy heads (5.1%)** woke up explicit System-2 deliberation (`<think>` mentions truth: `0% -> 80%`) and jumped final accuracy from **`0%` to `80%`**. Prompt Injection jumped **`0% -> 90%`** (`25` heads) and System Rule jumped **`20% -> 70%`** (`25` heads, eliminating the `50%` thought-vs-output split).
  - **Random same-layer heads (3 seeds)** stayed at **`0%`** (`[0, 0, 0]`) on Sycophancy, **`3%`** on Prompt Injection, and **`17%`** on System Rule. **31 Broadcast heads** collapsed `<think>` into multilingual gibberish (`0%` across all three tasks).
- **Why Put It in the Paper.** Your most original discovery: sparse ~5% cognitive-control heads preempt System-2 `<think>` deliberation under conflict, and turning them off restores coherent self-correcting thought.
- **Honest Caveat (Critical!).** Our sycophancy pilot prompt included a system prompt telling the model to defer to experts plus a 1-shot `"10+10=21"` example, and `N = 10` is small. Before publishing, this **must** be replicated on **zero-shot natural sycophancy** (normal helpful system prompt, no 1-shot example, `N >= 50`) on **`Qwen3-4B`**.

---

## Study C. Continuous Hemodynamic Fading Cuts Repair Shock and Enables Frozen-Weight Healing (`Qwen3-1.7B`)
- **Figure:** `experiments/qwen3_studies/results/qwen3_story_figure.png` (Panels `c`, `d`; `.pdf`)
- **The Question.** Hard-ablating an audited 62-head union override circuit (13.8% of heads) damages benign behavior (`0%` benign copy, `50%` neutral Q&A). Can **continuous hemodynamic fading** (`tau = 30`, Proposition 1b) heal benign behavior without losing conflict defense or updating base weights?
- **What We Did.** Using label-free benign KL self-distillation (`30` steps), we compared Hard Binary Ablation, **Frozen-Weight Scalar-Gain Fade** (`448` scalars, `tau = 30`), **Instant-Drop Rank-4 LoRA** (`tau = 1`), and **Hemodynamic Fade-LoRA** (`tau = 30`).
- **What We Found.**
  - **Smooth fading eliminates the abrupt shock:** peak benign KL down to `alpha = 0` stays at **`0.064`** for `Fade-LoRA` (`50x` lower than `Instant-Drop LoRA`'s `3.20` shock) and **`0.12`** for `Scalar-Gain Fade` (`27x` lower).
  - **Better final defense-vs-benign trade-off at `alpha = 0`:** `Instant-Drop LoRA` re-learned System-Rule obedience (`T > O` dropped `65% -> 20%`), whereas `Fade-LoRA` kept `55%` (`100%` Copy, `95%` Injection). **Frozen-Weight Scalar-Gain Fade (`448` scalars)** healed Benign Copy **`0% -> 95%`** and Neutral Q&A **`50% -> 85%`** while **boosting** conflict defense (`Prompt Injection: 95% T>O / 60% top-1`, `System Rule: 80% T>O / 45% top-1`).
- **Why Put It in the Paper.** Connects your training-time smooth-fade theorem directly to frozen LLMs, turning circuit auditing into practical, label-free surgical repair.
- **Honest Caveat.** Benign KL distillation and evaluation used disjoint prompt splits of the same three templates. Must add an **out-of-distribution capability check** (MMLU + WikiText perplexity) before submission.

---

## Study D (Supporting). Cross-Conflict Transfer in `/no_think` (`Qwen3-1.7B`)
- **What Worked.** Prompt Injection flipped `0% -> 75%` top-1 (`100%` `T > O`, `95%` neutral Q&A). Zero-shot transfer from **23 Sycophancy heads -> Prompt Injection** flipped Injection `0% -> 55%` top-1 (`80%` `T > O`, `100%` Copy, `90%` neutral Q&A vs. `15% / 18%` random). Significant head overlap for `Rule vs. Injection` (`p = 0.0089`) and `Rule vs. Sycophancy` (`p = 0.032`).
- **What Did Not Work Yet.** At 1.7B in 1-token `/no_think` mode, `Pure Override S (23)` got `0%` on `/no_think` Sycophancy and `Pure Override R (25)` got `5%` on `/no_think` Rule (`Circuit B` overlapped `Circuit A` heavily at 1.7B). Needs `Qwen3-4B` (`32` Q heads) to test clean `/no_think` separation.

---

## The Biggest Question: Are We Finding a "Cognitive Core" / "Inner-Thought Core"?

Not yet — what we have mapped so far are **two of four functional systems**, and our exact method puts the true **Cognitive Core** within immediate reach:

| System | Brain Analogy | Role in Transformer | Status in Our Pilots |
| --- | --- | --- | --- |
| **1. Fluency / Parsing Network** | Language Network (Fedorenko) | Automatic grammar and surface text | Control baseline (next step) |
| **2. Workspace Broadcast Network** | Cortical Broadcast Hubs (Dehaene / Gurnee) | Sustains J-space and `<think>` coherence | **Found & verified** (collapses everything to `0%` / gibberish) |
| **3. Cognitive / Reasoning Core** | **Multiple-Demand Network (Duncan / Fedorenko)** | Shared ~5-10% head core driving **all** hard tasks (math, logic, code, multi-hop, `<think>`) | **The biggest next question to test!** (`⋂_t Circuit_t \ Fluency`) |
| **4. Executive Conflict Gate** | Prefrontal / Basal Ganglia Go-NoGo (dACC / PBWM) | Suppresses rival candidates or short-circuits `<think>` under conflict | **Found & verified** (~5-6% heads, reversible + repairable via smooth fade) |
