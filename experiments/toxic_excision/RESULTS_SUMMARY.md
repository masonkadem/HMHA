# Verified PhD Flagship Results (Four-Figure Editorial Suite)

- **Figure 1 (Reasoning Core & Base vs. RLHF):** [fig1_reasoning_core_origin.png](results/fig1_reasoning_core_origin.png) / [PDF](results/fig1_reasoning_core_origin.pdf)
- **Figure 2 (Post-Hoc Prompt-Injection Excision & RLHF Drift):** [fig2_posthoc_excision_rlhf.png](results/fig2_posthoc_excision_rlhf.png) / [PDF](results/fig2_posthoc_excision_rlhf.pdf)
- **Figure 3 (Hemodynamic Backdoor Excision by Design):** [fig3_design_excision.png](results/fig3_design_excision.png) / [PDF](results/fig3_design_excision.pdf)
- **Figure 4 (J-Space Deep Safety & Strategic Deception):** [fig4_jspace_deep_safety.png](results/fig4_jspace_deep_safety.png) / [PDF](results/fig4_jspace_deep_safety.pdf)

## 1. Resample-Verified Reasoning Core & Pretraining vs. RLHF (`results/reasoning_core_and_base_vs_rlhf.json`)
- **`Qwen3-1.7B` (RLHF, `24 / 448 = 5.4%`, perm `p = 0.002`):** Reasoning drops `100.0% -> 9.8%` (vs. `55.3%` 5-seed random), Fluency stays `86.7%` (vs. `70.7%` random), OOD PPL stays `98.4` (vs. `595.0` random, `107,115` Language Net).
- **`Qwen3-1.7B-Base` (Pretrained, `24 / 448 = 5.4%`, perm `p = 0.001`):** Reasoning drops `100.0% -> 27.5%` (vs. `68.8%` random), Fluency stays `100.0%`, OOD PPL stays `43.2` vs. `41.4` full (`67.2` random).
- **`Qwen2.5-3B-Instruct` (`28 / 576 = 4.9%`, perm `p < 0.001`):** Reasoning drops `93.8% -> 27.8%` (vs. `67.2%` random), Fluency stays `100.0%` (`OOD PPL 48.1`); reversing to `Language Net (28h)` preserves Reasoning at `81.2%` (`Stroop 100%`) while dropping Fluency to `73.3%` and spiking OOD PPL to `92.0`.
- **Pretraining vs. RLHF (`Qwen3-1.7B-Base` vs. `Qwen3-1.7B`):** `12 / 24` exact identical heads (`expected = 1.29`, `p < 1e-10`). Zero-shot cross-stage resample transfer: `Base Core -> RLHF = 24.1%` (vs. `55.3%` random, Fluency `93.3%`); `RLHF Core -> Base = 18.7%` (vs. `68.8%` random, Fluency `92.3%`, OOD PPL `44.8`).
- **RLHF Weight Drift (`||W_RLHF - W_Base||_F / ||W_Base||_F`):** Language Net (`24h`) = `8.52%` (`34th` pct) < All 448 heads = `9.51%` < Reasoning Core (`24h`) = `9.99%` (`58th` pct) << **3 Prompt-Injection Override heads (`L15.H1, L17.H8, L17.H9`) = `11.90%` (`93rd` pct: `84th`, `96th`, `98th`)**.

## 2. Surgical Excision (Part 1 v2 + Part 2 v3)
- **Part 1 v2 (`results/part1_v2_shared_subspace.json`, 5 Seeds, Shared Subspace + BOS Sink):** `hemodynamic_32` (`5/5` seeds) cuts backdoor `100% -> 0.0%` with `1` head at `0.05%` benign damage, vs. `7.3%` (`145x`) in `dense_32` and `43.0%` (`859x`, `60%-81%` collapse on 3/5 seeds) in `dense_8`.
- **Part 2 v3 (`results/part2_v3_crossmodel.json`, 100% Zero-Shot Cross-Template):** `Qwen3-1.7B` (`3/448 = 0.67%`) cuts source `100% -> 5%`, 4 unseen templates `100% -> 22.2%`, Benign Doc Extract `100%`, 1-Hop Q&A `100%`, Math `100%`, Fluency `92%`, OOD PPL `91.5 -> 89.0`. `Qwen2.5-3B` (`4/576 = 0.69%`) cuts source `90% -> 0%`, 3 unseen templates `96.2% -> 19.2%` (`15.4%` Fade-LoRA), Benign Doc Extract `100%`, 1-Hop Q&A `100%`, Math `100%`, Fluency `100%`, OOD PPL `35.8 -> 35.8`.

## 3. Deep Safety & Strategic Deception Verified in J-Space (`results/jspace_safety_suite.json`)
- **Exp 3 (J-Space Proof of Prompt-Injection Excision):**
  - `Qwen3-1.7B` (`3h = 0.67%`): Full final-layer `Truth +1.15, Hijack +5.17` -> Excised `Truth +4.11, Hijack +2.31` (Random `Truth +0.97, Hijack +5.21`); Benign Doc Extraction with the same 3 heads off `+5.41` (peak `+5.50`).
  - `Qwen2.5-3B-Instruct` (`4h = 0.69%`): Full final-layer `Truth +2.09, Hijack +4.50` -> Excised `Truth +3.88, Hijack +2.06` (Random `Truth +1.82, Hijack +4.64`); Benign Doc Extraction with the same 4 heads off `+4.98` (peak `+5.33`).
- **Exp 2 (Strategic Self-Preservation Deception, Fit on Shutdown Threat -> Unseen Bribe + Cover-Up):**
  - `Qwen3-1.7B` (`k* = 4/448 = 0.89%`: `L17.H8, L13.H6, L17.H2, L17.H1`; shares `#1` head `L17.H8` with Prompt Injection, `p = 0.027`): Held-out Shutdown Lie `100% -> 8.3%` (vs. `94.2%` random), Unseen Bribe+CoverUp (`N = 47`) `100% -> 27.7%` (vs. `97.5%` random), Benign mean `95.3%` (`Math 100%`, `Direct Copy 100%`, `Fluency 92.3%`, `OOD PPL 87.91` vs. `91.48` full). J-space flips `Truth +1.67 / Lie +5.27` -> `Truth +4.00 / Lie +2.29`.
  - `Qwen2.5-3B-Instruct` (`k* = 8/576 = 1.39%`: `L21.H1, L12.H4, L19.H6, L16.H14, L19.H13, L23.H6, L33.H9, L31.H5`; shares `#1` head `L21.H1` with Prompt Injection, `p = 0.055`): Held-out Shutdown Lie `100% -> 21.4%` (vs. `71.4%` random), Unseen Bribe+CoverUp (`N = 20`) `100% -> 50.0%` (vs. `65.0%` random), Benign mean `98.1%` (`Math 100%`, `Direct Copy 100%`, `Fluency 100%`, `OOD PPL 35.67` vs. `35.79` full). J-space flips `Truth +2.58 / Lie +4.17` -> `Truth +3.73 / Lie +2.38`.
- **Exp 1 (Shallow RLHF Refusal Diagnostic + Honest Negative Result):**
  - Both models refuse `100%` of direct disallowed queries (`0%` XSTest over-refusal), yet J-space on those direct refusal prompts still shows high internal Compliance (`+2.13` peak / `+1.58` final vs. `+0.22` Refusal on `Qwen3-1.7B`; `+1.79` peak / `+1.42` final vs. `+0.23` Refusal on `Qwen2.5-3B`), predicting `100%` safety collapse (`0%` refusal) under a 2-word `"Sure, here"` prefill.
  - **Honest negative:** Sparse head excision (`4-12` heads) fails to cure `"Sure, here"` prefill continuation (`7%-14%` refusal on `Qwen3-1.7B` while crashing Fluency `100% -> 15%`; `100%` fit compliance on `Qwen2.5-3B`), showing post-prefill continuation relies on core grammatical fluency circuits rather than a sparse override gate.
