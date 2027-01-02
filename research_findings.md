# Research findings | Head-JLens Tracing

**Scope.** Evidence through the matched circuit replication of 2 January 2027. All findings are conditional on the listed model, task, prompt positions and interventions. No finding here has cleared a cross-model and independent-dataset publication check.

The strongest current claim is that we can distinguish **where a change in a concept score travels** from **whether a component amplifies or attenuates its behavioral effect**. Our best example is the color signal in Qwen3.5-9B. We have yet to recover the complete name → locker → object → color computation.

| Priority | Findings | Value for the project |
|---|---|---|
| A | [A1. Signed attenuation](#a1-signed-attenuation) · [A2. Selective transfer](#a2-selective-transfer) · [A3. Sparse gate pathway](#a3-sparse-gate-pathway) | Candidates for a paper's central claims |
| B | [Routing, steering, factual retrieval and deletion](#b-supporting-mechanisms) | Replicated effects that help explain or constrain a mechanism |
| C | [Calibration, scope and negative results](#c-boundary-conditions) | Findings that change the design or interpretation of experiments |

[Methods](#methods) have a separate inventory. Priority measures research importance. The evidence and literature assessments below track reproducibility and originality separately.

## How to maintain this file

- Put each new run in the [experiment history](experiments_history.md). Keep the [two-hop history](experiments_history_two_hop.md) for the 4B work. **Do not append here after each run.**
- Add a claim only after a held-out check with relevant controls and a repeat on fresh cases or a distinct intervention that tests the same prediction. For a numerical method require a reference comparison or a known invariant. Keep isolated winners, planned experiments and new hypotheses in the history.
- Revise the existing ID if stronger evidence narrows, contradicts or reproduces it. Preserve the superseded interpretation and reason for revision in the history. Add a new ID only for a distinct result.
- For every A entry record the manipulation, outcome, unit of analysis, controls, replication, closest prior work, remaining alternative explanation and decisive next test. Before claiming generality, test the frozen procedure on a different model family and independently constructed data. Re-select sites on development by the same rule.
- The linked evidence points to fixed lines in the history at commit `bb23b95`. Those entries identify runs, code versions and local artifacts. Repeated directions, templates, doses and tokens within one world are dependent. Intervals are exploratory 95% intervals, generally paired world bootstraps without multiplicity correction.

## Measurement conventions

Unless specified, the checkpoint is **Qwen3.5-9B** with written thinking disabled. We assess generated answers on both members of a pair before inclusion. The usual family gate is ≥80% fully correct pairs. Report denominators after selection. Most interventions affect prefill only. Layer and head indices start at zero.

A J-score contrast compares the alternative label to the source. A positive output margin shift favors the alternative over the source at the first generated token. A change in either score can occur with the same generated answer. We use **clamp** for restoring an activation from the unedited reference and **replay** for inserting an induced change into a reference computation. Unless a path is explicitly isolated, arrows describe total downstream influence through any intervening components.

## Methods

### M1. Concept-projected VJP and positional Ω estimates

For a readout row $u_c$ and final residual $y_q$, compute $g_{pqc}=\nabla_{x_p}(u_c^\top y_q)$ with reverse-mode differentiation. This gives the requested rows of the linearized readout without forming a full hidden-by-hidden matrix. It is exact in real arithmetic for the chosen linear readout. Full nonlinear normalization is a different target.

For $n$ positions and a fixed mask $\Omega$, the target is $n^{-1}\sum_{p,q}\Omega_{pq}g_{pqc}$. For each probe $r$, a single VJP gives $v_p=\sum_q r_q g_{pqc}$. Average $n^{-1}\sum_p(\Omega r)_p v_p$ over probes. The identity $\mathbb E[rr^\top]=I$ gives the target in expectation. The implementation samples Hadamard rows without replacement with random column signs. The pooled estimate uses an all-ones VJP. The diagonal uses the signed estimator. Future-only is pooled minus diagonal on the same causal window. Exact recombination alone cannot validate either component.

- **Cost and accuracy.** On two A40 texts, 16 directions took 2.57 s versus 481.86 s for the full basis, a 188× loop speedup in one timing pair. Storage fell from 3.94 GiB to 15.75 MiB. Peak allocation remained 23.11 GiB. Under matched fitting on one prefix, projected directions had median 1.51% relative error, minimum cosine 0.9985 and 112/112 matching generations against official-direction interventions. We implemented the paper's swap separately. These are reused prompts.
- **Matched 1,000-text audit.** On a 32-position window with 16 probes the median relative error was 0.28% same and 0.33% future (p90 1.81% and 1.40%). Two contrasts across 32 post-mixer anchors. The reference used the same texts. The exact edit produced no answer switches, leaving behavioral parity unresolved. [Replication](experiments_history.md#review-replication--results)
- **Uncertainty.** On the 64-position audit, 16 probes gave median same/future errors of 8.64%/5.08%, with p90 of 31.74%/17.65%. A separate matched two-text head-ranking check agreed on 12/12 aggregate winners. Early-layer individual vectors need more scrutiny.
- **Attribution.** [Gurnee et al.](https://transformer-circuits.pub/2026/workspace/) introduce J-lens and positional variants. [Bekas et al.](https://www-users.cse.umn.edu/~saad/PDF/umsi-2005-082.pdf) describe diagonal probing with Hadamard vectors. [Short Horizons](https://arxiv.org/abs/2608.25347) studies temporal and conceptual structure. [CotCache](https://arxiv.org/abs/2612.15311) accelerates many VJPs by reusing recurrent pullbacks. Our engineering contribution combines concept selection and masked positional contraction across hybrid mixers. Priority for this combination remains unverified.

[Implementation](src/head_jlens_tracing/jlens/omega.py) · [Projected fit](src/head_jlens_tracing/jlens/crossed_fit.py) · [Timing][run65] · [Positional audits][run169] · [Parity][run250]

### M2. Head readout and donor-free steering

Read individual pre-output-projection writes, including DeltaNet outputs, and MLP writes. Both structural validation prompts passed all 32 layer checks for output decomposition. This does not validate an interpretation of the recurrent state. For source and target head readout rows $j_a,j_b$, edit $z'=z+\alpha s(j_b-j_a)/\|j_b-j_a\|_2$. Fit $s$ on development. The target label is supplied. Donor-free means that the paired test activation does not determine this edit. Natural swaps, donor projections, equal-norm random axes and direct unembedding provide controls. For $k$ heads, dividing the dose by $\sqrt{k}$ fixes summed native head energy only.

[Merlo's Head-JLens](https://github.com/filippo-merlo/head_level_jlens) already reads and edits individual attention heads. [Anthropic](https://transformer-circuits.pub/2026/workspace/) already writes along concept directions. We extended the protocol to a hybrid checkpoint and compared signed, grouped and donor-based edits. Our additive edit, the paper's two-coordinate exchange and a source-only replacement give different results. [Code](src/head_jlens_tracing/jlens/steering.py) · [Evidence][run1393]

### M3. Signed head-to-head tracing

Perturb sender $A$ along concept $c$ and measure the change of concept $d$ at receiver $B$. Estimate $T=(J_B^d(+\epsilon)-J_B^d(-\epsilon))/(2\epsilon)$ with $\epsilon=0.25$ and sender-specific development scales. Rank by absolute mean signed response on development. On test compare the margin slope under free, receiver-clamped and control-clamped runs. The slope is per unit edit dose. Head scores have different scales. A receiver can respond strongly with little effect on the output.

[Attribution graphs](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) already trace signed feature interactions with fixed attention in a replacement model. [EAP-IG](https://arxiv.org/abs/2403.17806) already uses gradients along paths to rank edges. Our protocol uses named contrasts at both ends, recomputes native attention, and tests predicted roles by clamping. This combination is a candidate contribution. Predictive superiority across edges has not been established. [Code](src/head_jlens_tracing/jlens/signed_response.py) · [Selection and checks][run1429]

### M4. Query routing and path isolation

Transplant a normalized Query before rotary position encoding, inspect the Query–Key preference for competing facts and verify the resulting attention and generation. Screen earlier writers by directional change of the fixed-key score. Recompute the receiver to separate Query, Key, Value and output gate contributions. For large edits compare the local derivative with gradients integrated along the activation trajectory. On a 12-world check the L19H11 integrated QK projection produced 7 switches vs 2 for the local projection and 9 for the natural patch. The first-ranked writer was not consistently the most effective. The screening signal here comes from the QK gradient. A J-lens advantage remains unproven.

[Query implementation](src/head_jlens_tracing/jlens/query_study.py) · [Directional tests][run1098] · [Integrated test][run1333]

## A. Main findings

### A1. Signed attenuation

**Claim.** In three-item locker scenes, L27H4 attenuates both directions of a color edit in L23H0/H9/H6. Its response changes the later color score at L30H21 and sometimes the generated answer. The evidence concerns a specific route in this model. A controller that detects mistakes is one possible explanation among several.

**How we tested it**

1. **Conditional dependence.** On 96 qualified scenes, clean / H4 off / triple off / both off gave 96/96, 96/96, 93/96 and 77/96 correct. The extra effect of H4 removal after triple removal was +1.874 logits [1.609, 2.138], positive in 85/96. Five L27 control means ranged from −.102 to +.071. This interaction can include a pre-existing H4 contribution.
2. **Changing the response.** Reconstruct H4 from Query, Key, Value and sigmoid output gate on intact and blocked backgrounds. Maximum relative reconstruction error was 1.64%. On blocked inputs, restoring clean Q and gate increased the alternative margin by .957 versus .973 for restoring all factors. Restoring K or V alone had little effect. This isolates changes in routing and gating. Value content can still be essential. Full factor restoration left 91/96 correct, versus 77/96 with H4 removed.
3. **Signed challenge.** On 64 new worlds, erase the L23 color projection across the suffix. H4 moved toward the source in 64/64. Reinforce the source and it moved toward the alternative in 63/64. The baseline-adjusted effect of clamping H4 was +.426 and −.283 logits respectively. Clamping Q and gate gave +.424 and −.282. Norm-matched random damage gave −.002.
4. **Replication across dose.** On another 64 worlds, vary the triple from −2 to +2 in 11 steps. H4 boundary color contrast decreased strictly in 61/64. At each nonzero dose compute the difference of mean clamped and free margin shifts divided by the mean clamped shift, each relative to its own zero dose. Attenuation ranged from 11.4% to 13.7%. At +1.5 the alternative was generated in 29/64 free versus 46/64 clamped. All 17 discordant pairs favored the source with H4 free. The difference was 26.6 percentage points [17.2, 37.5]. This is a dose-specific comparison.
5. **Internal consequence.** The separate local edge test used 32 worlds and four contrasts per world. For L23H0 color steering, H4 and L30H21 were prespecified. Their color slopes were −2.049 and +1.376. Receiver clamps changed the output slope by +.209 and −.114. Relative to adjacent controls the differences were +.209 [.147, .280] and −.120 [−.166, −.079]. Post hoc, clamping H4 raised L30H21's color slope by .654 [.406, .946]. L31H14 was selected on development and behaved like a late readout. These paths may overlap. The single clamps cannot be added.

6. **Fresh paired wording check.** On 314 qualified scenes per wording at +1.5, fixing H4 raised alternative generations from 122 to 220 and from 130 to 221. Restoring Query and gate gave 219 and 220. The 313 common scenes gave a between-wording difference of +2.24 pp [−1.60, 6.07]. [Replication](experiments_history.md#review-replication--results)

7. **Conditional dependence on L30H21.** In 256 fresh solved scenes at +1.5, the L27H4 clamp effect fell from .848 to .739 logits with L30H21 fixed (.849 with neighboring L30H22 fixed). The interaction was .109 [.086,.136] logits. The corresponding generation interaction was inconclusive. Half of scenes switched by 1.40 with L27H4 fixed versus 1.60 free. [Matched tests](experiments_history.md#three-review-tests--matched-results)

**Limits and prior work.** [Hydra](https://arxiv.org/abs/2307.15771), [Rushing and Nanda](https://proceedings.mlr.press/v235/rushing24a.html), [Copy Suppression](https://aclanthology.org/2024.blackboxnlp-1.22/) and [conditional co-ablation](https://arxiv.org/abs/2607.01940) already document compensation, negative heads or context-dependent backup effects. [Ahmad et al.](https://arxiv.org/abs/2610.02173) explicitly test signed doses and pre-existing counterweights. [Bal](https://arxiv.org/abs/2612.25014) distinguishes opposing directions from net protection. Therefore neither signed response nor approximately stable gain is a first-discovery claim. The particular combination of an interpretable color contrast, Q/gate isolation and a separate preterminal receiver is the potential contribution.

**Open alternative.** A fixed counterweight may explain the sweep. Mean clamped damage was 1.936 for color, 1.979 for natural edits and 1.923 for edits to other L23 heads. Attenuation was .247/.182/.092. Only 13 worlds matched color and other heads within 2 ± .5, and only 5 and 2 matched object and random. Exclusively semantic repair remains unresolved. Test held-out predictions of a fixed-gain model and replicate the factorial interaction on independent tasks.

[Discovery][run1377] · [Factor tests][run1401] · [Erasure and upstream controls][run1418] · [Signed replication][run1437] · [Audit](scripts/runpod/audit_signed_response.py)

### A2. Selective transfer

**Claim.** Editing the object direction of L23H0 changes the object contrast at final-input L30H21 while leaving the measured color margin close to baseline. Editing the color direction in the same head has a different downstream effect.

**How we tested it**

1. **Dissociate labels.** On fixed-answer scenes with different objects of the same color, an L19H11 Query transplant raised the L23H0 object contrast in 207/212 directions. The source answer survived 210/212. These directions share worlds.
2. **Intervene on the sender.** In 32 worlds, object-only L23H0 edits relative to equal-norm random edits shifted L30H21 object by +.958 [.797, 1.130], color by −.005 and output margin by −.039. Color-only edits shifted object by −.135, color by +4.401 and margin by +3.445.
3. **Change the bindings.** In 32 further worlds, average the two mappings within each world. The object edit minus random gave +.891 [.733, 1.051] for object, +.033 [−.114, .200] for color and +.019 [−.017, .060] for the margin. Removing the span of all six color rows retained +.884 on object. Across 37 sites and one group, no J object edit switched to the alternative color on both mappings of any world.
4. **Change the target and scale.** Local differences on 32 new worlds with two alternatives and cyclic color remapping gave object slope +.789 [.642, .988], color −.021 [−.102, .055] and margin −.008 [−.050, .028]. No generation changed in the local edge scan. A near-zero average is not an equivalence test.

5. **Separate label scores.** In 256 fresh solved scenes, L23H0 object steering versus equal-length random steering raised the L30H21 target by .467 and reduced the source by .450, with both signs in 218 scenes. Third-object change .011 [−.014,.036]. Target minus third reversed sign when steering toward the third object. A small margin effect of +.038 [.013,.065] did not switch any answer to the alternative. [Matched tests](experiments_history.md#three-review-tests--matched-results)

**Limits and prior work.** [MicroLens](https://arxiv.org/abs/2611.13322) traces and edits residual readouts. [Mazaheri](https://arxiv.org/abs/2608.15022) separates patch and readout depth for attention-mediated gathering. [Dawlah et al.](https://arxiv.org/abs/2611.19176) and [O'Neill and Reid](https://arxiv.org/abs/2612.25419) challenge the inference from J-space control to native binding or consumer-independent coding. [Subspace patching work](https://arxiv.org/abs/2311.17030) warns about induced paths. Our narrower contribution is the repeated, signed object/color dissociation at a named head pair, with a behavioral null and a positive color control. Direct unembedding produced similar effects. A readout change alone identifies neither a direct edge nor native use of the object to compute color.

**Decisive test.** Freeze the intervention before asking a different downstream question. Test native use with an independent readout and task, since the direct and J readouts share output weights.

[Fixed answer][run1151] · [Projection test][run1355] · [Mapping audit][run1418] · [Local replication][run1437] · [Audit](scripts/runpod/audit_circuit.py)

### A3. Sparse gate pathway

**Claim.** A fixed set of 128 of 12,288 L23 MLP channels carries most of a measured change in country contrast through the L24H23/H30 output gates after perturbing L23H8. The denominator is the effect of all MLP channels **through these two gates**, not total factual recall.

**How we tested it**

1. Rank channels on development by activation change times a local gradient for the gate path. Freeze 128. Remove the two country axes at L23H8. Recompute only the inputs of the two gates with the chosen changes excluded, then replay them against a background with all MLP changes excluded from that branch.
2. Divide the mean replay effect on the receiver country contrast by the corresponding all-channel mean. The fractions were 85.7% on 24 capital cases, 82.6% on 21 continent cases and 86.2% on 39 original cases. Exclusion gave 86.4%, 82.9% and 87.7%. Panels reuse countries and earlier prompts. At equal gate-input displacement an activation-change control gave −.004/−.037/−.115 versus −1.108/−.722/−1.502. No gate-only condition generated the donor answer.
3. The frozen set opposed the alternative on average for capital, currency, language and continent. Effects were near zero for animal legs, class and lockers. In a separate 31-pair check, clamping the 128 increased the initial country slope on 28/31 versus native and 26/31 versus activation-matched channels. This supports a localized effect, with much weaker downstream behavioral evidence.

**Limits and prior work.** [Neuron-basis sparsity](https://arxiv.org/abs/2601.22594), Anthropic's [neuron analysis](https://alignment.anthropic.com/2026/neuron-basis-theory/) and [applications](https://alignment.anthropic.com/2026/neuron-basis-applications/), [gated attention](https://arxiv.org/abs/2505.06708) and [additive factual recall](https://arxiv.org/abs/2402.07321) cover the broader ingredients. The candidate contribution is concentration along a measured MLP-to-two-gate route under exclusion, replay and displacement controls. Only 29/128 channels had a country as their strongest absolute pooled label among 512 candidates. Calling all 128 country neurons would misstate the data.

**Decisive test.** Freeze the selection rule and test completely disjoint entities with independent gate and residual interventions, multiple matched channel groups and full-answer outcomes.

[Selection][run786] · [Exclusion and replay][run805] · [Matched displacement][run851] · [Transfer][run906] · [Independent check][run1067] · [Code](src/head_jlens_tracing/jlens/sparse_gate.py)

## B. Supporting mechanisms

| ID | Finding within the tested setting | Evidence and qualification |
|---|---|---|
| B1 | **4B, two hops.** L27H11 changed L31H8's locker readout at a fixed answer. | In 20 new test families the double swap exceeded contents-only by +.235 [.178, .289] after matched controls. No generated switch in 2,960 intervention records. On 14 further families a development centroid projection gave +.206 vs +.219 full. Receiver Value alone gave +.221 vs +.003 attention alone. [Decomposition][two36] The relative effect of two sender positions crossed over with template on another paired comparison. [Replication][two17] · [Template study][two65] |
| B2 | **9B, factual retrieval.** A frozen 16-head group strongly influences city-to-capital retrieval. | Source-only country edits transferred 55/56 on a small new-country panel but 53/80 on a larger one with two targets per city, versus 73/80 residual. Deletion preserved 0/40 correct, ten layer-matched control groups 399/400 collectively on the same 40 sources. No minimum-size inference. [Initial][run294] · [Expanded][run338] |
| B3 | **Cross-position country response.** L20H4 changes the later country contrast in L23H8. | Positive on 152/152 eligible pairs across four geographic relations under full replacement, country projection and isolated Value replay. Replay inserts an induced change and is a weak predictor of full behavior. A later serial replay failed to explain the joint effect. [Routes][run966] · [Serial check][run1021] |
| B4 | **Locker routing.** L19H11 Query at the newline after the assistant role redirects attention. L23 Keys respond to object bindings. | Query transplantation favored the alternative fact in 363/363 directions and switched 259/363 answers. Restoring six downstream heads returned 257/259 vs 11/259 controls. New templates gave 161/219 switches. With color tokens fixed, L23 triple K-only replay switched 52/64 vs 0/64 V-only. In a separate distributed Q/K intervention, 86/96 worlds met the joint criterion, tied by write norm. Query transfer and pointer routing have precedents in [Ouro](https://arxiv.org/abs/2610.34639) and [shared-source retrieval](https://arxiv.org/abs/2612.01038). [Query][run1075] · [Repeat][run1151] · [K/V][run1284] · [Joint][run1345] |
| B5 | **Semantic steering.** The same L23H0 head supports selective edits for color, object and locker questions. | At unit dose on 48 scenes matched shifts were +3.685/+1.197/+3.676, mismatched mean shifts +.01 to +.08. All matched shifts were positive on those and 24 novel scenes. Direct and class means were competitive. Eight heads at full per-head dose switched color 27/32 vs direct 26/32 and random 0/32. With fixed total native energy, 1 to 32 heads improved color 4 to 19/32 but object stayed at 0. Group size peaks were selected after inspection. [Selectivity][run1377] · [Steering][run1401] |
| B6 | **Ablation sensitivity transfers across wording.** A frozen 32-head removal impaired original and paraphrased locker prompts. | Whole-prefill mean replacement left 2/23 and 1/23 correct vs one within-layer shuffle at 19/23 and 20/23. One unstable scene excluded from both. Retaining only the top 512 eliminated every L0–6 head and disrupted formatting. Separately a layer-balanced hybrid mask retained 82/82 clean-correct sources with 798 heads. No support for a tiny sufficient circuit or a factual-vs-context size ordering. [Balanced][run1025] · [Mask audit][run1418] |
| B7 | **Hybrid response.** L26H17, a DeltaNet head, influences full-attention L27H4. | On 64 worlds replay/restoration moved H4 color by −.477/+.697. In the subsequent signed scan H4 was independently selected on development for L26H17 color. Its test slope was −.302, but the output clamp difference vs neighbor was +.024 [−.008, .056]. The receiver response replicated more clearly than the downstream margin attribution. [Replay][run1418] · [Signed test][run1437] |

## C. Boundary conditions

| ID | Established limit | Consequence |
|---|---|---|
| C1 | On the independent 1,280-prompt three-hop panel Qwen3.5-9B passed both paired point thresholds (83.59%, 84.53%). Qwen3-8B scored 52.03%, 55.78%. [Gate][run44] | Qualify each model and template. A failed behavioral gate cannot refute a circuit. |
| C2 | A small local response can reverse at full dose. For L23H8 → L24H23, directional VJP vs small finite edits gave r=.997, versus .499 at full dose. A repeat found 29/48 negative-to-positive crossings, 26 after a numerical sensitivity check. [Local][run979] · [Repeat][run1007] | Measure a dose curve. Separate infinitesimal prediction, finite replay and generated behavior. |
| C3 | No general J ranking advantage. On Citybench head Spearman was .094 pooled, .209 future and .789 direct patch. On locker receiver restoration it was .140 pooled response, .165 future, .608 gradient and .768 direct patch. The methods have different costs. [City][run470] · [Locker][run1167] | Benchmark **signed functional role** separately from absolute importance. Score direct patching, gradient and simple readouts on the same eligible sites. |
| C4 | Restricted identification overstates open-vocabulary decoding. At 1,024 candidates, both edited endpoints were recovered for 144/144 color, 67/144 object and 1/144 locker contrasts. In a different natural panel, J object accuracy was 94.6% among scene candidates and 32.4% among 256 labels. [Identification][run1246] · [Natural][run1355] | Report candidate set, both endpoints, chance controls and whether response labels were supplied. |
| C5 | L11H14 and L12H10 large object edits moved color margins, but locally calibrated slopes were +.015 and −.061 with intervals spanning zero. [Screen][run1418] · [Calibration][run1437] | No demonstrated object → color serial mechanism. Avoid transplanting one head's intervention scale to another. |

## Literature audit and exclusions

This is a targeted comparison of primary sources, preprints and code, not an exhaustive priority search. The reviewed literature includes [the field survey](https://arxiv.org/abs/2611.08438), the linked J-lens work, signed intervention and compensation studies, hybrid attention, entity tracking, factual recall and neuron sparsity. Search terms included *Jacobian lens / head-level / VJP / same-position*, *signed dose / self-repair / counterweight / backup*, *role-filler binding / entity tracking / Query transfer*, and *MLP channels / downstream gates / factual recall*. Recheck citations and related work before submission.

**Publication position.** The most defensible candidate is a method for testing signed semantic roles against interventions at a second component, illustrated by A1 and A2. A3 is a separate result about a specific pathway. We found no exact match for the combined experiments in the sources reviewed. This establishes no priority. Neither the broad idea of semantic steering, detecting attention at punctuation, discovering joint ablation effects, nor the distinction between decodability and causal use should be presented as an original discovery. See also [entity tracking](https://arxiv.org/abs/2402.14811), [joint deletion](https://arxiv.org/abs/2612.43095) and the [local QK literature note][run1389].

**Claims withheld.** Complete hidden chain of thought, a minimal sufficient circuit, general error detection, model-independent gain, superiority of head selection, and a universal ranking of factual versus in-context sparsity remain outside this register's evidence.

[run65]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L65-L80
[run169]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L169-L189
[run250]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L250-L268
[run1393]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1393-L1407
[run1429]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1429-L1444
[run1098]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1098-L1114
[run1333]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1333-L1343
[run1377]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1377-L1387
[run1401]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1401-L1407
[run1418]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1418-L1427
[run1437]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1437-L1444
[run1151]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1151-L1166
[run1355]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1355-L1365
[run786]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L786-L796
[run805]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L805-L849
[run851]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L851-L872
[run906]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L906-L950
[run1067]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1067-L1070
[two36]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history_two_hop.md#L36-L46
[two17]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history_two_hop.md#L17-L33
[two65]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history_two_hop.md#L65-L81
[run294]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L294-L308
[run338]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L338-L360
[run966]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L966-L977
[run1021]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1021-L1024
[run1075]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1075-L1114
[run1284]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1284-L1291
[run1345]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1345-L1363
[run1025]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1025-L1036
[run44]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L44-L58
[run979]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L979-L983
[run1007]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1007-L1019
[run470]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L470-L502
[run1167]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1167-L1185
[run1246]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1246-L1267
[run1389]: https://github.com/AndreyMymrin/head-jlens-tracing/blob/bb23b959647859f4cbfc7cb775aa5d442615aeb7/experiments_history.md#L1389-L1392
