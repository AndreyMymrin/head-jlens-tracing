# Experiment history

Append a dated entry whenever a new results directory is analyzed. Record the checkpoint, data split, intervention, controls, primary measurements, uncertainty and interpretation. Link the run artifacts and distinguish exploratory findings from tests specified before a run. Artifact links resolve in a checkout containing the corresponding results directories.

## 2026-12-09 — Discovery of a locker-sensitive head pair

**Question.** Can a head selected for its readout of an intermediate locker causally change a later head’s locker readout on the name → locker → color task?

**Design.** Qwen3.5-4B answered directly with written thinking disabled. The generated-answer gate required both colors to be correct on at least 80% of changed-answer validation pairs. On 320 training pairs, we ranked source heads and positions by how strongly their relative locker J-scores tracked the swapped assignment. This selected L27H11 at the question subject. On 40 test pairs from 10 families, we interpolated this head’s activation toward its donor activation and read downstream heads at the answer boundary. L27H10 was the random same-layer control. Head and layer indices are zero-based.

**Results.** Validation passed at 40/40 pairs. Both clean prompts were answered correctly on all 40 test pairs. L31H8 emerged during inspection of the test results. Its mean donor-minus-recipient locker-score change at interpolation strengths 0, 0.25, 0.50, 0.75 and 1 was 0.000, +0.046, +0.084, +0.159 and +0.189. The control at full strength gave +0.020. The candidate exceeded the control at full strength in all ten family means. No generated color switched. The mean lowercase color-margin change at full strength was −0.0047 (95% family-bootstrap interval −0.025 to +0.014); 38/40 baseline answers began with an uppercase letter.

**Interpretation.** The pilot nominated L27H11 and L31H8 for replication. Receiver selection was exploratory, and the ownership swap changed both the locker and the correct color.

[Gate](results/qwen35-4b-20261209T145925Z-results/gate.json) · [Source selection](results/qwen35-4b-20261209T145925Z-results/selection.json) · [Downstream records](results/qwen35-4b-20261209T145925Z-results/downstream.jsonl) · [Family curves](results/qwen35-4b-20261209T145925Z-results/pilot-family-curves.csv) · [Output summary](results/qwen35-4b-20261209T145925Z-results/summary.csv)

## 2026-12-10 — Fixed-head replication and locker specificity

**Design.** We fixed the checkpoint at Qwen3.5-4B revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a, the two heads and their pilot positions. We excluded all 100 pilot families and used 10 fresh validation families and 20 fresh test families. Each test family supplied two queried people, three swap conditions and two directions (240 contrasts). At full strength we compared L27H11 with the mean of source heads 2, 6 and 10 in layer 27. The output margin combined valid lowercase and capitalized color tokens.

**Primary result.** The gate passed at 40/40 pairs. The table gives the change in L31H8’s alternate-minus-recipient locker readout after the source patch, subtracting the matched mean control-head change. Intervals are 95% bootstrap intervals over whole test families.

| Donor swap | Correct answer | Mean | Interval |
|---|---|---:|---:|
| Ownership only | Changes | +0.224 | +0.172 to +0.276 |
| Contents only | Changes | −0.014 | −0.031 to +0.001 |
| Ownership and contents | Stays fixed | +0.221 | +0.170 to +0.271 |

The prespecified double-swap minus contents-only contrast was +0.235 (+0.178 to +0.289). In the double swap, the unadjusted mean receiver response increased from 0.000 to +0.074, +0.114, +0.171 and +0.229 across the five interpolation strengths.

**Output and restoration.** No generated color switched across 2,960 intervention records. On ownership swaps, the clean donor–recipient color-margin difference averaged +19.26; the full-strength source-minus-controls margin change averaged +0.0009 (−0.0049 to +0.0065). Restoring L31H8 to its clean activation during the source intervention gave a free-minus-restored margin difference of −0.0008 (−0.0086 to +0.0075). All 80 final-residual positive controls reproduced donor logits exactly.

**Interpretation.** Intervening on L27H11 reproducibly changed L31H8’s locker readout even when the correct answer stayed fixed. The intervention transferred an entire head activation. Which component carries the signal, how it reaches the receiver, and whether it contributes to answer selection remain open. Compensation was not tested.

[Gate](results/qwen-replication-20261210T115941Z-results/gate.json) · [Family-level summary](results/qwen-replication-20261210T115941Z-results/summary.csv) · [Intervention records](results/qwen-replication-20261210T115941Z-results/interventions.jsonl) · [Positive controls](results/qwen-replication-20261210T115941Z-results/positive_controls.jsonl)

## 2026-12-10 — Locker directions, receiver mixing and head selection

The pinned Qwen checkpoint completed the mechanism run. The reused validation gate passed 40/40. Development used 80 pilot training families. The 14 remaining unseen families yielded 168 directional contrasts, 3,192 intervention records, 1,344 receiver recombinations and 168 paired attention patterns. The primary condition changes ownership and contents together, preserving the correct color.

**Source direction.** In the primary condition, the mean L31H8 locker-margin changes for full, projected, orthogonal-remainder and norm-matched random L27H11 interventions were +0.2185, +0.2057, −0.0049 and −0.0060. Projection exceeded random in all 14 family means; the paired difference was +0.2117 (95% family-bootstrap interval +0.1599 to +0.2616; 5,000 resamples, seed 42). Projection minus full was −0.0128 (−0.0325 to +0.0077). The axes were development-set differences between locker-specific centroids, one direction per locker contrast.

**Receiver decomposition.** Using patched values alone yielded +0.2214, attention weights alone +0.0034, output gate alone −0.0059, and all three together +0.2185. The value-only minus attention-only difference was positive in every family (+0.2180; +0.1708 to +0.2608). Mean attention total-variation distance at the answer boundary was 0.0054. These are reconstructed head readouts under the full source patch. The route through intermediate layers and any contribution to the generated color remain open.

**Benchmark.** All three development rankings selected head 11, the strongest held-out L27 source in the primary condition. Across all 16 heads, Spearman correlations were 0.362 for head J-lens, 0.259 for direct logits and 0.515 for activation norm. Under ownership-only swaps the corresponding correlations were 0.550, 0.315 and 0.479. This benchmark provides no consistent advantage for head J-lens in source selection.

[Direction results](results/qwen-mechanism-20261210T131208Z-results/direction.json) · [Receiver decomposition](results/qwen-mechanism-20261210T131208Z-results/mix_summary.json) · [Rank benchmark](results/qwen-mechanism-20261210T131208Z-results/benchmark.json) · [Paired interventions](results/qwen-mechanism-20261210T131208Z-results/effects.jsonl)

## 2026-12-10 — Receiver value positions on paraphrased questions

The frozen sender projection was tested on paraphrased prompts with interleaved facts. The gate passed 40/40; 240 test contexts and 2,160 restorations completed. These are fresh wordings over the existing semantic inventory. In the double swap the projected source patch shifted the receiver locker margin by +0.0367 (95% family bootstrap +0.0272 to +0.0483; positive in all 20 families). Ownership-only gave +0.0350 and contents-only −0.0001. The double-swap effect was smaller than +0.2057 in the earlier template and family set.

Restoring all receiver values removed +0.0389, leaving −0.0022 relative to baseline. Restoring the chat suffix alone removed +0.0370 (+0.0259 to +0.0490), or +0.0180 (+0.0122 to +0.0233) beyond size- and causal-side-matched controls. Restoring the subject removed +0.0005, question suffix −0.0003 and final answer boundary +0.0031. Pre-source fact restorations were null by causal construction. Restorations are separate nonlinear readouts. The chat suffix contains assistant/template delimiters, newlines and empty thinking markers; this group result does not identify a particular token or demonstrate written reasoning. Clean answers matched the expected color in 234/240 test records, including repeated prompts. Next: isolate individual suffix tokens and compare template variants on identical semantic instances.

[Contexts](results/qwen-value-positions-20261210T134848Z/contexts.jsonl) · [Family intervals](results/qwen-value-positions-20261210T134848Z/summary.json) · [Restorations](results/qwen-value-positions-20261210T134848Z/restorations.jsonl)

## 2026-12-10 — Paired prompt factors and individual chat-suffix values

All eight prompt cells passed 40/40 matched validation pairs. The run completed 1,920 template measurements and 3,840 suffix interventions on the same 20 test families used for the previous value-position experiment. In the answer-preserving double swap, the old template produced a +0.1939 receiver shift and the new template +0.0367. The paired new-minus-old difference was −0.1572 (95% family-bootstrap interval −0.2011 to −0.1168). Averaged across the other factors, frame changed the score by −0.1032, question wording by −0.0751, and order by +0.0013. Frame combines instructions, fact wording and question/answer scaffolding. Order effects varied across cells.

Under the new template, restoring the clean value at suffix offset 3 (assistant role token) removed +0.0307 (+0.0219 to +0.0404); inserting its patched value alone transferred +0.0278 (+0.0184 to +0.0373). All eight suffix tokens together removed +0.0370 and transferred +0.0345. The closing think marker showed smaller positive effects in both directions. Attention and output gate were held fixed. Token intervals are pointwise; endpoint and individual-token effects concern receiver readout. Follow-up: prespecify the assistant role position and test it across template cells while measuring sender projection magnitude and receiver attention/value changes separately.

[Paired scores](results/qwen-suffix_templates-20261210T181856293442Z-results/templates.jsonl) · [Token interventions](results/qwen-suffix_templates-20261210T181856293442Z-results/tokens.jsonl) · [Family intervals](results/qwen-suffix_templates-20261210T181856293442Z-results/summary.json)

## 2026-12-10 — Cross-template sender and receiver search

Both gates scored 40/40. Development (60 families) ranked locker selectivity, then ranked receivers by full donor patch effect. On 20 test families the frozen union produced 2,720 measurements. Sender sites below use normalized offsets within spans. The two receiver entries per source are in development order; parentheses give same-template test effects.

| Template | Sender | First receiver | Second receiver |
|---|---|---|---|
| Old | L27H11 subject | L31H14 subject (3.330) | L31H8 subject (2.395) |
| Old | L27H11 chat suffix 3/7 | L31H8 answer boundary (2.227) | L31H14 chat suffix 3/7 (2.048) |
| Old | L27H11 question suffix 1/5 | L31H14 same position (2.069) | L31H0 same position (1.150) |
| New | L27H11 question suffix 3/4 | L31H14 same position (2.663) | L31H0 same position (2.124) |
| New | L27H11 chat suffix end | L31H0 same position (0.316) | L31H8 same position (0.188) |
| New | L23H9 question suffix 3/4 | L31H14 same position (3.757) | L27H11 same position (0.752) |
| New, historical control | L27H11 subject | L31H8 subject (2.012) | L31H14 subject (1.380) |

The two development winners are different positions in the same head. At the common L31H8 answer boundary the new winner minus the old winner was −0.1987 on old prompts and +0.1491 on new prompts. Paired interaction +0.3478 (95% family bootstrap +0.2593 to +0.4421). This confirms a relative crossover of these two sites. The strongest observed full patch at that common receiver among all six frozen sources was L27H11 at chat suffix 3/7 on both templates (+2.2266 old, +0.6827 new). Position transfer across different question wordings uses nearest relative offset. Receiver readout effects do not establish answer mediation.

[Frozen selection](results/qwen-cross_search-20261210T185055117327Z-results/selection.json) · [Common-receiver crossover](results/qwen-cross_search-20261210T185055117327Z-results/crossover.json) · [Held-out effects](results/qwen-cross_search-20261210T185055117327Z-results/summary.json)
